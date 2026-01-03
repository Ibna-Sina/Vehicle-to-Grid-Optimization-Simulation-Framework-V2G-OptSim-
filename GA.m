% Genetic Algorithm
% Author: Ibna Sina

clear all; close all; clc;

%% --------------------- User inputs ---------------------
% 24-hour baseline load (MWh)
loadData = [4408.22, 4149.45, 4023.65, 4016.93, 4057.69, 4247.57, 4878.52, ...
           5110.92, 5126.12, 4993.86, 5100.37, 5129.25, 5323.17, 5417.96, ...
           5315.24, 5131.05, 4681.05, 4685.34, 4833.31, 5055.22, 5159.16, ...
           5133.51, 4986.87, 4806.19];


% Fleet composition
numEV   = 86020;
numPHEV = 12706;
fleetSize = numEV + numPHEV;

% Per-vehicle battery (kWh) and charger power (kW) params (given)
batteryEV_kWh   = 70;
batteryPHEV_kWh = 15;
PmaxEV_kW       = 7;
PmaxPhEV_kW     = 3.3;

dt = 1; % hours per timestep

% Convert to per-vehicle MWh / MW (fleet-weighted averages)
battery_perVehicle_MWh = (numEV * batteryEV_kWh + numPHEV * batteryPHEV_kWh) / (fleetSize * 1000); % MWh/vehicle
Pmax_perVehicle_MW     = (numEV * PmaxEV_kW + numPHEV * PmaxPhEV_kW) / (fleetSize * 1000);         % MW/vehicle

% Participation: fraction of fleet that is connected (fixed pool)
participation_limit = 0.60;  % 20% connected (change if needed)
numConnected = max(1, round(participation_limit * fleetSize));

% Choose connected vehicles (we only model their SOC)
rng('shuffle');
connectedIdx = randperm(fleetSize, numConnected);

% Initial SOC for connected vehicles only: uniform 10% - 95% (percent -> MWh)
initSOC_pct_connected = 10 + (95-10).*rand(numConnected,1);
initSOC_MWh_connected  = (initSOC_pct_connected / 100) * battery_perVehicle_MWh;

% SOC thresholds and targets (MWh)
SOC_high_threshold = 0.9 * battery_perVehicle_MWh;  % 90% threshold for deciding persistent target
SOC_upper_limit    = 1.0 * battery_perVehicle_MWh;  % 100%
SOC_lower_limit    = 0.2 * battery_perVehicle_MWh;  % 20%

%% ------------------ GA parameters ---------------------
popSize = 100;
maxGen = 100;
crossoverProb = 0.80;
mutationProb = 0.02;
lambda_std = 0.5;

% Action bounds (number of connected vehicles that can act per hour)
actMin = -numConnected;
actMax =  numConnected;

T = numel(loadData);

%% ------------------ RNG / parallel setup --------------------
rng('shuffle');
p = gcp('nocreate');
if isempty(p)
    p = parpool;
end
pctRunOnAll rng('shuffle');

%% ------------------ Initialization ---------------------
avgLoad = mean(loadData);

% Initialize population (each individual: integer action vector length T)
pop = zeros(popSize, T);
for i = 1:popSize
    pop(i,:) = randi([actMin, actMax], 1, T);
end

fitness = zeros(popSize,1);
costs = zeros(popSize,1);

% Prepare initial persistent target for connected vehicles:
% +1 -> must charge to 100%, -1 -> must discharge to 20%
init_target_connected = zeros(numConnected,1);
init_target_connected(initSOC_MWh_connected < SOC_high_threshold)  =  1;
init_target_connected(initSOC_MWh_connected >= SOC_high_threshold) = -1;

% Preallocate storage for actual energy per individual (filled inside parfor)
popActualEnergy = zeros(popSize, T);

%% ------------------ Evaluate initial population in parallel --------------
parfor i = 1:popSize
    actionVec = pop(i,:);
    [newLoad, actualEnergyVec] = applyActions_fixedActualEnergy(...
        actionVec, initSOC_MWh_connected, init_target_connected, ...
        Pmax_perVehicle_MW, SOC_lower_limit, SOC_upper_limit, loadData, dt);
    cost = max(newLoad) + lambda_std * std(newLoad);
    costs(i) = cost;
    fitness(i) = 1/(1+cost);
    popActualEnergy(i,:) = actualEnergyVec;
end

% Track best solution
[bestCost, ibest] = min(costs);
bestActionVec = pop(ibest,:);
bestActualEnergyVec = popActualEnergy(ibest,:);
bestLoad = loadData + bestActualEnergyVec;
totalEvEnergy = sum(bestActualEnergyVec);  % MWh net

%% ------------------ GA main loop -----------------------
for gen = 1:maxGen
    newPop = zeros(size(pop));
    % Elitism: keep top 5%
    [~, sortIdx] = sort(costs);
    eliteCount = max(1, round(0.05 * popSize));
    newPop(1:eliteCount, :) = pop(sortIdx(1:eliteCount), :);
    cur = eliteCount + 1;

    % Selection probabilities
    fitSum = sum(fitness);
    if fitSum == 0
        selProb = ones(popSize,1) / popSize;
    else
        selProb = fitness / fitSum;
    end

    % Create new population by tournament/roulette style sampling + crossover + mutation
    while cur <= popSize
        parentsIdx = randsample(1:popSize, 2, true, selProb);
        parent1 = pop(parentsIdx(1), :);
        parent2 = pop(parentsIdx(2), :);

        if rand < crossoverProb
            cp = randi([1, T-1]);
            child1 = [parent1(1:cp), parent2(cp+1:end)];
            child2 = [parent2(1:cp), parent1(cp+1:end)];
        else
            child1 = parent1;
            child2 = parent2;
        end

        % Mutation: bounded Gaussian step
        for g = 1:T
            if rand < mutationProb
                step = round(randn * 0.05 * (actMax - actMin)); % 5% of action range
                child1(g) = child1(g) + step;
            end
            if rand < mutationProb
                step = round(randn * 0.05 * (actMax - actMin));
                child2(g) = child2(g) + step;
            end
        end

        % Enforce participation bounds
        child1 = max(actMin, min(actMax, child1));
        child2 = max(actMin, min(actMax, child2));

        if cur <= popSize
            newPop(cur, :) = child1; cur = cur + 1;
        end
        if cur <= popSize
            newPop(cur, :) = child2; cur = cur + 1;
        end
    end

    pop = newPop;

    % Evaluate new population in parallel (using actual energy)
    parfor i = 1:popSize
        actionVec = pop(i,:);
        [newLoad, actualEnergyVec] = applyActions_fixedActualEnergy(...
            actionVec, initSOC_MWh_connected, init_target_connected, ...
            Pmax_perVehicle_MW, SOC_lower_limit, SOC_upper_limit, loadData, dt);
        cost = max(newLoad) + lambda_std * std(newLoad);
        costs(i) = cost;
        fitness(i) = 1/(1+cost);
        popActualEnergy(i,:) = actualEnergyVec;
    end

    % Update best
    [genBestCost, ib] = min(costs);
    if genBestCost < bestCost
        bestCost = genBestCost;
        bestActionVec = pop(ib,:);
        bestActualEnergyVec = popActualEnergy(ib,:);
        bestLoad = loadData + bestActualEnergyVec;
        totalEvEnergy = sum(bestActualEnergyVec);
    end

    if mod(gen,10) == 0
        fprintf('Gen %d/%d  bestCost=%.4f  bestPeak=%.2f MWh\n', gen, maxGen, bestCost, max(bestLoad));
    end
end

%% ------------------ Post-processing --------------------
basePeak = max(loadData);
optPeak  = max(bestLoad);
peakReduction = basePeak - optPeak;
peakReductionPct = 100 * peakReduction / basePeak;

baseStd = std(loadData);
optStd  = std(bestLoad);
stdReductionPct = 100 * (baseStd - optStd) / baseStd;

initPeakBaseDiff = max(loadData) - min(loadData);
optPeakBaseDiff  = max(bestLoad) - min(bestLoad);
PVD = initPeakBaseDiff - optPeakBaseDiff;
pvdPCT = (PVD / initPeakBaseDiff) * 100;

initRampRate = max(abs(diff(loadData)));
optRampRate  = max(abs(diff(bestLoad)));


%% ------------------ Results display --------------------
fprintf('\n--- Results (parfor GA, %.2f) ---\n', participation_limit);
fprintf('Base peak load: %.2f MWh\n', basePeak);
fprintf('Optimized peak load: %.2f MWh\n', optPeak);
fprintf('Peak reduction: %.2f MWh (%.2f%%)\n', peakReduction, peakReductionPct);
fprintf('Base std dev: %.2f   Optimized std dev: %.2f  (%.2f%% reduction)\n', baseStd, optStd, stdReductionPct);

fprintf('Initial Peak-to-Base Difference: %.2f MWh\n', initPeakBaseDiff);
fprintf('Optimized Peak-to-Base Difference: %.2f MWh \n Peak-to-Valley Difference Reduction: %.2f MWh (%.2f%%)\n', optPeakBaseDiff, PVD, pvdPCT);

fprintf('Initial Ramp Rate: %.2f MWh\n', initRampRate);
fprintf('Optimized Ramp Rate: %.2f MWh\n', optRampRate);

fprintf('Net fleet energy across the day (sum of actual transfers): %.2f MWh\n', totalEvEnergy);

%% ------------------ Plotting --------------------
figure('Name','Load curve optimization (GA)','NumberTitle','off','Color','w');
plot(1:T, loadData,'-o','LineWidth',1.6,'MarkerSize',6); hold on;
plot(1:T, bestLoad,'-s','LineWidth',1.6,'MarkerSize',6);
xlabel('Hour'); ylabel('Load (MWh)');
title('Baseline load vs GA-optimized load (V2G, fixed pool)');
legend('Base load','GA optimized','Location','best');
grid on;

figure('Name','Fleet actions (counts) - best solution','NumberTitle','off','Color','w');
bar(1:T, bestActionVec);
xlabel('Hour'); ylabel('Number of vehicles (positive=charging, negative=discharging)');
title('GA optimized fleet action schedule');
grid on;

figure('Name','Load difference (GA)','NumberTitle','off','Color','w');
plot(1:T, loadData - bestLoad,'-d','LineWidth',1.4);
xlabel('Hour'); ylabel('Base - Optimized (MWh)');
title('Load reduction per hour (GA)');
grid on;

%% ------------------ Helper function --------------------
function [newLoad, actualEnergyVec] = applyActions_fixedActualEnergy(...
        actionVec, initSOC_MWh_local, init_target_local, ...
        Pmax_perVehicle_MW_local, SOC_min_local, SOC_max_local, loadData_local, dt_local)
    % Simulate applying actionVec for connected vehicles only.
    % actionVec: length T, integer #vehicles charging (+) or discharging (-) per hour
    % initSOC_MWh_local: init SOC per connected vehicle (numConnected x 1), in MWh
    % init_target_local: persistent targets per connected vehicle (+1/-1)
    % Returns:
    %   newLoad = loadData_local + actualEnergyVec (MWh)
    %   actualEnergyVec = 1xT vector of actual MWh added (+) or removed (-) each hour

    soc = initSOC_MWh_local;          % copy, MWh per connected vehicle
    target = init_target_local;       % copy persistent targets
    Tloc = length(actionVec);
    actualEnergyVec = zeros(1, Tloc);

    for h = 1:Tloc
        chosen = double(actionVec(h));  % number of vehicles to charge (+) or discharge (-)

        if chosen > 0
            % Charging: eligible vehicles with soc < SOC_upper_limit
            eligibleIdx = find(soc < SOC_max_local);
            % Prioritize vehicles with persistent charge target (+1)
            mustIdx = eligibleIdx(target(eligibleIdx) == 1);
            otherIdx = setdiff(eligibleIdx, mustIdx, 'stable');
            ordered = [mustIdx(:); otherIdx(:)];
            eligibleCount = numel(ordered);
            if eligibleCount == 0
                chosen = 0;
            elseif chosen > eligibleCount
                chosen = eligibleCount;
            end

            % Total theoretical energy that could be added this hour (MWh)
            dE_total = chosen * Pmax_perVehicle_MW_local * dt_local;
            if dE_total > 0 && chosen > 0
                E = dE_total;
                for k = 1:numel(ordered)
                    if E <= 0, break; end
                    ix = ordered(k);
                    add = min(E, SOC_max_local - soc(ix));
                    if add <= 0, continue; end
                    soc(ix) = soc(ix) + add;
                    E = E - add;
                    actualEnergyVec(h) = actualEnergyVec(h) + add; % record actual added (MWh)
                    if target(ix) == 1 && soc(ix) >= SOC_max_local
                        target(ix) = 0;
                    end
                end
            end

        elseif chosen < 0
            % Discharging: eligible vehicles with soc > SOC_lower_limit
            eligibleIdx = find(soc > SOC_min_local);
            % Prioritize vehicles with persistent discharge target (-1)
            mustIdx = eligibleIdx(target(eligibleIdx) == -1);
            otherIdx = setdiff(eligibleIdx, mustIdx, 'stable');
            ordered = [mustIdx(:); otherIdx(:)];
            eligibleCount = numel(ordered);
            if eligibleCount == 0
                chosen = 0;
            elseif abs(chosen) > eligibleCount
                chosen = -eligibleCount;
            end

            dE_total = abs(chosen) * Pmax_perVehicle_MW_local * dt_local;
            if dE_total > 0 && chosen < 0
                E = dE_total;
                for k = 1:numel(ordered)
                    if E <= 0, break; end
                    ix = ordered(k);
                    draw = min(E, soc(ix) - SOC_min_local);
                    if draw <= 0, continue; end
                    soc(ix) = soc(ix) - draw;
                    E = E - draw;
                    actualEnergyVec(h) = actualEnergyVec(h) - draw; % record actual removed (negative)
                    if target(ix) == -1 && soc(ix) <= SOC_min_local
                        target(ix) = 0;
                    end
                end
            end
        end

        % If chosen was clamped above to available eligibleCount, actionVec effect is already reflected in actualEnergyVec
    end

    newLoad = loadData_local + actualEnergyVec; % MWh
end
