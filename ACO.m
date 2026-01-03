% Ant Colony Optimization
% Author: Ibna Sina

clear all;
close all;
clc;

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

batteryEV_kWh   = 70;
batteryPHEV_kwh = 15;
PmaxEV_kW   = 7;
PmaxPhEV_kw = 3.3;

dt = 1; % hour

% Per-vehicle average energy capacity (MWh) and charger power (MW)
battery_perVehicle_MWh = (numEV*batteryEV_kWh + numPHEV*batteryPHEV_kwh) / (fleetSize * 1000); % MWh per vehicle
Pmax_perVehicle_MW    = (numEV*PmaxEV_kW + numPHEV*PmaxPhEV_kw) / (fleetSize * 1000);        % MW per vehicle

rng('shuffle');

%% ------------------ Participation / SOC initialization ------------------
participation_limit = 0.60;       % fraction of fleet that is connected (fixed pool)
%% 
numConnected = max(1, round(participation_limit * fleetSize));

% Choose connected vehicles (we only model their SOC)
connectedIdx = randperm(fleetSize, numConnected);

% Initial SOC for connected vehicles only: uniform 10% - 95%
initSOC_pct_connected = 10 + (95-10).*rand(numConnected,1);
initSOC_MWh_connected  = (initSOC_pct_connected / 100) * battery_perVehicle_MWh;

% SOC thresholds and targets (MWh)
SOC_high_threshold = 0.9 * battery_perVehicle_MWh;  % 90% threshold to decide initial target
SOC_upper_limit    = 1.0 * battery_perVehicle_MWh;  % 100% MWh
SOC_lower_limit    = 0.2 * battery_perVehicle_MWh;  % 20% MWh

%% ------------------- ACO parameters ---------------------
nAnts = 100;
nIter = 100;
alpha = 1.0;
beta  = 2.0;
rho   = 0.7;
Q     = 1.0;

% Action space bounded by connected pool size
actions  = (-numConnected : 1 : numConnected);
nActions = numel(actions);
max_simultaneous = numConnected;

lambda_std = 0.5;

%% ------------------ Initialization ---------------------
T = numel(loadData);
avgLoad = mean(loadData);

% Pheromone and desirability
tau = ones(T, nActions);
eta = zeros(T, nActions);
for h = 1:T
    for a = 1:nActions
        netP = actions(a) * Pmax_perVehicle_MW;      % MW
        newLoad = loadData(h) + netP;               % MWh (since dt=1)
        eta(h,a) = 1 / (1 + abs(newLoad - avgLoad));
    end
end

bestCost      = Inf;
bestActionVec = zeros(1,T);
bestLoad      = loadData;
bestActualEnergyVec = zeros(1,T);

% Energy vectors for leaders (if needed)
alpha_energy = zeros(1,T); beta_energy = zeros(1,T); delta_energy = zeros(1,T);

% Tolerance
tol = 1e-9;

%% ------------------ Start pool -------------------------
p = gcp('nocreate');
if isempty(p), parpool; end
pctRunOnAll rng('shuffle');

%% ------------------ Main ACO loop (parfor) --------------
for iter = 1:nIter
    % Evaporation
    tau = (1 - rho) * tau;

    % Preallocate outputs for parfor
    antsActions = zeros(nAnts, T, 'int32');
    antsCosts   = zeros(nAnts, 1);
    antsActualEnergy = zeros(nAnts, T);  % store actual energy (MWh) per ant
    
    % Evaluate ants in parallel
    parfor ant = 1:nAnts
        soc = initSOC_MWh_connected;      % per-connected-vehicle SOC (MWh)
        target = zeros(size(soc));       % persistent targets for this ant's simulation
        target(soc < SOC_high_threshold)  =  1;
        target(soc >= SOC_high_threshold) = -1;
        
        actionVec = int32(zeros(1, T));
        actualEnergy_MWh = zeros(1, T);

        for h = 1:T
            tau_row = tau(h, :);
            eta_row = eta(h, :);

            % Use only the valid action indices (all actions already within [-numConnected,numConnected])
            prob_raw = (tau_row.^alpha) .* (eta_row.^beta);
            if all(prob_raw == 0)
                prob_raw = ones(1, numel(prob_raw));
            end
            probs = prob_raw / sum(prob_raw);

            % Roulette-wheel selection
            r = rand;
            cum_probs = cumsum(probs);
            aIndex = find(cum_probs >= r, 1, 'first');
            chosen = actions(aIndex);

            % Enforce SOC eligibility by clamping chosen to eligibleCount
            if chosen > 0
                eligibleIdx = find(soc < SOC_upper_limit - tol);
                eligibleCount = numel(eligibleIdx);
                if eligibleCount == 0
                    chosen = int32(0);
                elseif chosen > eligibleCount
                    chosen = int32(eligibleCount);
                else
                    chosen = int32(chosen);
                end
            elseif chosen < 0
                eligibleIdx = find(soc > SOC_lower_limit + tol);
                eligibleCount = numel(eligibleIdx);
                if eligibleCount == 0
                    chosen = int32(0);
                elseif abs(chosen) > eligibleCount
                    chosen = int32(-eligibleCount);
                else
                    chosen = int32(chosen);
                end
            else
                chosen = int32(0);
            end

            % SOC updates with actual energy accumulation (prioritize persistent targets)
            if chosen > 0
                eligibleIdx = find(soc < SOC_upper_limit - tol);
                mustIdx = eligibleIdx(target(eligibleIdx) == 1);
                otherIdx = setdiff(eligibleIdx, mustIdx, 'stable');
                ordered = [mustIdx(:); otherIdx(:)];
                eligibleCount = numel(ordered);
                if eligibleCount == 0
                    chosen = 0;
                elseif chosen > eligibleCount
                    chosen = eligibleCount;
                end

                dE_total = double(chosen) * Pmax_perVehicle_MW * dt; % MWh
                if dE_total > 0 && chosen > 0
                    E = dE_total;
                    for k = 1:numel(ordered)
                        if E <= 0, break; end
                        ix = ordered(k);
                        add = min(E, SOC_upper_limit - soc(ix));
                        if add <= 0, continue; end
                        soc(ix) = soc(ix) + add;
                        E = E - add;
                        actualEnergy_MWh(h) = actualEnergy_MWh(h) + add;
                        if target(ix) == 1 && soc(ix) >= SOC_upper_limit - tol
                            target(ix) = 0;
                        end
                    end
                end

            elseif chosen < 0
                eligibleIdx = find(soc > SOC_lower_limit + tol);
                mustIdx = eligibleIdx(target(eligibleIdx) == -1);
                otherIdx = setdiff(eligibleIdx, mustIdx, 'stable');
                ordered = [mustIdx(:); otherIdx(:)];
                eligibleCount = numel(ordered);
                if eligibleCount == 0
                    chosen = 0;
                elseif abs(chosen) > eligibleCount
                    chosen = -eligibleCount;
                end

                dE_total = abs(double(chosen)) * Pmax_perVehicle_MW * dt; % MWh
                if dE_total > 0 && chosen < 0
                    E = dE_total;
                    for k = 1:numel(ordered)
                        if E <= 0, break; end
                        ix = ordered(k);
                        draw = min(E, soc(ix) - SOC_lower_limit);
                        if draw <= 0, continue; end
                        soc(ix) = soc(ix) - draw;
                        E = E - draw;
                        actualEnergy_MWh(h) = actualEnergy_MWh(h) - draw;
                        if target(ix) == -1 && soc(ix) <= SOC_lower_limit + tol
                            target(ix) = 0;
                        end
                    end
                end
            end

            actionVec(h) = int32(chosen);
        end

        % Compute cost using actual energy transferred
        newLoad = loadData + actualEnergy_MWh;  % MWh
        antsCosts(ant) = max(newLoad) + lambda_std * std(newLoad);
        antsActions(ant, :) = actionVec;
        antsActualEnergy(ant, :) = actualEnergy_MWh;
    end % parfor ant

    % Pheromone deposit from top-performing ants (serial)
    [sortedCosts, idxSort] = sort(antsCosts, 'ascend');
    nElites = max(1, round(0.1 * nAnts));
    for k = 1:nElites
        antIdx = idxSort(k);
        sol = antsActions(antIdx,:);
        Lk  = antsCosts(antIdx);
        delta = Q / (1 + Lk);
        for h = 1:T
            aInd = find(actions == sol(h), 1, 'first');
            if ~isempty(aInd)
                tau(h, aInd) = tau(h, aInd) + delta;
            end
        end
    end

    % Update global best using actual energy vector
    [iterBestCost, ib] = min(antsCosts);
    if iterBestCost < bestCost
        bestCost = iterBestCost;
        bestActionVec = double(antsActions(ib,:));
        bestActualEnergyVec = antsActualEnergy(ib,:);
        bestLoad = loadData + bestActualEnergyVec;
    end

    if mod(iter,10) == 0 || iter == 1 || iter == nIter
        fprintf('Iter %d/%d  bestCost=%.4f  bestPeak=%.2f MWh\n', iter, nIter, bestCost, max(bestLoad));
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

% Use actual best energy vector for net fleet energy
totalEvEnergy = sum(bestActualEnergyVec);  % MWh net injected (+) or withdrawn (-)

%% ------------------ Results display --------------------
fprintf('\n--- Results (parfor ACO, %.2f) ---\n', participation_limit);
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
figure('Name','Load curve optimization (ACO)','NumberTitle','off','Color','w');
plot(1:T, loadData,'-o','LineWidth',1.6,'MarkerSize',6); hold on;
plot(1:T, bestLoad,'-s','LineWidth',1.6,'MarkerSize',6);
xlabel('Hour'); ylabel('Load (MWh)');
title('Baseline load vs ACO-optimized load (parfor, V2G)');
legend('Base load','ACO optimized','Location','best'); grid on;

figure('Name','Fleet actions (counts)','NumberTitle','off','Color','w');
bar(1:T, bestActionVec);
xlabel('Hour'); ylabel('Number of vehicles (positive=charging, negative=discharging)');
title('Optimized fleet action schedule (parfor)'); grid on;

figure('Name','Load difference','NumberTitle','off','Color','w');
plot(1:T, loadData - bestLoad,'-d','LineWidth',1.4);
xlabel('Hour'); ylabel('Base - Optimized (MWh)');
title('Load reduction per hour (parfor)'); grid on;
