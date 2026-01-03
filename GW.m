% Gray Wolf Optimization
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

% Per-vehicle battery (kWh) and charger power (kW) params
batteryEV_kWh   = 70;
batteryPHEV_kwh = 15;
PmaxEV_kW   = 7;
PmaxPhEV_kw = 3.3;

dt = 1; % hours per timestep

% Per-vehicle average energy capacity (MWh) and charger power (MW)
battery_perVehicle_MWh = (numEV*batteryEV_kWh + numPHEV*batteryPHEV_kwh) / (fleetSize * 1000); % MWh per vehicle
Pmax_perVehicle_MW    = (numEV*PmaxEV_kW + numPHEV*PmaxPhEV_kw) / (fleetSize * 1000);        % MW per vehicle

% Participation: fraction of fleet that is connected (fixed pool)
participation_rate = 0.60;  % 60% of fleet connected (adjust as needed)
numConnected = max(1, round(participation_rate * fleetSize));

% Random selection of connected vehicles (we only model their SOC)
rng('shuffle');
connectedIdx = randperm(fleetSize, numConnected);

% Initial SOC for connected vehicles only: uniform 10% - 95%
initSOC_pct_connected = 10 + (95-10).*rand(numConnected,1);
initSOC_MWh_connected  = (initSOC_pct_connected / 100) * battery_perVehicle_MWh;

% SOC thresholds and targets
SOC_high_threshold = 0.9 * battery_perVehicle_MWh;  % 90% threshold to decide initial target
SOC_upper_limit    = 1.0 * battery_perVehicle_MWh;  % 100% MWh
SOC_lower_limit    = 0.2 * battery_perVehicle_MWh;  % 20% MWh

%% ------------------- GWO parameters ---------------------
nWolves = 100;
nIter   = 100;

% GWO control parameters
a = 2;          % initial parameter (decreases to 0)

% Action bounds: integer number of participating vehicles to charge (+) or discharge (-) per hour
actMin = -numConnected;
actMax =  numConnected;

lambda_std = 0.5;  % weight for standard deviation in objective

%% ------------------ Initialization ---------------------
T = numel(loadData); % 24
avgLoad = mean(loadData);

% Initialize wolves: each wolf is an integer action vector length T
wolves = zeros(nWolves, T, 'int32');
for i = 1:nWolves
    wolves(i,:) = int32(randi([actMin, actMax], 1, T));
end

bestCost      = Inf;
bestActionVec = zeros(1,T);
bestLoad      = loadData;
bestActualEnergyVec = zeros(1,T);

% Initialize alpha, beta, delta
alpha_pos = zeros(1, T);
alpha_score = Inf;
beta_pos = zeros(1, T);
beta_score = Inf;
delta_pos = zeros(1, T);
delta_score = Inf;

% Energy vectors for leaders
alpha_energy = zeros(1,T);
beta_energy = zeros(1,T);
delta_energy = zeros(1,T);

% Initial persistent target for connected vehicles:
% +1 -> must charge to 100%, -1 -> must discharge to 20%, 0 -> none
init_target_connected = zeros(numConnected,1);
init_target_connected(initSOC_MWh_connected < SOC_high_threshold)  =  1;
init_target_connected(initSOC_MWh_connected >= SOC_high_threshold) = -1;

% Tolerance for floating comparisons
tol = 1e-9;

%% ------------------ Start parallel pool -------------------------
p = gcp('nocreate');
if isempty(p)
    parpool;
end
pctRunOnAll rng('shuffle');

%% ------------------ Main GWO loop (parfor evaluations) --------------
% Preallocate containers used after parfor
wolvesActions = zeros(nWolves, T, 'int32');
wolvesCosts   = zeros(nWolves, 1);
wolvesActualEnergy = zeros(nWolves, T); % actual energy (MWh) moved per wolf per hour

for iter = 1:nIter
    % Update 'a' linearly: 2 -> 0
    a = 2 - iter * (2 / nIter);
    
    % Reset per-iteration containers (parfor will fill)
    wolvesActions(:) = 0;
    wolvesCosts(:) = 0;
    wolvesActualEnergy(:,:) = 0;
    
    parfor w = 1:nWolves
        % Local copies for simulation
        actionVec = int32(zeros(1,T));
        soc = initSOC_MWh_connected;             % current SOC for connected vehicles (MWh)
        target = init_target_connected;          % persistent target vector for this wolf's simulation
        actualEnergy_MWh = zeros(1,T);           % actual energy transferred per hour (MWh)
        
        % Use wolf's current stored actions for the hourly schedule
        curActions = wolves(w,:);
        
        for h = 1:T
            chosen = double(curActions(h)); % number of vehicles: + charging, - discharging
            
            if chosen > 0
                % Charging case
                % Eligible vehicles: those that are below 100% (can accept charge)
                eligibleIdx = find(soc < SOC_upper_limit - tol);
                % Prioritize those with persistent charge target
                mustIdx = eligibleIdx(target(eligibleIdx) == 1);
                otherIdx = setdiff(eligibleIdx, mustIdx, 'stable');
                ordered = [mustIdx(:); otherIdx(:)];
                eligibleCount = numel(ordered);
                if eligibleCount == 0
                    chosen = 0;
                elseif chosen > eligibleCount
                    chosen = eligibleCount;
                end
                % Distribute energy: each selected vehicle can receive up to Pmax_perVehicle_MW * dt MWh this hour
                dE_total = chosen * Pmax_perVehicle_MW * dt; % total energy to add this hour (MWh)
                if dE_total > 0 && chosen > 0
                    E = dE_total;
                    for k = 1:numel(ordered)
                        if E <= 0, break; end
                        ix = ordered(k);
                        add = min(E, SOC_upper_limit - soc(ix));
                        if add <= 0, continue; end
                        soc(ix) = soc(ix) + add;
                        E = E - add;
                        % record actual energy added this hour
                        actualEnergy_MWh(h) = actualEnergy_MWh(h) + add;
                        % If reached charging target upper bound, clear persistent target
                        if target(ix) == 1 && soc(ix) >= SOC_upper_limit - tol
                            target(ix) = 0;
                        end
                    end
                end
            elseif chosen < 0
                % Discharging case
                eligibleIdx = find(soc > SOC_lower_limit + tol);
                % Prioritize those with persistent discharge target
                mustIdx = eligibleIdx(target(eligibleIdx) == -1);
                otherIdx = setdiff(eligibleIdx, mustIdx, 'stable');
                ordered = [mustIdx(:); otherIdx(:)];
                eligibleCount = numel(ordered);
                if eligibleCount == 0
                    chosen = 0;
                elseif abs(chosen) > eligibleCount
                    chosen = -eligibleCount;
                end
                % Distribute draw: each selected vehicle can provide up to Pmax_perVehicle_MW * dt MWh this hour
                dE_total = abs(chosen) * Pmax_perVehicle_MW * dt; % total MWh to remove
                if dE_total > 0 && chosen < 0
                    E = dE_total;
                    for k = 1:numel(ordered)
                        if E <= 0, break; end
                        ix = ordered(k);
                        draw = min(E, soc(ix) - SOC_lower_limit);
                        if draw <= 0, continue; end
                        soc(ix) = soc(ix) - draw;
                        E = E - draw;
                        % record actual energy removed this hour (negative contribution)
                        actualEnergy_MWh(h) = actualEnergy_MWh(h) - draw;
                        % If reached discharge lower bound, clear persistent target
                        if target(ix) == -1 && soc(ix) <= SOC_lower_limit + tol
                            target(ix) = 0;
                        end
                    end
                end
            end
            
            % Persist the (possibly clamped) chosen action for this hour
            actionVec(h) = int32(chosen);
            % Note: do NOT recompute target from SOC here broadly.
        end

        % Compute new load and objective for this wolf using actual energy transferred
        newLoad = loadData + actualEnergy_MWh;   % MWh
        wolvesCosts(w) = max(newLoad) + lambda_std * std(newLoad);
        wolvesActions(w, :) = actionVec;
        wolvesActualEnergy(w, :) = actualEnergy_MWh;
    end

    % Update alpha, beta, delta based on evaluated costs and carry energy vectors
    for w = 1:nWolves
        if wolvesCosts(w) < alpha_score
            delta_score = beta_score; delta_pos = beta_pos; delta_energy = beta_energy;
            beta_score  = alpha_score; beta_pos  = alpha_pos;  beta_energy  = alpha_energy;
            alpha_score = wolvesCosts(w); alpha_pos = double(wolvesActions(w,:)); alpha_energy = wolvesActualEnergy(w,:);
        elseif wolvesCosts(w) < beta_score
            delta_score = beta_score; delta_pos = beta_pos; delta_energy = beta_energy;
            beta_score  = wolvesCosts(w); beta_pos  = double(wolvesActions(w,:)); beta_energy = wolvesActualEnergy(w,:);
        elseif wolvesCosts(w) < delta_score
            delta_score = wolvesCosts(w); delta_pos = double(wolvesActions(w,:)); delta_energy = wolvesActualEnergy(w,:);
        end
    end

    % Update global best (use alpha_energy which stores actual transferred energy)
    if alpha_score < bestCost
        bestCost = alpha_score;
        bestActionVec = alpha_pos;
        bestActualEnergyVec = alpha_energy;
        bestLoad = loadData + bestActualEnergyVec;
    end

    % GWO continuous-position update then map back to integer action space
    for w = 1:nWolves
        X = double(wolves(w,:));
        for h = 1:T
            r1 = rand(); r2 = rand();
            A1 = 2 * a * r1 - a; C1 = 2 * r2;
            r1 = rand(); r2 = rand();
            A2 = 2 * a * r1 - a; C2 = 2 * r2;
            r1 = rand(); r2 = rand();
            A3 = 2 * a * r1 - a; C3 = 2 * r2;
            D_alpha = abs(C1 * alpha_pos(h) - X(h));
            D_beta  = abs(C2 * beta_pos(h)  - X(h));
            D_delta = abs(C3 * delta_pos(h) - X(h));
            X1 = alpha_pos(h) - A1 * D_alpha;
            X2 = beta_pos(h)  - A2 * D_beta;
            X3 = delta_pos(h) - A3 * D_delta;
            X(h) = (X1 + X2 + X3) / 3;
        end
        % map to integers and clamp within [-numConnected, numConnected]
        X = round(X);
        X(X < actMin) = actMin;
        X(X > actMax) = actMax;
        wolves(w,:) = int32(X);
    end

    % Logging
    if mod(iter,10)==0 || iter==1 || iter==nIter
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
fprintf('\n--- Results (parfor GW, %.2f) ---\n', participation_rate);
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
figure('Name','Load curve optimization (GWO)','NumberTitle','off','Color','w');
plot(1:T, loadData,'-o','LineWidth',1.6,'MarkerSize',6); hold on;
plot(1:T, bestLoad,'-s','LineWidth',1.6,'MarkerSize',6);
xlabel('Hour'); ylabel('Load (MWh)');
title('Baseline load vs GWO-optimized load (persistent targets, actual energy)');
legend('Base load','GWO optimized','Location','best'); grid on;

figure('Name','Fleet actions (counts)','NumberTitle','off','Color','w');
bar(1:T, bestActionVec);
xlabel('Hour'); ylabel('Number of vehicles (positive=charging, negative=discharging)');
title('Optimized fleet action schedule (GWO)'); grid on;

figure('Name','Load difference','NumberTitle','off','Color','w');
plot(1:T, loadData - bestLoad,'-d','LineWidth',1.4);
xlabel('Hour'); ylabel('Base - Optimized (MWh)');
title('Load reduction per hour (GWO)'); grid on;
