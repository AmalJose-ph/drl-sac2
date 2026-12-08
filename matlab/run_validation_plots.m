function run_validation_plots()
%RUN_VALIDATION_PLOTS  Generate the two core validation figures natively in
%   MATLAB: (1) an HPPC-style pulse test confirming the explicit Two-RC
%   model reproduces standard ECM voltage signatures (instantaneous R0 jump,
%   RC-branch knee, two-stage relaxation on rest), and (2) a thermal
%   mild-vs-stress comparison confirming the thermal-safety constraint is
%   genuinely load-bearing (not vacuous) under the calibrated parameters.
%
%   This replaces cross-validation against the MathWorks demo model, which
%   was found to be unparameterized for any specific cell (no capacity
%   defined) and therefore not a citable reference. Literature instead
%   reports second-order ECM voltage RMSE as low as ~1.2 mV against real
%   pulse-test data (Huria et al. 2012-derived parameterisation studies);
%   our model is validated here against the SHAPE of that same standard
%   test, which is what every ECM paper in this space reports.
%
%   Amal Joseph & Benat Shaji | CUSAT 2026

P = evcs_params();

% =====================================================================
% FIGURE 1 — HPPC-style pulse test
% =====================================================================
n_total = 1800;
I_seq = zeros(n_total,1);
for cycle = 0:3
    s_idx = cycle*450 + 1;
    I_seq(s_idx : s_idx+199) = 100.0;   % 100 A pulse for 200 s
    % followed automatically by a 250 s rest (I_seq stays 0)
end

x = [0.30; 0; 0; P.T_core_init; P.T_surface_init; 0];
V_trace = zeros(n_total,1); SOC_trace = zeros(n_total,1); T_trace = zeros(n_total,1);
for k = 1:n_total
    [x, obs] = battery_step_fn(x, I_seq(k), 298.15);
    V_trace(k) = obs(4); SOC_trace(k) = obs(1); T_trace(k) = obs(2) - 273.15;
end

t = (0:n_total-1)';
figure('Name','HPPC pulse test validation');
subplot(3,1,1); plot(t, I_seq, 'LineWidth', 1.5, 'Color', [0.11 0.62 0.46]);
ylabel('Current (A)'); title('HPPC-style pulse test: explicit Two-RC ECM validation'); grid on;
subplot(3,1,2); plot(t, V_trace, 'LineWidth', 1.5, 'Color', [0.09 0.37 0.65]);
ylabel('V_{terminal} (V)'); grid on;
subplot(3,1,3); plot(t, SOC_trace, 'LineWidth', 1.5, 'Color', [0.60 0.24 0.11]);
ylabel('SOC'); xlabel('Time (s)'); grid on;

% Quantitative signature checks (printed, matching the Python verification)
SOC0 = 0.30;
OCV0 = interp1(P.OCV_SOC_bp, P.OCV_V, SOC0, 'linear','extrap');
R0_0 = interp1(P.R_SOC_bp, P.R0_ref, SOC0, 'linear','extrap');
instant_jump_mV = (V_trace(1) - OCV0) * 1000;
fprintf('\n=== HPPC signature checks ===\n');
fprintf('Instantaneous-ish jump at pulse onset (1 sample, Ts=%.0fs): %.1f mV\n', P.Ts, instant_jump_mV);
fprintf('  I*R0 component alone: %.1f mV (remainder is fast-RC charging within first Ts)\n', 100*R0_0*1000);
fprintf('Relaxation check: V at rest onset=%.4f V, V after 240s rest=%.4f V -> relaxing=%d\n', ...
    V_trace(200), V_trace(440), V_trace(440) < V_trace(200));

% =====================================================================
% FIGURE 2 — thermal mild vs stress comparison
% =====================================================================
figure('Name','Thermal stress vs mild scenario');
scenarios = {
    'Mild: 30A, 25C ambient', 30.0, 298.15, [0.06 0.43 0.34];
    'Stress: 100A, 40C ambient', 100.0, P.T_amb_stress_max, [0.64 0.18 0.18]
};
hold on;
yline(P.T_cell_max - 273.15, '--k', 'Thermal limit (50C)');
for i = 1:size(scenarios,1)
    x = [P.SOC_init; 0; 0; P.T_core_init; P.T_surface_init; 0];
    temps = [];
    for k = 1:3600
        [x, obs] = battery_step_fn(x, scenarios{i,2}, scenarios{i,3});
        temps(end+1) = obs(2) - 273.15; %#ok<AGROW> % core temp
        if obs(1) >= 1.0, break; end
    end
    plot(1:numel(temps), temps, 'LineWidth', 2, 'Color', scenarios{i,4}, ...
        'DisplayName', scenarios{i,1});
end
xlabel('Time (s)'); ylabel('T_{cell} (degC)');
title('Core thermal response: mild vs. stress charging scenario');
legend('Location','best'); grid on;

fprintf('\nBoth figures generated. Use saveas(gcf, ''name.png'') to export for the paper.\n');

% =====================================================================
% FIGURE 3 — NASA-grounded ambient tier comparison (4/24/43 degC)
% ---------------------------------------------------------------------
% Confirms temperature-dependent R0/R1/R2 produces genuinely differentiated
% voltage response across three ambient tiers (4/24/43 C) chosen to MATCH the
% NASA PCoE dataset's ambient bands, not just differentiated temperature.
% These are representative CONSTANT ambients, NOT loaded NASA data -- for a
% real-data comparison run validate_against_nasa.m. See evcs_params.m 3b.
% =====================================================================
figure('Name','NASA ambient tier comparison');
tiers = {
    '4 degC (NASA cold band)',  4.0,  [0.09 0.37 0.65];
    '24 degC (NASA room band)', 24.0, [0.06 0.43 0.34];
    '43 degC (NASA hot band)',  43.0, [0.64 0.18 0.18]
};
I_charge = 60.0;
soc_ax = subplot(3,1,1); hold(soc_ax,'on');
v_ax   = subplot(3,1,2); hold(v_ax,'on');
t_ax   = subplot(3,1,3); hold(t_ax,'on');
yline(t_ax, P.T_cell_max-273.15, '--k', 'Thermal limit (50C)');

for i = 1:size(tiers,1)
    Tamb_K = tiers{i,2} + 273.15;
    x = [P.SOC_init; 0; 0; Tamb_K; Tamb_K; 0]; % both nodes equilibrated to tier
    socs=[]; volts=[]; temps=[];
    for k = 1:1800
        [x, obs] = battery_step_fn(x, I_charge, Tamb_K);
        socs(end+1)=obs(1); volts(end+1)=obs(4); temps(end+1)=obs(2)-273.15; %#ok<AGROW> % core
        if obs(1) >= 1.0, break; end
    end
    plot(soc_ax, 1:numel(socs), socs, 'LineWidth', 2, 'Color', tiers{i,3}, 'DisplayName', tiers{i,1});
    plot(v_ax,   1:numel(volts), volts, 'LineWidth', 2, 'Color', tiers{i,3}, 'DisplayName', tiers{i,1});
    plot(t_ax,   1:numel(temps), temps, 'LineWidth', 2, 'Color', tiers{i,3}, 'DisplayName', tiers{i,1});
end
ylabel(soc_ax,'SOC'); title(soc_ax, sprintf('Charging at I=%.0fA across NASA-band ambient setpoints (constant, not data)', I_charge));
ylabel(v_ax,'V_{terminal} (V)');
ylabel(t_ax,'T_{cell} (degC)'); xlabel(t_ax,'Time (s)');
legend(soc_ax,'Location','best'); legend(v_ax,'Location','best'); legend(t_ax,'Location','best');
grid(soc_ax,'on'); grid(v_ax,'on'); grid(t_ax,'on');

fprintf('\nFigure 3 (NASA tier comparison) generated.\n');

% =====================================================================
% FIGURE 4 — core vs surface temperature under fast charging
% ---------------------------------------------------------------------
% Confirms the dual-node network produces T_core > T_surface under load,
% with a binding core-surface gradient. This is the core upgrade vs the
% prior single-node lumped model.
% =====================================================================
figure('Name','Core vs surface temperature');
x = [P.SOC_init; 0; 0; P.T_core_init; P.T_surface_init; 0];
Tc=[]; Ts_=[]; grad=[];
for k = 1:3600
    [x, obs] = battery_step_fn(x, 100.0, P.T_amb_stress_max);  % 2C / 40C stress
    Tc(end+1)=obs(2)-273.15; Ts_(end+1)=obs(3)-273.15; %#ok<AGROW>
    grad(end+1)=obs(2)-obs(3); %#ok<AGROW>
    if obs(1) >= 1.0, break; end
end
subplot(2,1,1); hold on;
plot(1:numel(Tc), Tc,  'LineWidth',2,'Color',[0.64 0.18 0.18],'DisplayName','T_{core}');
plot(1:numel(Ts_),Ts_, 'LineWidth',2,'Color',[0.09 0.37 0.65],'DisplayName','T_{surface}');
yline(P.T_cell_max-273.15,'--k','Thermal limit (50C)');
ylabel('T (degC)'); legend('Location','best'); grid on;
title('Dual-node response: core vs surface (100A / 40C ambient)');
subplot(2,1,2);
plot(1:numel(grad), grad, 'LineWidth',2,'Color',[0.46 0.29 0.64]);
ylabel('T_{core}-T_{surface} (K)'); xlabel('Time (s)'); grid on;
fprintf('\nFigure 4 (core vs surface) generated. Peak gradient = %.2f K.\n', max(grad));

% =====================================================================
% FIGURE 5 — SOH / Qfade trend over repeated charging episodes
% ---------------------------------------------------------------------
% Confirms the semi-empirical SOH proxy decreases monotonically and that
% aggressive (hot, high-current) episodes degrade faster than mild ones.
% =====================================================================
figure('Name','SOH / Qfade trend');
n_ep = 30;
modes = {
    'Mild (30A, 25C)',  30.0, 298.15,            [0.06 0.43 0.34];
    'Aggressive (100A, 40C)', 100.0, P.T_amb_stress_max, [0.64 0.18 0.18]
};
subplot(2,1,1); hold on; subplot(2,1,2); hold on;
for m = 1:size(modes,1)
    x = [P.SOC_init; 0; 0; P.T_core_init; P.T_surface_init; 0];
    soh_ep=zeros(n_ep,1); qf_ep=zeros(n_ep,1);
    for ep = 1:n_ep
        x(1)=P.SOC_init;  % recharge start each episode, carry Qfade/T forward
        for k = 1:3600
            [x, obs] = battery_step_fn(x, modes{m,2}, modes{m,3});
            if obs(1) >= 1.0, break; end
        end
        qf_ep(ep)=obs(8); soh_ep(ep)=obs(9);
    end
    subplot(2,1,1); plot(1:n_ep, soh_ep,'LineWidth',2,'Color',modes{m,4},'DisplayName',modes{m,1});
    subplot(2,1,2); plot(1:n_ep, qf_ep, 'LineWidth',2,'Color',modes{m,4},'DisplayName',modes{m,1});
end
subplot(2,1,1); ylabel('SOH'); title('SOH / Qfade trend over repeated charge episodes');
legend('Location','best'); grid on;
subplot(2,1,2); ylabel('Q_{fade} (cumulative)'); xlabel('Episode'); legend('Location','best'); grid on;
fprintf('\nFigure 5 (SOH/Qfade trend) generated.\n');

% =====================================================================
% PACK-LEVEL SANITY CHECK (106s2p representative-cell scaling)
% =====================================================================
fprintf('\n=== Pack sanity check (Ns=%d, Np=%d) ===\n', P.pack.Ns, P.pack.Np);
x = [P.SOC_init; 0; 0; P.T_core_init; P.T_surface_init; 0];
[~, oc, pk] = pack_step_fn(x, P.pack.I_pack_max, 298.15);
fprintf('  I_pack=%.0fA -> I_cell=%.0fA (expect %.0f)\n', P.pack.I_pack_max, oc(5), P.pack.I_pack_max/P.pack.Np);
fprintf('  V_pack=%.1fV (= Ns*V_cell=%.1f), P_pack=%.1f kW (target ~%.0f kW)\n', ...
    pk(1), P.pack.Ns*oc(4), pk(2), P.pack.P_pack_max_kW);
fprintf('  obs width = %d (expect 9), state width = %d (expect 6)\n', numel(oc), numel(x));

fprintf('\nAll validation figures generated.\n');
end

% =====================================================================
% =====================================================================
%  EXTENDED VALIDATION (Figures 6-8) + wrapper
%  Added 2026. Calls battery_step_fn / evcs_params exactly as they exist.
%  No physics changed. No new dependencies (lhsdesign, timeit, uitable are
%  base/Statistics-toolbox MATLAB).
% =====================================================================
% =====================================================================

function rmse_mV = fig6_rmse_quantification()
%FIG6_RMSE_QUANTIFICATION  Voltage RMSE vs OCV(SOC) proxy in REST windows.
%   Charging V_terminal = OCV + I*R-drops, so it only relaxes toward OCV
%   when I=0. RMSE is therefore computed on rest samples only (the windows
%   where OCV is a valid reference for the relaxed terminal voltage).
    P = evcs_params();

    % --- existing HPPC sequence (identical to Figure 1) ---
    n_total = 1800;
    I_seq = zeros(n_total,1);
    for cycle = 0:3
        s_idx = cycle*450 + 1;
        I_seq(s_idx : s_idx+199) = 100.0;   % 100 A pulse for 200 s
    end                                     % followed by 250 s rest (I=0)

    x = [0.30; 0; 0; P.T_core_init; P.T_surface_init; 0];
    V_sim = zeros(n_total,1); V_ref = zeros(n_total,1);
    for k = 1:n_total
        [x, obs] = battery_step_fn(x, I_seq(k), 298.15);
        SOC = obs(1);
        V_sim(k) = obs(4);                                   % V_terminal
        V_ref(k) = interp1(P.OCV_SOC_bp, P.OCV_V, SOC, 'linear','extrap');
    end

    % --- RMSE on REST samples only (I==0), skip first 50 s of each rest to
    %     let the RC branches relax (otherwise transient inflates RMSE) ---
    rest_mask = (I_seq == 0);
    settle = false(n_total,1);
    for k = 2:n_total
        if I_seq(k)==0 && I_seq(k-1)~=0      % rest just started
            settle(k:min(k+49,n_total)) = true;  % mask 50 s settle
        end
    end
    eval_mask = rest_mask & ~settle;
    err = V_sim(eval_mask) - V_ref(eval_mask);
    rmse_mV = sqrt(mean(err.^2)) * 1000;

    t = (0:n_total-1)';
    figure('Name','Figure 6: Voltage RMSE vs OCV (rest windows)');
    plot(t, V_sim, 'LineWidth',1.5,'Color',[0.09 0.37 0.65],'DisplayName','V_{terminal} (sim)'); hold on;
    plot(t, V_ref, '--','LineWidth',1.2,'Color',[0.64 0.18 0.18],'DisplayName','OCV(SOC) reference');
    plot(t(eval_mask), V_sim(eval_mask), '.', 'MarkerSize',6, ...
        'Color',[0.06 0.43 0.34],'DisplayName','RMSE eval samples (rest)');
    xlabel('Time (s)'); ylabel('Voltage (V)'); grid on;
    title('Figure 6: V_{terminal} vs OCV proxy — RMSE on rest windows');
    legend('Location','best');
    yl = ylim;
    text(0.02*n_total, yl(1)+0.92*(yl(2)-yl(1)), ...
        sprintf('Rest-window RMSE = %.1f mV', rmse_mV), ...
        'FontWeight','bold','BackgroundColor',[1 1 1],'EdgeColor',[0 0 0]);

    fprintf('[Fig6] Rest-window voltage RMSE vs OCV proxy: %.2f mV\n', rmse_mV);
    fprintf('       NOTE: OCV(SOC) is a weak proxy -- the slow RC branch\n');
    fprintf('       (tau2 ~ 250-340 s) is still relaxing through the 250 s\n');
    fprintf('       rest, so this RMSE reflects RC relaxation, NOT parameter\n');
    fprintf('       accuracy. A ~1-2 mV ECM RMSE requires HPPC-measured V.\n');
end


function [rmse_min, rmse_max] = fig7_monte_carlo()
%FIG7_MONTE_CARLO  LHS +/-10% perturbation of R0/R1/R2_ref (200 samples).
%   Perturbs the SOC-breakpoint resistance VECTORS by independent scalar
%   factors (one factor per resistance, applied to the whole vector) so the
%   ECM stays well-posed. battery_step_fn reads params via persistent cache,
%   so we run the reference equations here with locally-perturbed tables --
%   identical math to battery_step_fn, only the three R tables scaled.
    P = evcs_params();
    nS = 200;
    rng(0);                          % reproducible
    lhs = lhsdesign(nS, 3);          % columns -> [R0,R1,R2] factors
    factors = 0.90 + 0.20*lhs;       % map [0,1] -> [0.90, 1.10] (+/-10%)

    % --- HPPC sequence (same as Fig 1/6) ---
    n_total = 1800;
    I_seq = zeros(n_total,1);
    for cycle = 0:3
        s_idx = cycle*450 + 1;
        I_seq(s_idx : s_idx+199) = 100.0;
    end

    % reference OCV for RMSE (rest windows)
    rest_mask = (I_seq == 0);

    V_all = zeros(nS, n_total);
    rmse_all = zeros(nS,1);
    for s = 1:nS
        fR0 = factors(s,1); fR1 = factors(s,2); fR2 = factors(s,3);
        x = [0.30; 0; 0; P.T_core_init; P.T_surface_init; 0];
        Vs = zeros(n_total,1); Vr = zeros(n_total,1);
        for k = 1:n_total
            [x, obs] = mc_step(x, I_seq(k), 298.15, P, fR0, fR1, fR2);
            Vs(k) = obs(4);
            Vr(k) = interp1(P.OCV_SOC_bp, P.OCV_V, obs(1), 'linear','extrap');
        end
        V_all(s,:) = Vs.';
        err = Vs(rest_mask) - Vr(rest_mask);
        rmse_all(s) = sqrt(mean(err.^2))*1000;
    end

    mu  = mean(V_all,1);
    sig = std(V_all,0,1);
    t = (0:n_total-1)';

    figure('Name','Figure 7: Monte Carlo sensitivity (+/-10% R0/R1/R2)');
    fill([t; flipud(t)], [mu.'-2*sig.'; flipud(mu.'+2*sig.')], ...
        [0.09 0.37 0.65], 'FaceAlpha',0.20,'EdgeColor','none', ...
        'DisplayName','\mu \pm 2\sigma'); hold on;
    plot(t, mu, 'LineWidth',1.8,'Color',[0.09 0.37 0.65],'DisplayName','mean V_{terminal}');
    xlabel('Time (s)'); ylabel('V_{terminal} (V)'); grid on;
    title(sprintf('Figure 7: Monte Carlo (N=%d LHS, R0/R1/R2 +/-10%%)', nS));
    legend('Location','best');

    rmse_min = min(rmse_all); rmse_max = max(rmse_all);
    fprintf('[Fig7] Monte Carlo RMSE across %d runs: min=%.2f mV, max=%.2f mV (mean=%.2f)\n', ...
        nS, rmse_min, rmse_max, mean(rmse_all));
end


function [x_next, obs] = mc_step(x_prev, I, T_ambient, P, fR0, fR1, fR2)
%MC_STEP  Reference equations IDENTICAL to battery_step_fn, with R0/R1/R2
%   tables scaled by (fR0,fR1,fR2). Used only by the Monte Carlo figure so
%   that battery_step_fn itself stays untouched.
    SOC=x_prev(1); V1=x_prev(2); V2=x_prev(3);
    T_core=x_prev(4); T_surface=x_prev(5); Q_fade=x_prev(6);
    R0=interp1(P.R_SOC_bp,P.R0_ref,SOC,'linear','extrap')*fR0;
    R1=interp1(P.R_SOC_bp,P.R1_ref,SOC,'linear','extrap')*fR1;
    C1=interp1(P.R_SOC_bp,P.C1_ref,SOC,'linear','extrap');
    R2=interp1(P.R_SOC_bp,P.R2_ref,SOC,'linear','extrap')*fR2;
    C2=interp1(P.R_SOC_bp,P.C2_ref,SOC,'linear','extrap');
    f=exp(P.Ea_R*(1/T_core-1/P.T_ref)); R0=R0*f; R1=R1*f; R2=R2*f;
    a1=exp(-P.Ts/(R1*C1)); a2=exp(-P.Ts/(R2*C2));
    V1=V1*a1+I*R1*(1-a1); V2=V2*a2+I*R2*(1-a2);
    OCV=interp1(P.OCV_SOC_bp,P.OCV_V,SOC,'linear','extrap');
    V_terminal=OCV+I*R0+V1+V2;
    Q_gen=I*I*R0; q_cs=(T_core-T_surface)/P.R_cs; q_sa=(T_surface-T_ambient)/P.R_sa;
    T_core=T_core+(P.Ts/P.C_core)*(Q_gen-q_cs);
    T_surface=T_surface+(P.Ts/P.C_surface)*(q_cs-q_sa);
    arr=exp(-P.Ea_over_R*(1/T_core-1/P.T_ref)); Q_fade=Q_fade+P.k_fade*abs(I)*arr*P.Ts;
    SOH=min(max(1-Q_fade/P.Qfade_EOL,0),1);
    SOC=min(max(SOC+(P.eta_c*I*P.Ts)/P.Q_nom_As,0),P.SOC_max);
    x_next=[SOC;V1;V2;T_core;T_surface;Q_fade];
    obs=[SOC;T_core;T_surface;V_terminal;I;R0;Q_gen;Q_fade;SOH];
end


function step_us = fig8_benchmark_table()
%FIG8_BENCHMARK_TABLE  Feature/cost comparison vs simpler ECMs.
    P = evcs_params();
    x0 = [P.SOC_init; 0; 0; P.T_core_init; P.T_surface_init; 0];

    % measured per-step cost of THIS model
    step_us = timeit(@() battery_step_fn(x0, 50, 298.15)) * 1e6;  % microseconds

    cols = {'Model','States','Thermal nodes','SOH','Step time (us)'};
    data = {
        'Single-RC basic',      '3', '1', 'No',  '~ (n/a)';
        'Huria 2012 Two-RC',    '4', '1', 'No',  '~ (n/a)';
        'This model',           '6', '2', 'Yes', sprintf('%.2f', step_us)
    };

    figure('Name','Figure 8: Benchmark comparison','Position',[200 200 620 200]);
    try
        uitable('Data', data, 'ColumnName', cols, ...
            'Units','normalized','Position',[0.02 0.02 0.96 0.96], ...
            'ColumnWidth',{140 60 110 50 110});
    catch
        % headless / no-GUI fallback: render as text axes
        axis off;
        txt = sprintf('%-20s %-8s %-15s %-5s %-12s\n', cols{:});
        for r = 1:size(data,1)
            txt = [txt sprintf('%-20s %-8s %-15s %-5s %-12s\n', data{r,:})]; %#ok<AGROW>
        end
        text(0.02,0.95,txt,'FontName','Courier','VerticalAlignment','top','FontSize',10);
    end
    title('Figure 8: Model benchmark (features + measured step cost)');

    fprintf('[Fig8] Measured battery_step_fn step time: %.2f us\n', step_us);
end


function run_extended_validation()
%RUN_EXTENDED_VALIDATION  Generate Figures 6-8 and print a summary report.
%   Usage:  run_extended_validation
    fprintf('\n========== EXTENDED VALIDATION (Fig 6-8) ==========\n');
    rmse_mV            = fig6_rmse_quantification();
    [rmse_min, rmse_max] = fig7_monte_carlo();
    step_us            = fig8_benchmark_table();

    fprintf('\n---------------- SUMMARY REPORT ----------------\n');
    fprintf('Fig6  rest-window voltage RMSE vs OCV : %8.2f mV\n', rmse_mV);
    fprintf('Fig7  Monte Carlo RMSE (N=200, +/-10%%): %8.2f .. %.2f mV\n', rmse_min, rmse_max);
    fprintf('Fig8  measured per-step cost          : %8.2f us\n', step_us);
    fprintf('      => ~%.0f steps/s single-thread (1 RL step = 1 call)\n', 1e6/step_us);
    fprintf('------------------------------------------------\n');
    fprintf('Note: OCV(SOC) is a REST-WINDOW proxy reference, not lab data.\n');
    fprintf('      Absolute-accuracy RMSE requires HPPC-measured V from your cell.\n');
    fprintf('================================================\n');
end