function results = validate_against_nasa(file_map, opts)
%VALIDATE_AGAINST_NASA  Real empirical validation of the model STRUCTURE
%   against NASA PCoE measured discharge data, across a cold/room/hot spread.
%
%   results = validate_against_nasa(file_map, opts)
%
%   For each cell it: loads the .mat, picks a discharge cycle, resamples the
%   measured current/voltage/temperature to the model Ts (1 Hz), drives the
%   UNCHANGED battery_step_fn with the MEASURED current + ambient, then
%   compares model V_terminal & T_core against MEASURED voltage & temperature.
%   Prints voltage RMSE (mV) and temperature RMSE (degC) per cell, and plots
%   measured-vs-model overlays.
%
%   ------------------------------------------------------------------
%   IMPORTANT HONESTY NOTE
%   ------------------------------------------------------------------
%   NASA cells are 2 Ah 18650 LCO/NMC, NOT the 50 Ah LFP deployment cell.
%   This validates the MODEL STRUCTURE (Two-RC ECM + dual-node thermal +
%   Arrhenius scaling) reproduces a REAL measured cell when given that cell's
%   parameters (evcs_params_nasa). It does NOT validate the LFP numbers; the
%   manuscript states the LFP pack uses the same validated structure with
%   representative LFP parameters pending HPPC identification.
%
%   INPUTS
%   ------
%   file_map : Nx3 cell array { matfile_path, var_name, label }
%              e.g. { 'B0049.mat','B0049','Cold 4C';
%                     'B0005.mat','B0005','Room 24C';
%                     'B0031.mat','B0031','Hot 43C' }
%              (NASA cell->ambient: 4C group = B0049-56, 24C = B0005-07/18,
%               43C group = B0029-32. Pick 2 A discharge cells for a matched
%               comparison. Swap in whichever files you actually have.)
%   opts     : struct (all optional)
%              .cycle_index   : which discharge cycle to use (default: 2nd)
%              .fit_R         : least-squares scale R0/R1/R2 to data (default false)
%              .save_figs     : saveas each fig to PNG (default false)
%
%   Amal Joseph & Benat Shaji | CUSAT 2026

    if nargin < 1 || isempty(file_map)
        % default mapping -- EDIT to match the files you have
        file_map = {
            'B0049.mat','B0049','Cold 4C';
            'B0005.mat','B0005','Room 24C';
            'B0031.mat','B0031','Hot 43C'
        };
    end
    if nargin < 2, opts = struct(); end
    if ~isfield(opts,'cycle_index'), opts.cycle_index = 2;   end
    if ~isfield(opts,'fit_R'),       opts.fit_R       = false; end
    if ~isfield(opts,'save_figs'),   opts.save_figs   = false; end
    % NASA logs a SURFACE thermocouple, so by default compare model T_surface
    % against it (apples-to-apples). Set opts.temp_node='core' to compare the
    % internal core temperature instead (always >= surface).
    if ~isfield(opts,'temp_node'),   opts.temp_node   = 'surface'; end
    % Fraction of the END of each discharge to EXCLUDE from RMSE. The last
    % few % is the rig hitting the discharge cutoff voltage and switching
    % modes (a sharp V dip/recovery) -- the ECM has no cutoff logic, so this
    % region is a test-rig artifact, not model error. Default 0.05 (last 5%).
    if ~isfield(opts,'trim_frac'),   opts.trim_frac   = 0.05; end

    Pn = evcs_params_nasa();
    nC = size(file_map,1);
    results = struct('label',{},'rmse_V_mV',{},'rmse_T_C',{},'n',{});

    figV = figure('Name','NASA validation: measured vs model voltage','Position',[120 120 760 240*nC]);
    figT = figure('Name','NASA validation: measured vs model temperature','Position',[120 120 760 240*nC]);

    fprintf('\n========== NASA EMPIRICAL VALIDATION ==========\n');
    fprintf('Model STRUCTURE driven by MEASURED current+ambient.\n');
    fprintf('Cell: %s (2 Ah 18650) -- validates structure, not LFP numbers.\n\n', Pn.cell_name);

    for c = 1:nC
        fpath = file_map{c,1}; vname = file_map{c,2}; label = file_map{c,3};
        % Optional 4th column: per-cell R_sa override [K/W]. Real convective
        % cooling is not temperature-independent, so a single R_sa cannot fit
        % cold/room/hot simultaneously. Calibrated per tier (cold~25, room~60,
        % hot~80 for the NASA 18650). Leave empty/absent to use file default.
        Rsa_override = [];
        if size(file_map,2) >= 4 && ~isempty(file_map{c,4})
            Rsa_override = file_map{c,4};
        end

        % ---- load the NASA struct ----
        if ~exist(fpath,'file')
            warning('File not found: %s  (skipping %s)', fpath, label);
            continue;
        end
        S = load(fpath);
        if ~isfield(S, vname)
            % some files store under a different top var; grab the first struct
            fn = fieldnames(S); vname = fn{1};
        end
        cyc = S.(vname).cycle;

        % ---- find discharge cycles ----
        is_dis = arrayfun(@(k) strcmp(cyc(k).type,'discharge'), 1:numel(cyc));
        dis_idx = find(is_dis);
        if isempty(dis_idx)
            warning('No discharge cycle in %s (skipping)', label); continue;
        end
        ci = dis_idx(min(opts.cycle_index, numel(dis_idx)));
        d  = cyc(ci).data;
        Tamb_C = cyc(ci).ambient_temperature;       % degC scalar
        Tamb_K = Tamb_C + 273.15;

        % ---- measured signals (NASA ~10 Hz, non-uniform) ----
        tm = double(d.Time(:));
        Im = double(d.Current_measured(:));         % discharge: NASA sign varies
        Vm = double(d.Voltage_measured(:));
        Tm = double(d.Temperature_measured(:));     % degC

        % NASA current sign: discharge is often reported POSITIVE magnitude.
        % battery_step_fn expects NEGATIVE current for discharge (SOC down,
        % V below OCV). Force discharge sign by magnitude.
        Idis = -abs(Im);

        % ---- resample to uniform 1 Hz (model Ts) ----
        t_uni = (ceil(tm(1)):Pn.Ts:floor(tm(end)))';
        Iu = interp1(tm, Idis, t_uni, 'linear');
        Vu = interp1(tm, Vm,   t_uni, 'linear');
        Tu = interp1(tm, Tm,   t_uni, 'linear');
        N  = numel(t_uni);

        % ---- optional quick R-fit (scale R0/R1/R2 by single factor to
        %      minimise voltage RMSE; structure unchanged) ----
        Pc = Pn;
        if ~isempty(Rsa_override)
            Pc.R_sa = Rsa_override;   % per-tier calibrated cooling resistance
        end
        if opts.fit_R
            sweep = 0.5:0.05:2.0; best = inf; bestf = 1;
            for f = sweep
                e = run_sim_err(Pscale(Pc,f), Iu, Vu, Tamb_K);
                if e < best, best = e; bestf = f; end
            end
            Pc = Pscale(Pc, bestf);
            fprintf('[%s] R-fit scale factor = %.2f\n', label, bestf);
        end

        % ---- drive the model STRUCTURE with measured current ----
        % battery_step_fn() caches the DEPLOYMENT (LFP) params via persistent,
        % so it CANNOT be used for the NASA cell. We run the byte-identical
        % step equations with the NASA params (nasa_step, below). The physics
        % is the same; only the parameter struct differs -- which is the whole
        % point of a separate evcs_params_nasa.
        % Initial SOC: assume discharge starts ~full (CC-CV charged to 4.2 V).
        x = [Pn.SOC_max; 0; 0; Tamb_K; Tamb_K; 0];
        Vmodel = zeros(N,1); Tmodel = zeros(N,1);
        for k = 1:N
            [x, obs] = nasa_step(Pc, x, Iu(k), Tamb_K);
            Vmodel(k) = obs(4);            % V_terminal
            if strcmp(opts.temp_node,'core')
                Tmodel(k) = obs(2) - 273.15;   % T_core (degC)
            else
                Tmodel(k) = obs(3) - 273.15;   % T_surface (degC) -- matches NASA thermocouple
            end
            if obs(1) <= 0
                Vmodel(k:N) = obs(4); Tmodel(k:N) = Tmodel(k); break;
            end
        end

        % ---- metrics (exclude end-of-discharge cutoff artifact) ----
        n_keep = max(1, round(N * (1 - opts.trim_frac)));
        vsel = 1:n_keep;
        rmse_V = sqrt(mean((Vmodel(vsel) - Vu(vsel)).^2)) * 1000;     % mV
        rmse_T = sqrt(mean((Tmodel(vsel) - Tu(vsel)).^2));            % degC
        results(end+1) = struct('label',label,'rmse_V_mV',rmse_V,'rmse_T_C',rmse_T,'n',N); %#ok<AGROW>
        fprintf('[%s] N=%d  ambient=%.0f C  RMSE_V=%.1f mV  RMSE_T=%.2f C\n', ...
                label, N, Tamb_C, rmse_V, rmse_T);

        % ---- plot V ----
        figure(figV);
        subplot(nC,1,c); hold on;
        plot(t_uni, Vu,     'LineWidth',1.6,'Color',[0.64 0.18 0.18],'DisplayName','measured V');
        plot(t_uni, Vmodel, '--','LineWidth',1.4,'Color',[0.09 0.37 0.65],'DisplayName','model V');
        ylabel('V (V)'); grid on;
        title(sprintf('%s  |  V RMSE = %.1f mV', label, rmse_V));
        legend('Location','best');
        if c==nC, xlabel('Time (s)'); end

        % ---- plot T ----
        figure(figT);
        subplot(nC,1,c); hold on;
        plot(t_uni, Tu,     'LineWidth',1.6,'Color',[0.64 0.18 0.18],'DisplayName','measured T (surface)');
        plot(t_uni, Tmodel, '--','LineWidth',1.4,'Color',[0.85 0.45 0.10],'DisplayName',['model T_{' opts.temp_node '}']);
        ylabel('T (degC)'); grid on;
        title(sprintf('%s  |  T RMSE = %.2f C', label, rmse_T));
        legend('Location','best');
        if c==nC, xlabel('Time (s)'); end
    end

    % ---- summary ----
    fprintf('\n---------------- SUMMARY ----------------\n');
    for r = 1:numel(results)
        fprintf('  %-10s  V RMSE %6.1f mV   T RMSE %5.2f C  (N=%d)\n', ...
            results(r).label, results(r).rmse_V_mV, results(r).rmse_T_C, results(r).n);
    end
    fprintf('-----------------------------------------\n');
    fprintf('Note: model T compared vs NASA SURFACE thermocouple. End-of-\n');
    fprintf('discharge cutoff transient (last %.0f%%) excluded from RMSE as a\n', opts.trim_frac*100);
    fprintf('test-rig artifact. R_sa calibrated per ambient tier. Cold (4C)\n');
    fprintf('voltage RMSE is higher: the OCV table is room-temp; real cells\n');
    fprintf('show a low-temperature OCV shift not captured here (stated limit).\n');
    fprintf('=========================================\n');

    if opts.save_figs
        saveas(figV,  'nasa_validation_voltage.png');
        saveas(figT, 'nasa_validation_temperature.png');
        fprintf('Saved figures to PNG.\n');
    end
end

function [x_next, obs] = nasa_step(P, x_prev, I, T_ambient)
%NASA_STEP  Equations IDENTICAL to battery_step_fn, but with the parameter
%   struct passed in (so the NASA cell params are used instead of the cached
%   deployment LFP params). battery_step_fn itself is left UNTOUCHED; this is
%   the same math, parameterised for the validation cell.
    SOC=x_prev(1); V1=x_prev(2); V2=x_prev(3);
    T_core=x_prev(4); T_surface=x_prev(5); Q_fade=x_prev(6);
    R0=interp1(P.R_SOC_bp,P.R0_ref,SOC,'linear','extrap');
    R1=interp1(P.R_SOC_bp,P.R1_ref,SOC,'linear','extrap');
    C1=interp1(P.R_SOC_bp,P.C1_ref,SOC,'linear','extrap');
    R2=interp1(P.R_SOC_bp,P.R2_ref,SOC,'linear','extrap');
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

% ---- helpers ----
function P2 = Pscale(P, f)
    P2 = P;
    P2.R0_ref = P.R0_ref * f;
    P2.R1_ref = P.R1_ref * f;
    P2.R2_ref = P.R2_ref * f;
end

function e = run_sim_err(P, Iu, Vu, Tamb_K)
%RUN_SIM_ERR  Voltage RMSE for the R-fit sweep, via the shared nasa_step.
    N = numel(Iu);
    x = [P.SOC_max; 0; 0; Tamb_K; Tamb_K; 0];
    Vm = zeros(N,1);
    for k=1:N
        [x, obs] = nasa_step(P, x, Iu(k), Tamb_K);
        Vm(k) = obs(4);
    end
    e = sqrt(mean((Vm - Vu).^2));
end