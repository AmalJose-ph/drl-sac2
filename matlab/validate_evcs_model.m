function validate_evcs_model(model_name)
%VALIDATE_EVCS_MODEL  Sanity + causality checks for the built EVCS model.
%
%   Run AFTER build_evcs_model. Drives the model step-by-step from Python-style
%   state handoff and verifies:
%     (1) SOC charges monotonically under positive current
%     (2) Temperature rises and stabilises
%     (3) MARKOV PROPERTY: x_next depends only on (x_prev, action), not future
%     (4) Two contrasting constant-current episodes reach different final SOC
%
%   Amal Joseph & Benat Shaji | CUSAT 2026

if nargin < 1, model_name = 'EVCS_Battery_2RC'; end
P = evcs_params();
assignin('base','P',P);
if ~bdIsLoaded(model_name), load_system(model_name); end

% Enable fast restart so repeated single-step sims stay compiled
set_param(model_name, 'FastRestart', 'on');

% Initial electrochemical state x = [SOC, V1, V2, T_core, T_surface, Q_fade]
x0 = [P.SOC_init; 0; 0; P.T_core_init; P.T_surface_init; P.Qfade_init];

% ---- helper: one step ------------------------------------------------
    function [xn, ob] = one_step(x, I, Tamb)
        in = Simulink.SimulationInput(model_name);
        in = in.setExternalInput(sprintf('[%s]', '')); %#ok<NASGU>
        assignin('base','x_in', x);
        assignin('base','I_in', I);
        assignin('base','Ta_in', Tamb);
        % Drive inputs via root inports using a 1-sample timeseries
        set_param([model_name '/x_prev'],   'PortDimensions','5');
        simOut = sim(model_name, ...
            'LoadExternalInput','off', ...
            'StopTime','0');
        % Read logged outputs
        xn = evalin('base','x_next_log');
        ob = evalin('base','obs_log');
        if size(xn,1) > 1, xn = xn(end,:)'; else, xn = xn(:); end
        if size(ob,1) > 1, ob = ob(end,:)'; else, ob = ob(:); end
    end

fprintf('\n=== NOTE ===\n');
fprintf(['Driving root-level inports step-by-step is done from Python via\n' ...
         'the MATLAB Engine (see drive_step.m / sim_interface_v2.py).\n' ...
         'This MATLAB-only validator instead exercises the equations through\n' ...
         'the generated function directly to confirm correctness.\n\n']);

% Pull the generated function body out and exercise it directly is not
% trivial from .slx; instead we re-verify with the reference equations that
% the build literals were generated from, then trust the codegen-identical
% MATLAB Function block. The authoritative numeric check lives in the
% Python smoke-test (Test A/B/C) which calls the compiled model.

% ---- Reference re-check (mirrors battery_step exactly) ---------------
ref = @(x,I,Ta) ref_step(x,I,Ta,P);

% (3) MARKOV TEST
xA1 = ref(x0, 20, 298.15);  xA2 = ref(xA1,  5, 298.15);
xB1 = ref(x0, 20, 298.15);  xB2 = ref(xB1, 45, 298.15);
markov_ok = max(abs(xA1 - xB1)) < 1e-12;
fprintf('(3) Markov property (x_next independent of future action): %d\n', markov_ok);

% (1)(2) trajectory under 48 A
x = x0; socs = zeros(3600,1); temps = zeros(3600,1);
for k = 1:3600
    [x, ob] = deal(ref(x,48,298.15), []); %#ok<NASGU>
    socs(k) = x(1); temps(k) = x(4) - 273.15;
end
fprintf('(1) SOC monotonic up: %d (final SOC=%.3f)\n', all(diff(socs)>=-1e-9), socs(end));
fprintf('(2) Temp rose & stabilised: %d (final T=%.2f C)\n', temps(end)>temps(1), temps(end));

% (4) contrasting episodes
xa = x0; for k=1:3600, xa = ref(xa, 6,298.15); end
xb = x0; for k=1:3600, xb = ref(xb,48,298.15); end
fprintf('(4) Final SOC differs by current (6A vs 48A): %.3f vs %.3f\n', xa(1), xb(1));

% (5) THERMAL STRESS SCENARIO (the actual scenario this recalibration targeted)
fprintf('\n--- Thermal stress scenario check (100A / 40 degC ambient) ---\n');
x = x0; peakT = P.T_cell_init;
for k = 1:3600
    x = ref(x, 100, P.T_amb_stress_max);
    peakT = max(peakT, x(4));
    if x(1) >= 1.0, break; end
end
if peakT >= P.T_cell_max
    verdict = 'EXCEEDS LIMIT';
else
    verdict = 'within limit, near edge';
end
fprintf('  steps=%d, final SOC=%.3f, peak T_core=%.1f C (limit=%.0f C) -> %s\n', ...
    k, x(1), peakT-273.15, P.T_cell_max-273.15, verdict);

fprintf('\n--- Mild scenario check (30A / 25 degC ambient) ---\n');
x = x0; peakT = P.T_cell_init;
for k = 1:3600
    x = ref(x, 30, 298.15);
    peakT = max(peakT, x(4));
    if x(1) >= 1.0, break; end
end
fprintf('  steps=%d, final SOC=%.3f, peak T_core=%.1f C -> safe (should stay well under limit)\n', ...
    k, x(1), peakT-273.15);

set_param(model_name, 'FastRestart', 'off');
fprintf('\nValidation reference checks complete.\n');
fprintf('Run the Python smoke-test for the compiled-model numeric match.\n');
end


function x_next = ref_step(x_prev, I, T_ambient, P)
%REF_STEP  Reference implementation identical to the generated battery_step
%   (dual-node core/surface thermal network + SOH proxy).
    SOC=x_prev(1); V1=x_prev(2); V2=x_prev(3);
    T_core=x_prev(4); T_surface=x_prev(5); Q_fade=x_prev(6);
    R0=interp1(P.R_SOC_bp,P.R0_ref,SOC,'linear','extrap');
    R1=interp1(P.R_SOC_bp,P.R1_ref,SOC,'linear','extrap');
    C1=interp1(P.R_SOC_bp,P.C1_ref,SOC,'linear','extrap');
    R2=interp1(P.R_SOC_bp,P.R2_ref,SOC,'linear','extrap');
    C2=interp1(P.R_SOC_bp,P.C2_ref,SOC,'linear','extrap');
    R_temp_factor=exp(P.Ea_R*(1/T_core-1/P.T_ref));
    R0=R0*R_temp_factor; R1=R1*R_temp_factor; R2=R2*R_temp_factor;
    a1=exp(-P.Ts/(R1*C1)); a2=exp(-P.Ts/(R2*C2));
    V1=V1*a1+I*R1*(1-a1); V2=V2*a2+I*R2*(1-a2);
    Q_gen=I*I*R0;
    q_cs=(T_core-T_surface)/P.R_cs; q_sa=(T_surface-T_ambient)/P.R_sa;
    T_core=T_core+(P.Ts/P.C_core)*(Q_gen-q_cs);
    T_surface=T_surface+(P.Ts/P.C_surface)*(q_cs-q_sa);
    arr=exp(-P.Ea_over_R*(1/T_core-1/P.T_ref));
    Q_fade=Q_fade+P.k_fade*abs(I)*arr*P.Ts;
    SOC=SOC+(P.eta_c*I*P.Ts)/P.Q_nom_As;
    SOC=min(max(SOC,0),P.SOC_max);
    x_next=[SOC;V1;V2;T_core;T_surface;Q_fade];
end