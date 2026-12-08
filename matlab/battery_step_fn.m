function [x_next, obs] = battery_step_fn(x_prev, I_charger, T_ambient)
%BATTERY_STEP_FN  Standalone pure-function discrete battery step (dual-node).
%
%   [x_next, obs] = battery_step_fn(x_prev, I_charger, T_ambient)
%
%   Identical equations to the battery_step block inside EVCS_Battery_2RC.slx,
%   but callable directly from Python via the MATLAB Engine with no Simulink
%   in the loop -- this is the fast path for SAC training.
%
%   UPGRADE (2026): single lumped T_cell replaced by a DUAL-NODE core/surface
%   electrothermal network; SOH proxy added to the observation. The Two-RC
%   ECM, OCV-SOC lookup, SOC update, Arrhenius R-scaling and Qfade proxy are
%   UNCHANGED -- only the thermal layer and observation are extended.
%
%   x_prev : 6x1 [SOC; V1; V2; T_core; T_surface; Q_fade]
%   returns x_next (6x1) and obs (9x1):
%     obs = [SOC; T_core; T_surface; V_terminal; I_charger;
%            R_internal; Q_gen; Q_fade; SOH]
%
%   Parameters are read from evcs_params() once and cached (persistent).
%   SAFE: the function is pure w.r.t. (x_prev, I, T_ambient); cache holds only
%   constant parameters. State lives entirely in x_prev/x_next.
%
%   Amal Joseph & Benat Shaji | CUSAT 2026

    persistent P
    if isempty(P)
        P = evcs_params();
    end

    SOC=x_prev(1); V1=x_prev(2); V2=x_prev(3);
    T_core=x_prev(4); T_surface=x_prev(5); Q_fade=x_prev(6);
    I = I_charger;

    R0 = interp1(P.R_SOC_bp, P.R0_ref, SOC, 'linear', 'extrap');
    R1 = interp1(P.R_SOC_bp, P.R1_ref, SOC, 'linear', 'extrap');
    C1 = interp1(P.R_SOC_bp, P.C1_ref, SOC, 'linear', 'extrap');
    R2 = interp1(P.R_SOC_bp, P.R2_ref, SOC, 'linear', 'extrap');
    C2 = interp1(P.R_SOC_bp, P.C2_ref, SOC, 'linear', 'extrap');

    % Temperature-dependent resistance scaling (Arrhenius, evcs_params 3b).
    % Scaled by T_CORE (heat is generated in the core; R responds to core T).
    R_temp_factor = exp(P.Ea_R * (1/T_core - 1/P.T_ref));
    R0 = R0 * R_temp_factor;
    R1 = R1 * R_temp_factor;
    R2 = R2 * R_temp_factor;

    a1 = exp(-P.Ts/(R1*C1));
    a2 = exp(-P.Ts/(R2*C2));
    V1 = V1*a1 + I*R1*(1-a1);
    V2 = V2*a2 + I*R2*(1-a2);

    OCV = interp1(P.OCV_SOC_bp, P.OCV_V, SOC, 'linear', 'extrap');
    V_terminal = OCV + I*R0 + V1 + V2;

    % ---- DUAL-NODE thermal network (forward Euler) ----
    %   C_core    dT_core/dt = Q_gen - (T_core - T_surface)/R_cs
    %   C_surface dT_surf/dt = (T_core - T_surface)/R_cs
    %                              - (T_surface - T_amb)/R_sa
    Q_gen   = I*I*R0;                       % heat generated AT THE CORE
    q_cs    = (T_core - T_surface)/P.R_cs;  % core -> surface
    q_sa    = (T_surface - T_ambient)/P.R_sa; % surface -> ambient
    T_core    = T_core    + (P.Ts/P.C_core)   *(Q_gen - q_cs);
    T_surface = T_surface + (P.Ts/P.C_surface)*(q_cs  - q_sa);

    % ---- Arrhenius fade proxy (driven by core temperature) ----
    arr    = exp(-P.Ea_over_R*(1/T_core - 1/P.T_ref));
    Q_fade = Q_fade + P.k_fade*abs(I)*arr*P.Ts;

    % ---- SOH proxy from cumulative Qfade ----
    SOH = 1 - Q_fade/P.Qfade_EOL;
    if SOH > 1, SOH = 1; end
    if SOH < 0, SOH = 0; end

    SOC = SOC + (P.eta_c*I*P.Ts)/P.Q_nom_As;
    SOC = min(max(SOC,0), P.SOC_max);

    x_next = [SOC; V1; V2; T_core; T_surface; Q_fade];
    obs    = [SOC; T_core; T_surface; V_terminal; I; R0; Q_gen; Q_fade; SOH];
end