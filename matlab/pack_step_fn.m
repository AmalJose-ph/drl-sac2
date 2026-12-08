function [x_next, obs_cell, pack_obs] = pack_step_fn(x_prev, I_pack, T_ambient)
%PACK_STEP_FN  One EVCS pack-level control step (DC fast-charging framing).
%
%   [x_next, obs_cell, pack_obs] = pack_step_fn(x_prev, I_pack, T_ambient)
%
%   Translates a PACK-LEVEL action (total charger current, as the SAC agent
%   and the EVCS/tariff layer see it) into the CELL-LEVEL current the
%   validated Two-RC physics core actually simulates, then translates the
%   cell-level result back up to pack-level observables (voltage, power,
%   cost-relevant quantities).
%
%   SCALING RULE (documented in evcs_params.m section 7, P.pack):
%   ------------------------------------------------------------
%     Pack = Ns cells in series x Np strings in parallel.
%     I_cell = I_pack / Np                  (parallel strings split current;
%                                             assumed current-balanced --
%                                             cell-to-cell imbalance is a
%                                             stated simplification, not
%                                             modelled)
%     V_pack = Ns * V_cell                  (series cells sum voltage)
%     P_pack = V_pack * I_pack               [W]
%
%   The underlying physics is UNCHANGED -- this is a thin translation layer
%   around the already-validated battery_step_fn, not a new physics model.
%   One representative cell is simulated; pack quantities are derived from it.
%
%   Inputs
%   ------
%   x_prev     : 6x1 electrochemical state of the REPRESENTATIVE CELL
%                [SOC; V1; V2; T_core; T_surface; Q_fade] (same as battery_step_fn)
%   I_pack     : scalar, total pack (charger) current [A], the SAC action
%   T_ambient  : scalar, ambient temperature [K]
%
%   Outputs
%   -------
%   x_next     : 6x1 next cell state (feed back into the next call)
%   obs_cell   : 9x1 cell-level observation, same layout as battery_step_fn:
%                [SOC, T_core, T_surface, V_terminal_cell, I_cell,
%                 R_internal, Q_gen, Q_fade, SOH]
%   pack_obs   : 4x1 pack-level observation:
%                [V_pack, P_pack_kW, I_pack, SOC]
%                (SOC repeated here since it is the same at pack and cell
%                level under the current-balanced assumption)
%
%   Amal Joseph & Benat Shaji | CUSAT 2026

    persistent P
    if isempty(P)
        P = evcs_params();
    end

    % ---- pack action -> cell action -------------------------------
    I_cell = I_pack / P.pack.Np;

    % Clamp at the CELL level to the static charger limits first.
    I_cell = min(max(I_cell, P.I_charge_min), P.I_charge_max);

    % =================================================================
    % CC-CV BMS CURRENT CLAMP (voltage-limited charging)
    % -----------------------------------------------------------------
    %   A real DC fast charger / BMS will NOT let terminal voltage exceed
    %   the cell's safe ceiling V_cell_max. When the commanded current would
    %   drive V_terminal above V_cell_max, the current is reduced so that
    %   V_terminal == V_cell_max (the constant-voltage phase). This makes the
    %   charge a proper CC-CV profile: constant current at low SOC, tapering
    %   current at high SOC -- exactly how Li-ion cells are charged.
    %
    %   This is a GUARD in front of the validated physics, NOT a change to
    %   it: battery_step_fn's equations are untouched. The NASA validation
    %   (a discharge test) is unaffected -- this clamp only acts on charge
    %   current. The limiting current is solved in CLOSED FORM because
    %   V_terminal is affine in I:
    %
    %     V_terminal = OCV + I*R0 + V1_next + V2_next
    %                = OCV + V1*a1 + V2*a2
    %                       + I*[ R0 + R1*(1-a1) + R2*(1-a2) ]
    %
    %   Setting V_terminal = V_cell_max and solving for I gives I_vmax below.
    %   The actual current applied is min(commanded, I_vmax), floored at 0.
    % =================================================================
    if I_cell > 0
        SOC0 = x_prev(1); V1_0 = x_prev(2); V2_0 = x_prev(3); Tcore0 = x_prev(4);

        R0 = interp1(P.R_SOC_bp, P.R0_ref, SOC0, 'linear', 'extrap');
        R1 = interp1(P.R_SOC_bp, P.R1_ref, SOC0, 'linear', 'extrap');
        C1 = interp1(P.R_SOC_bp, P.C1_ref, SOC0, 'linear', 'extrap');
        R2 = interp1(P.R_SOC_bp, P.R2_ref, SOC0, 'linear', 'extrap');
        C2 = interp1(P.R_SOC_bp, P.C2_ref, SOC0, 'linear', 'extrap');

        % Same Arrhenius R-scaling battery_step_fn uses (on T_core).
        Rf = exp(P.Ea_R * (1/Tcore0 - 1/P.T_ref));
        R0 = R0*Rf; R1 = R1*Rf; R2 = R2*Rf;

        a1 = exp(-P.Ts/(R1*C1));
        a2 = exp(-P.Ts/(R2*C2));

        OCV = interp1(P.OCV_SOC_bp, P.OCV_V, SOC0, 'linear', 'extrap');

        denom = R0 + R1*(1-a1) + R2*(1-a2);
        I_vmax = (P.V_cell_max - OCV - V1_0*a1 - V2_0*a2) / denom;

        if I_vmax < 0, I_vmax = 0; end       % already at/over Vmax -> no current
        if I_cell > I_vmax, I_cell = I_vmax; end
    end

    % ---- run the validated, unchanged cell physics -----------------
    [x_next, obs_cell] = battery_step_fn(x_prev, I_cell, T_ambient);

    % ---- cell result -> pack observables ----------------------------
    V_cell   = obs_cell(4);   % V_terminal is index 4 in dual-node obs
    SOC      = obs_cell(1);
    V_pack   = P.pack.Ns * V_cell;
    I_pack_actual = I_cell * P.pack.Np;     % == I_pack, post-clamp
    P_pack_kW = V_pack * I_pack_actual / 1000;

    pack_obs = [V_pack; P_pack_kW; I_pack_actual; SOC];
end