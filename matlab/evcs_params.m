function P = evcs_params()
%EVCS_PARAMS  Parameter set for the thermal- and tariff-aware EVCS-DRL battery model.
%
%   P = EVCS_PARAMS() returns a struct of all electrical, thermal, and
%   aging parameters for the explicit Two-RC equivalent-circuit model (ECM)
%   used by the EVCS-DRL environment.
%
%   The Two-RC topology and its temperature/SOC-dependent parameterisation
%   follow Huria, Ceraolo, Gazzarri & Jackey, "High fidelity electrical
%   model with thermal dependence for characterization and simulation of
%   high power lithium battery cells," 2012 IEEE Int. Electric Vehicle
%   Conf. (IEVC). Discrete-time RC update equations follow the standard
%   zero-order-hold formulation (see Plett, "Battery Management Systems,
%   Vol. I", Artech House, 2015).
%
%   NOTE ON PARAMETER VALUES
%   ------------------------
%   The resistance/capacitance values below are representative of a high-power
%   LiFePO4 cell and sit within the ranges reported in the SOC-estimation
%   literature for LFP chemistry. They are intended as a documented, defensible
%   baseline. For a final manuscript you should REPLACE the lookup-table values
%   in this file with parameters identified from your own HPPC test data; the
%   model structure does not change, only the numbers in the tables.
%
%   Amal Joseph & Benat Shaji | CUSAT 2026

% =====================================================================
% 0. GLOBAL / SIMULATION
% =====================================================================
P.Ts        = 1.0;          % [s]  discrete sample time (1 Hz control)
P.T_ref     = 298.15;       % [K]  reference temperature (25 degC) for Arrhenius
P.cell_name = 'LFP_highpower_2RC';

% =====================================================================
% 1. CAPACITY / COULOMBIC
% =====================================================================
P.Q_nom_Ah  = 40.0;         % [Ah]  nominal cell capacity. DEPLOYMENT CELL:
                            %       ThunderSky Winston LFP040AHA (40 Ah LFP
                            %       prismatic), the cell whose HPPC-identified
                            %       ECM parameters are used below. Re-specced
                            %       from a generic 50Ah to this real, cited cell
                            %       so every R/C value traces to a published
                            %       identification (Kobylinski et al., Energies
                            %       2023, 16(17):6239) with NO capacity scaling.
P.Q_nom_As  = P.Q_nom_Ah * 3600;  % [A.s] capacity in coulombs (for SOC integration)
P.eta_c     = 0.99;         % [-]  coulombic efficiency (charge)
P.SOC_init  = 0.20;         % [-]  default initial SOC at episode start
P.SOC_min   = 0.05;         % [-]  hard floor
P.SOC_max   = 1.00;         % [-]  hard ceiling

% =====================================================================
% 2. OCV-SOC LOOKUP  (open-circuit voltage vs state of charge)
% ---------------------------------------------------------------------
%   LFP cells have a characteristically FLAT OCV-SOC curve with a small
%   plateau between ~0.2 and ~0.9 SOC. This flatness is exactly why SOC
%   estimation is hard for LFP and why an RC-dynamics model matters.
%   Breakpoints span SOC = 0 .. 1.
% =====================================================================
P.OCV_SOC_bp = [0.00 0.05 0.10 0.20 0.30 0.40 0.50 ...
                0.60 0.70 0.80 0.90 0.95 1.00];        % [-]
P.OCV_V      = [2.80 3.05 3.18 3.22 3.26 3.28 3.30 ...
                3.31 3.32 3.33 3.36 3.45 3.60];        % [V]
% (Monotone increasing dOCV/dSOC > 0 across the range, per LFP literature.)

% =====================================================================
% 3. ECM RESISTANCES & CAPACITANCES  (Two-RC: R0, R1/C1, R2/C2)
% ---------------------------------------------------------------------
%   Parameters depend on SOC and temperature. For a first build we use
%   SOC-dependent 1-D lookups at the reference temperature and apply an
%   Arrhenius-style temperature scaling to R0 (see section 5). For the
%   final paper, expand these to full 2-D (SOC x T) breakpoint tables.
% =====================================================================
P.R_SOC_bp = [0.05 0.20 0.40 0.60 0.80 1.00];   % [-] SOC breakpoints for R/C tables

% ---------------------------------------------------------------------
% SOURCE: All R0/R1/R2/C1/C2 values below are the HPPC-identified Two-RC
% parameters for the ThunderSky Winston LFP040AHA (40 Ah LFP) cell reported
% by Kobylinski et al., "HPPC Test Methodology Using LFP Battery Cell
% Identification Tests as an Example," Energies 2023, 16(17):6239, Table 4.
% That paper gives each parameter as a 3rd-order polynomial in SOC,
% R(SOC) = a + b*SOC + c*SOC^2 + d*SOC^3 (Levenberg-Marquardt fit to HPPC
% pulses). The arrays below are those polynomials EVALUATED EXACTLY at the
% SOC breakpoints above (no interpolation error, no capacity scaling --
% this IS the 40 Ah cell). Time constants tau1 = R1*C1 ~ 4-7 s and
% tau2 = R2*C2 ~ 45-105 s, consistent with the paper's reported transients.
% ---------------------------------------------------------------------

% Ohmic resistance R0 at T_ref=298.15K (25 degC)  [ohm]
P.R0_ref   = [0.003264 0.002642 0.002248 0.002164 0.002184 0.002105];

% First (fast) RC branch -- short-term polarisation, at T_ref
P.R1_ref   = [0.000906 0.000789 0.000720 0.000724 0.000775 0.000845];   % [ohm]
P.C1_ref   = [4992 4582 6032 8266 9656 8569];                            % [F]
%   tau1 = R1*C1  ~  4.5 .. 7.5 s  (fast transient, at T_ref)

% Second (slow) RC branch -- long-term diffusion polarisation, at T_ref
P.R2_ref   = [0.004944 0.002490 0.001371 0.001617 0.002038 0.001439];   % [ohm]
P.C2_ref   = [21298 32661 43884 48755 45236 31290];                      % [F]
%   tau2 = R2*C2  ~  45 .. 105 s (slow diffusion, at T_ref)

% =====================================================================
% 3b. TEMPERATURE DEPENDENCE OF RESISTANCE (Arrhenius scaling)
% ---------------------------------------------------------------------
%   R(T_core) = R_ref(SOC) * exp( Ea_R * (1/T_core - 1/T_ref) )
%
%   Applied multiplicatively to R0, R1, and R2 (capacitances C1, C2 left
%   unscaled -- a documented first-order simplification; the literature
%   shows the SOC-dependence SHAPE also changes with temperature, which
%   this multiplicative model does not capture).
%
%   Ea_R derived from a literature-reported anchor: internal resistance
%   increases by ~3x its room-temperature value at 0 degC (NREL/Saft
%   high-power Li-ion characterisation, cross-validated against
%   manufacturer data). Solving exp(Ea_R*(1/273.15 - 1/298.15)) = 3.0
%   gives Ea_R ~ 3579 K. This produces a ~2.5x factor at 4 degC (the NASA
%   cold tier) and ~0.5x at 43 degC (the NASA hot tier), consistent with
%   the qualitative trend reported across multiple sources: resistance
%   decreases monotonically as temperature rises from ~5 to ~45 degC.
%
%   IMPORTANT: this scaling is applied using T_CORE (internal state), not
%   T_ambient -- resistance responds to the core temperature, which may
%   differ substantially from ambient under sustained high current.
% =====================================================================
P.Ea_R = 3578.8;   % [K] resistance-temperature activation term

% =====================================================================
% 4. THERMAL SUBSYSTEM  (DUAL-NODE core/surface electrothermal network)
% ---------------------------------------------------------------------
%   UPGRADE: the previous single lumped T_cell node is replaced by a
%   two-node (core/surface) thermal network. This is the standard reduced-
%   order electrothermal structure reported in:
%     - Huang et al., "A Novel Electro-Thermal Model of Li-ion Batteries
%       Using Power as the Input," Electronics 2021, 10, 2753 -- two-state
%       equivalent thermal network (core + surface).
%     - Surya, Samanta, Marcis & Williamson, "Hybrid ECM and DL-Based Core
%       Temperature Estimation," IEEE Trans. Transp. Electrification, 2022 --
%       core temperature exceeds surface temperature under high current.
%
%   Governing ODEs (continuous form):
%     C_core    dT_core/dt    = Q_gen - (T_core - T_surf)/R_cs
%     C_surface dT_surf/dt    = (T_core - T_surf)/R_cs
%                                     - (T_surf - T_amb)/R_sa
%   with Q_gen = I^2 * R0(SOC,T_core) generated AT THE CORE.
%
%   Discretised by forward Euler at Ts (see battery_step_fn).
%
%   PARAMETERISATION RATIONALE
%   --------------------------
%   The previous single-node model used C_th=1000 J/K and h_eff=1.5 W/K
%   (=> R_amb_equiv = 1/1.5 = 0.667 K/W). The dual-node split preserves the
%   overall cell heat capacity and the surface->ambient pathway, then adds a
%   core->surface resistance so the core can run hotter than the surface
%   under load (the physical effect both papers report).
%     - Total cell C ~ 1000 J/K is SPLIT: core holds the bulk of the active
%       mass (~70%), surface (can/casing + boundary layer) the rest.
%     - R_cs (core->surface) sets the steady-state core-surface gradient:
%       dT_ss = Q_gen * R_cs. At 2.5C/100A, Q_gen = I^2*R0 ~ 100^2*0.00216 ~ 22 W
%       at mid-SOC (R0 from the cited LFP040AHA table), rising toward the SOC
%       extremes where R0 is larger. With R_cs=0.9 K/W the resulting core-surface
%       gradient over a full 2.5C charge is a few K. Increase R_cs for a
%       thicker/poorly-conducting cell to widen the gradient.
%     - R_sa (surface->ambient) retains the previous convective pathway
%       (~0.667 K/W) so mild-scenario surface behaviour is unchanged.
% =====================================================================
P.C_core    = 700.0;    % [J/K]  core (active material) thermal capacitance
P.C_surface = 300.0;    % [J/K]  surface (casing + boundary) thermal capacitance
                        %        C_core + C_surface = 1000 J/K (prior lumped C_th)
P.R_cs      = 0.9;      % [K/W]  core<->surface conductive thermal resistance.
                        %        Sets the internal gradient; the single
                        %        binding novel thermal-safety quantity.
P.R_sa      = 0.6667;   % [K/W]  surface<->ambient convective resistance
                        %        (= 1/h_eff, h_eff=1.5 W/K from prior model;
                        %        preserves mild-scenario cooling behaviour).
                        %        Vary R_sa in [0.33 (forced air) .. 1.25
                        %        (degraded cooling)] for ablation studies.
% Backward-compatibility aliases (some legacy code reads C_th / h_eff)
P.C_th      = P.C_core + P.C_surface;   % [J/K] total (legacy alias)
P.h_eff     = 1/P.R_sa;                 % [W/K] surface convection (legacy alias)

P.T_core_init    = 298.15; % [K]  initial core temperature
P.T_surface_init = 298.15; % [K]  initial surface temperature
P.T_cell_init = 298.15; % [K]    (legacy alias = surface init)
P.T_amb_default = 298.15; % [K]  fallback ambient if no profile supplied
P.T_amb_stress_max = 313.15; % [K] (40 degC) upper end of intentional hot-
                        %        ambient stress scenarios. With h_eff=1.5 W/K,
                        %        2.5C charging at this ambient sits near the
                        %        thermal limit (verified: ~48 degC peak); this
                        %        is what makes thermal-awareness a real
                        %        constraint rather than a vacuous one. Mix
                        %        NASA-profile (mild, ~25 degC) and hot-ambient
                        %        episodes so the agent learns the dependency.

% Safety / reward-relevant thermal limits
P.T_cell_max = 273.15 + 50;   % [K]  50 degC hard thermal limit (runaway flag)
P.T_cell_warn = 273.15 + 40;  % [K]  40 degC soft warning threshold

% =====================================================================
% 5. AGING / DEGRADATION  (Arrhenius-accelerated fade proxy)
% ---------------------------------------------------------------------
%   The instantaneous fade-rate proxy Q_fade couples current magnitude
%   with an Arrhenius temperature-acceleration factor:
%
%       Q_fade_rate = k_fade * |I| * exp( -Ea_over_R * (1/T_cell - 1/T_ref) )
%
%   This is a SEMI-EMPIRICAL proxy in the spirit of SEI-growth Arrhenius
%   models (side-reaction rate ~ exp(-Ea/(R*T))). It is NOT a full
%   electrochemical SEI model; the manuscript must state this explicitly.
%   The 4800 K activation ratio matches the term already present in the
%   original Simulink Fcn block (exp(-4800*(1/T - 1/298.15))).
% =====================================================================
P.Ea_over_R = 4800;     % [K]   activation energy / gas constant ratio
P.k_fade    = 1.5e-6;   % [1/(A.s)] fade-rate scaling (tune to match cycle data)
P.Qfade_init = 0.0;     % [-]   cumulative fade state at episode start

% ---------------------------------------------------------------------
%   SOH PROXY (semi-empirical, derived from cumulative Qfade)
%   SOH = 1 - Qfade/Qfade_EOL,  clamped to [0,1].
%   Qfade_EOL is the cumulative fade-proxy value defined to correspond to
%   end-of-life (conventionally 20% capacity loss). It is a NORMALISATION
%   CONSTANT, not an electrochemical quantity. Chosen so a full episode of
%   aggressive (2.5C, hot-ambient) charging produces a small but non-trivial
%   SOH decrement, making degradation observable to the agent within an
%   episode without saturating. NOT a full electrochemical aging model.
% =====================================================================
P.Qfade_EOL = 80.0;     % [-]  cumulative-Qfade value mapped to SOH=0 (EOL).
                        %      Calibrated so ~30 aggressive (2.5C, 43C-ambient)
                        %      charge episodes produce ~15% SOH loss: one such
                        %      episode accrues Qfade ~ 0.42, a mild episode
                        %      ~0.17, giving a graded, observable per-episode
                        %      SOH decrement without saturating. Tune against
                        %      cycle-life data alongside k_fade.
P.SOH_init  = 1.0;      % [-]  fresh-cell SOH at episode start

% =====================================================================
% 6. ACTION / CHARGER LIMITS
% =====================================================================
P.I_charge_min = 0.0;   % [A]  no discharge in this charging task
P.I_charge_max = 100.0; % [A]  max charging current = 2.5C for the 40Ah cell
                        %       (Winston LFP040AHA is rated to 10C/400A, so
                        %       2.5C is comfortably within spec). This is the
                        %       fast-charge regime where the thermal-safety term
                        %       binds at elevated ambient; below ~1C it rarely does.

% CC-CV terminal-voltage ceiling (BMS limit). For the LFP cell whose OCV
% table tops out at 3.60 V, the standard charge cutoff is 3.65 V. The CC-CV
% clamp in pack_step_fn reduces charge current so V_terminal never exceeds
% this -- producing the constant-voltage current taper at high SOC. This is
% the safe per-cell charge ceiling, NOT the same as the OCV maximum.
P.V_cell_max = 3.65;    % [V]  LFP per-cell charge voltage limit (CC-CV cutoff)

% =====================================================================
% 7. PACK-LEVEL SCALING (EVCS / DC fast-charging framing)
% ---------------------------------------------------------------------
%   The physics core above models ONE REPRESENTATIVE CELL. For the EVCS
%   framing (DC fast charging, ~50 kW class), the pack is Ns cells in
%   series x Np strings in parallel. The SAC action is interpreted as
%   TOTAL PACK CURRENT; the representative cell is driven at
%       I_cell = I_pack_action / Np
%   (parallel strings assumed current-balanced -- cell-to-cell imbalance
%   is a stated simplification / future-work item, not modelled here).
%   Pack terminal voltage is Ns * V_cell (series cells sum voltage).
%
%   Configuration chosen so the pack full-current action drives each
%   cell at the 2.5C / 100A fast-charge regime:
%       Ns=106, Np=2  ->  V_pack ~ 349.8 V (typical passenger-EV pack
%       voltage), Q_pack = 80 Ah (~26 kWh), I_pack_max = 200 A,
%       P_pack_max = 70 kW (headroom above the 50 kW nominal target,
%       so the agent can choose to run below max for tariff/thermal
%       reasons -- it is not forced to always draw full power).
% =====================================================================
P.pack.Ns          = 106;     % [-]  series cells
P.pack.Np          = 2;       % [-]  parallel strings
P.pack.V_pack_nom   = P.pack.Ns * 3.30;     % [V]  nominal (mid-SOC OCV based)
P.pack.Q_pack_Ah    = P.pack.Np * P.Q_nom_Ah;   % [Ah]
P.pack.I_pack_max   = P.pack.Np * P.I_charge_max; % [A]  = 200 A
P.pack.P_pack_max_kW = P.pack.V_pack_nom * P.pack.I_pack_max / 1000; % ~70 kW
P.pack.P_target_kW  = 50.0;   % [kW] nominal EVCS charger rating (headroom above this)

% =====================================================================
% 8. STATE-VECTOR INDEX MAP  (for the 11-D RL-ready observation vector)
% ---------------------------------------------------------------------
%   Order MUST match the Python env (evcs_env.py) observation layout:
%   [SOC, T_core, T_surface, V_terminal, I_charger, R_internal, Q_gen,
%    Q_fade, SOH, T_ambient, P_tariff]
%   T_ambient and P_tariff are appended on the Python side; the Simulink
%   step exports the first 9 signals (obs bus).
% =====================================================================
P.idx.SOC        = 1;
P.idx.T_core     = 2;
P.idx.T_surface  = 3;
P.idx.V_terminal = 4;
P.idx.I_charger  = 5;
P.idx.R_internal = 6;
P.idx.Q_gen      = 7;
P.idx.Q_fade     = 8;
P.idx.SOH        = 9;
% (10 = T_ambient, 11 = P_tariff are added in Python)

end