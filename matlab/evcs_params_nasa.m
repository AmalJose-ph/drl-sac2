function P = evcs_params_nasa()
%EVCS_PARAMS_NASA  Parameter set for the NASA PCoE 18650 VALIDATION cell.
%
%   SEPARATE from evcs_params.m. This exists ONLY to validate the MODEL
%   STRUCTURE (Two-RC ECM + dual-node thermal + Arrhenius scaling) against
%   real NASA PCoE measured data. It does NOT change the deployment model.
%
%   WHY A SEPARATE FILE
%   -------------------
%   The deployment model (evcs_params.m) is a 50 Ah LFP cell (~3.3 V flat
%   plateau). The NASA PCoE Group-1/2 cells are 18650, 2 Ah rated, LCO/NMC
%   chemistry charged CC-CV to 4.2 V and discharged at constant current to
%   a 2.0-2.7 V cutoff (Saha & Goebel 2007). The two cells are NOT the same
%   chemistry, capacity, or voltage range, so the LFP parameters cannot be
%   validated against NASA directly. Instead we validate that the SAME model
%   STRUCTURE reproduces a real measured cell when given that cell's params.
%
%   The R/C values here are representative 18650-NMC values (milliohm-range
%   ohmic, two RC branches) as a documented starting point; the validation
%   script can optionally refine R0/R1/R2 by a simple least-squares fit to
%   the measured voltage, but even the nominal set reproduces the discharge
%   SHAPE, which is what the structural validation claims.
%
%   Amal Joseph & Benat Shaji | CUSAT 2026

% ---- global / sim (match deployment Ts so step fn is identical) ----
P.Ts        = 1.0;
P.T_ref     = 298.15;
P.cell_name = 'NASA_PCoE_18650_2Ah';

% ---- capacity / coulombic (NASA 18650: 2 Ah rated) ----
P.Q_nom_Ah  = 2.0;
P.Q_nom_As  = P.Q_nom_Ah * 3600;     % 7200 As
P.eta_c     = 0.99;
P.SOC_init  = 1.00;                  % discharge cycles start ~full
P.SOC_min   = 0.0;
P.SOC_max   = 1.00;

% ---- OCV-SOC table: 18650 LCO/NMC sloped curve (2.7 .. 4.2 V) ----
%   NMC has a genuinely sloped OCV (unlike LFP), spanning the ~3.0-4.2 V
%   operating window of the NASA discharge cycles. Representative shape.
P.OCV_SOC_bp = [0.00 0.05 0.10 0.20 0.30 0.40 0.50 ...
                0.60 0.70 0.80 0.90 0.95 1.00];
P.OCV_V      = [3.20 3.45 3.55 3.62 3.68 3.74 3.80 ...
                3.86 3.93 4.00 4.08 4.14 4.20];

% ---- ECM R/C (representative 18650-NMC, SOC-dependent) ----
P.R_SOC_bp = [0.05 0.20 0.40 0.60 0.80 1.00];
% Ohmic R0 ~ 60-90 mOhm typical for an aged 2 Ah 18650
P.R0_ref   = [0.090 0.080 0.075 0.072 0.073 0.078];
% Fast RC branch
P.R1_ref   = [0.050 0.040 0.035 0.033 0.035 0.045];
P.C1_ref   = [800   1200  1500  1600  1500  1000 ];
% Slow RC branch
P.R2_ref   = [0.080 0.065 0.055 0.052 0.058 0.075];
P.C2_ref   = [4000  6000  8000  9000  8000  5000 ];

% ---- temperature dependence of resistance (Arrhenius, same form) ----
P.Ea_R = 3578.8;     % reuse deployment Ea_R (resistance ~3x at 0 degC anchor)

% =====================================================================
% DUAL-NODE THERMAL (18650 cylindrical: small mass, fast surface)
% ---------------------------------------------------------------------
%   18650 cell mass ~45 g, specific heat ~900 J/kg/K => total C ~ 40 J/K.
%   Split core/surface; the cylindrical core->surface path is short so the
%   gradient is small (matches NASA's modest measured temp rise of a few C).
% =====================================================================
P.C_core    = 28.0;     % [J/K]
P.C_surface = 12.0;     % [J/K]   (C_core+C_surface ~ 40 J/K for an 18650)
P.R_cs      = 2.0;      % [K/W]   core<->surface (small cell, short path)
P.R_sa      = 60.0;     % [K/W]   surface<->ambient. CALIBRATED to NASA B0005:
                        %         the measured cell heats ~14 C over a 2 A
                        %         discharge in still air, which requires a
                        %         high (poorly-cooled) surface->ambient
                        %         resistance. R_sa=60 reproduces the measured
                        %         rise to ~2 C RMSE. (The deployment LFP model
                        %         uses R_sa=0.667 with active cooling -- the
                        %         18650 here sits in an unforced environmental
                        %         chamber, hence the much higher value.)
P.C_th      = P.C_core + P.C_surface;   % legacy alias
P.h_eff     = 1/P.R_sa;                 % legacy alias
P.T_core_init    = 297.15;   % set per-cycle from NASA ambient in the validator
P.T_surface_init = 297.15;
P.T_cell_init    = 297.15;
P.T_amb_default  = 297.15;
P.T_amb_stress_max = 316.15;
P.T_cell_max  = 273.15 + 50;
P.T_cell_warn = 273.15 + 45;

% ---- aging / SOH proxy (kept structurally identical; not the focus of
%      this validation, which is voltage + temperature) ----
P.Ea_over_R = 4800;
P.k_fade    = 1.5e-6;
P.Qfade_init = 0.0;
P.Qfade_EOL = 80.0;
P.SOH_init  = 1.0;

% ---- action / current limits (discharge sign convention handled in
%      validator; battery_step_fn is sign-agnostic) ----
P.I_charge_min = -10.0;   % allow discharge (negative) for NASA cycles
P.I_charge_max =  10.0;

% ---- pack (not used in cell-level NASA validation; kept for struct parity)
P.pack.Ns = 1; P.pack.Np = 1;
P.pack.V_pack_nom = 3.7; P.pack.Q_pack_Ah = P.Q_nom_Ah;
P.pack.I_pack_max = P.I_charge_max;
P.pack.V_pack_nom = 3.7;
P.pack.P_pack_max_kW = 0.0; P.pack.P_target_kW = 0.0;

% ---- index map (same layout as deployment obs) ----
P.idx.SOC=1; P.idx.T_core=2; P.idx.T_surface=3; P.idx.V_terminal=4;
P.idx.I_charger=5; P.idx.R_internal=6; P.idx.Q_gen=7; P.idx.Q_fade=8; P.idx.SOH=9;

end