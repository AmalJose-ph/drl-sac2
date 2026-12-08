function [x_next, obs] = drive_step(model_name, x_prev, I_charger, T_ambient)
%DRIVE_STEP  Advance the stateless EVCS model by exactly one Ts.
%
%   [x_next, obs] = drive_step(model_name, x_prev, I_charger, T_ambient)
%
%   Called once per RL step from Python (MATLAB Engine API). The model is a
%   pure function, so this is a single-evaluation sim with the previous state
%   fed in through the root inport. FastRestart should be enabled ONCE by the
%   caller (sim_interface_v2.reset/__init__) so the model stays compiled.
%
%   x_prev     : 5x1  [SOC; V1; V2; T_cell; Q_fade]
%   I_charger  : scalar [A]
%   T_ambient  : scalar [K]
%
%   Returns x_next (5x1) and obs (7x1).
%
%   Amal Joseph & Benat Shaji | CUSAT 2026

    % Push inputs into the model's root inports via base workspace constants.
    % The inports read these through their 'Constant value' isn't applicable;
    % instead we use SimulationInput external inputs for a single sample.
    in = Simulink.SimulationInput(model_name);
    in = in.setVariable('x_prev_val',   x_prev(:),  'Workspace', model_name);
    in = in.setVariable('I_val',        I_charger,  'Workspace', model_name);
    in = in.setVariable('Ta_val',       T_ambient,  'Workspace', model_name);

    % External input: one row = [time, x_prev(1..5), I, T_amb]
    u = [0, x_prev(:).', I_charger, T_ambient];
    in = in.setExternalInput(u);
    in = in.setModelParameter('StopTime', '0', ...
                              'LoadExternalInput', 'on', ...
                              'FastRestart', 'on');

    simOut = sim(in);

    xn = simOut.get('x_next_log');
    ob = simOut.get('obs_log');
    if isempty(xn), error('drive_step: x_next_log empty'); end
    if size(xn,1) > 1, x_next = xn(end,:).'; else, x_next = xn(:); end
    if size(ob,1) > 1, obs    = ob(end,:).'; else, obs    = ob(:); end
end