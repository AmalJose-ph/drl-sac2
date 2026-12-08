# =============================================================
# train.py -- SAC training entry point for the EVCS-DRL pack-level
# environment (env/evcs_env.py).
#
# One MATLAB engine, one env, one SAC agent. The physics call
# (pack_step_fn) is O(1)/step, so a single-process SAC run is correct --
# vectorised envs would each spawn a MATLAB engine (expensive, pointless).
#
# This version adds:
#   - EpisodeDiagnostics callback (per-term reward + success/runaway/SOC
#     logged to TensorBoard, so a run is actually diagnosable).
#   - CLI overrides for the DEV HARNESS (short episodes, higher soc_init).
#   - --resume: CONTINUE training from a saved model (curriculum / transfer
#     learning), instead of starting fresh. Used to carry "finishing pays"
#     knowledge from an easy task (high soc_init) down to the hard task.
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import argparse
import copy
import os
import sys
import yaml
from datetime import datetime

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

ROOT_DIR    = os.path.dirname(os.path.abspath(__file__))
# make env/ and utils/ importable regardless of cwd
for _sub in ("env", "utils"):
    _p = os.path.join(ROOT_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evcs_env import EVChargingEnv          # noqa: E402
from callbacks import EpisodeDiagnostics    # noqa: E402

CONFIG_PATH = os.path.join(ROOT_DIR, "config", "env_config.yaml")
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
LOGS_DIR    = os.path.join(ROOT_DIR, "logs")


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_overrides(cfg, args):
    """Apply CLI overrides onto a copy of the config (dev-harness knobs)."""
    cfg = copy.deepcopy(cfg)
    if args.episode_steps is not None:
        cfg["simulation"]["episode_steps"] = args.episode_steps
    if args.soc_init is not None:
        cfg["battery"]["soc_init"] = args.soc_init
    # reward-weight overrides (handy for tuning without editing yaml)
    w = cfg.setdefault("reward", {}).setdefault("weights", {})
    for name in ("speed", "thermal", "tariff", "degradation"):
        val = getattr(args, f"w_{name}")
        if val is not None:
            w[name] = val
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Train SAC on EVChargingEnv.")
    parser.add_argument("--timesteps", type=int, default=30_000,
                        help="Total environment steps (default 30k for a dev curve).")
    parser.add_argument("--seed", type=int, default=0)
    # --- dev-harness overrides (do NOT edit config; pass these instead) ---
    parser.add_argument("--episode-steps", type=int, default=None,
                        help="Override episode length (e.g. 900 for fast iteration).")
    parser.add_argument("--soc-init", type=float, default=None,
                        help="Override initial SOC (e.g. 0.50 so a charge fits a short episode).")
    parser.add_argument("--w-speed",       type=float, default=None)
    parser.add_argument("--w-thermal",     type=float, default=None)
    parser.add_argument("--w-tariff",      type=float, default=None)
    parser.add_argument("--w-degradation", type=float, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tag", type=str, default="",
                        help="Optional suffix to label the run (e.g. 'dev900').")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a saved model (no .zip) to CONTINUE training from "
                             "(curriculum / transfer learning). If set, loads that model "
                             "and keeps training instead of starting fresh.")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    base_cfg = load_config(CONFIG_PATH)
    cfg = apply_overrides(base_cfg, args)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"sac_evcs_{run_id}" + (f"_{args.tag}" if args.tag else "")
    checkpoint_freq = max(2_000, args.timesteps // 5)

    ep_steps = cfg["simulation"]["episode_steps"]
    soc_init = cfg["battery"]["soc_init"]
    soc_target = cfg["battery"]["soc_target"]

    print(f"Run: {run_name}")
    print(f"Timesteps: {args.timesteps} | checkpoint every {checkpoint_freq}")
    print(f"Episode: {ep_steps} steps | soc_init={soc_init} -> target={soc_target}")
    print(f"Reward weights: {cfg['reward']['weights']}")
    if args.resume:
        print(f"RESUME: continuing from {args.resume}")
    print(f"Config: {CONFIG_PATH}")
    if args.timesteps < 5 * ep_steps:
        print(f"  [warn] timesteps < 5 episodes ({5*ep_steps}); the learning "
              f"curve will be too short to read. Increase --timesteps or "
              f"lower --episode-steps.")

    run_dir = os.path.join(MODELS_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # pass the OVERRIDDEN config dict to the env (not the file path), so the
    # dev-harness knobs actually take effect.
    env = EVChargingEnv(config=cfg)
    env = Monitor(env, filename=os.path.join(run_dir, "monitor.csv"),
                  info_keywords=("soc", "thermal_runaway"))

    try:
        if args.resume:
            # --- CURRICULUM / TRANSFER: load the prior-stage model and keep
            # training on THIS stage's env (new soc_init). The policy +
            # replay buffer knowledge ("finishing pays") transfers across
            # stages; we just re-point it at a harder starting SOC.
            print(f"Loading model to resume: {args.resume}")
            model = SAC.load(args.resume, env=env, tensorboard_log=LOGS_DIR)
            model.learning_rate = args.lr   # keep LR consistent across stages
        else:
            model = SAC(
                "MlpPolicy",
                env,
                verbose=1,
                seed=args.seed,
                learning_rate=args.lr,
                tensorboard_log=LOGS_DIR,
            )

        callbacks = CallbackList([
            CheckpointCallback(save_freq=checkpoint_freq,
                               save_path=run_dir, name_prefix=run_name),
            EpisodeDiagnostics(soc_target=soc_target),
        ])

        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            tb_log_name=run_name,
            log_interval=1,
            progress_bar=True,
            # When resuming, DON'T reset the internal step counter so the
            # TensorBoard curve continues from where the prior stage left off.
            reset_num_timesteps=(args.resume is None),
        )

        final_path = os.path.join(MODELS_DIR, f"{run_name}_final")
        model.save(final_path)
        print(f"\nSaved final model to {final_path}.zip")
        print(f"TensorBoard: tensorboard --logdir {LOGS_DIR}")
    finally:
        env.close()


if __name__ == "__main__":
    main()