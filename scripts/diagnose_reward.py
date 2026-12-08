# diagnose_reward.py -- run ONE const_200A episode through YOUR real env
# and print the per-term reward breakdown, to find why charging scores low.
# Run from project root: python scripts/diagnose_reward.py
import os, sys, yaml, numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for s in ("env","utils"):
    p=os.path.join(ROOT,s)
    if p not in sys.path: sys.path.insert(0,p)
if ROOT not in sys.path: sys.path.insert(0,ROOT)
from evcs_env import EVChargingEnv
import copy
cfg=yaml.safe_load(open(os.path.join(ROOT,"config","env_config.yaml")))
cfg=copy.deepcopy(cfg)
cfg["simulation"]["episode_steps"]=900
cfg["battery"]["soc_init"]=0.50
cfg["simulation"]["ambient_tier"]=24
env=EVChargingEnv(config=cfg)
obs,info=env.reset()
print("reset SOC:",info.get("soc"))
sums={"r_speed":0,"r_thermal":0,"r_tariff":0,"r_degradation":0,"r_terminal":0,"cost_rs":0}
total=0; k=0
while True:
    obs,r,term,trunc,info=env.step(np.array([200.0],dtype=np.float32))
    total+=r; k+=1
    for key in sums:
        if key in info: sums[key]+=info[key]
    if term or trunc: break
print(f"\nconst_200A episode: {k} steps, final SOC={info.get('soc'):.3f}, "
      f"terminated={term}, truncated={trunc}")
print(f"TOTAL reward (summed per-step) = {total:.2f}")
print("Per-term sums (from info dict):")
for key,v in sums.items():
    print(f"  {key:15s} = {v:+.2f}")
print(f"\nSanity: do per-term sums add up to total?")
recon=sums['r_speed']+sums['r_thermal']+sums['r_tariff']+sums['r_degradation']+sums['r_terminal']
print(f"  reconstructed = {recon:.2f} vs total = {total:.2f}  diff={total-recon:.2f}")
# also print last-step info reward terms
print(f"\nLast step info r_terminal = {info.get('r_terminal')}, success check: SOC>=target?")
env.close()