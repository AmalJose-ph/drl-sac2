# plot_sweep.py
import pandas as pd
import matplotlib.pyplot as plt

TIERS = {4: "results/sweep_4.csv", 24: "results/sweep_24.csv", 43: "results/sweep_43.csv"}
POLICIES = ["learned", "hybrid", "const_100A"]
STYLES = {
    "learned":    dict(ls="--", lw=2.5, alpha=1.0, zorder=3, color="C0"),
    "hybrid":     dict(ls="-",  lw=1.5, alpha=0.9, zorder=2, color="C1"),
    "const_100A": dict(ls="-",  lw=1.5, alpha=0.9, zorder=1, color="C2"),
}

fig, ax = plt.subplots(1, 2, figsize=(10, 4))

# --- Left: cost vs start-hour (43C) ---
df = pd.read_csv(TIERS[43])
g = df.groupby(["start_hour", "policy"])["cost"].mean().unstack()  # seeds identical -> mean == point value
for pol in POLICIES:
    if pol in g:
        ax[0].plot(g.index, g[pol], marker="o", ms=3, label=pol, **STYLES[pol])
ax[0].set(xlabel="start hour", ylabel="cost (Rs)", title="Cost vs start hour (43degC)")
ax[0].legend(fontsize=7)
ax[0].grid(alpha=.3)

# --- Right: cost-thermal Pareto ---
for pol in POLICIES:
    s = df[df.policy == pol]
    ax[1].scatter(s.peakT, s.cost, s=14, label=pol, color=STYLES[pol]["color"])
# annotate the two dominating points at a solar-reachable hour
for pol in ["hybrid", "const_100A"]:
    s = df[(df.policy == pol) & (df.start_hour == 4)]
    if not s.empty:
        ax[1].annotate(
            f"{pol}\nRs{s.cost.iloc[0]:.1f} @ {s.peakT.iloc[0]:.1f}degC",
            (s.peakT.iloc[0], s.cost.iloc[0]),
            fontsize=6, xytext=(6, 4), textcoords="offset points",
        )
ax[1].set(xlabel="peak T (degC)", ylabel="cost (Rs)", title="Cost-thermal Pareto")
ax[1].legend(fontsize=7)
ax[1].grid(alpha=.3)

plt.tight_layout()
plt.savefig("results/figures/fig_sweep_pareto.pdf")
plt.savefig("results/figures/fig_sweep_pareto.png", dpi=200)
print("saved -> results/figures/fig_sweep_pareto.{pdf,png}")