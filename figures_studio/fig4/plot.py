"""Generate Figure 4: Conditional Safety Violation Rates (1D & 2D Bratu)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "plot_data.csv")

fig, axs = plt.subplots(1, 2, figsize=(7.15, 2.75), sharey=True)

methods = ["proposed_robust", "closure_aware_low", "single_closure_point", "oracle"]
mlabs = ["Set-valued", "Low-only", "Point", "Oracle"]
colors = {"proposed_robust": "#0072B2", "closure_aware_low": "#CC79A7", "single_closure_point": "#D55E00", "oracle": "#009E73"}
markers = {"proposed_robust": "o", "closure_aware_low": "s", "single_closure_point": "^", "oracle": "D"}

for ax, dim in zip(axs, ["1D", "2D"]):
    sub = df[df["dimension"] == dim]
    x_base = np.arange(len(methods))
    for br, offset, ls, lbl in [("low", -0.14, "-", "Low truth ($n=60$)"), ("high", 0.14, "--", "High truth ($n=60$)")]:
        part = sub[sub["branch"] == br].set_index("method").loc[methods]
        y = part["rate_pct"].to_numpy()
        yerr_lo = np.maximum(0.0, y - part["ci_low_pct"].to_numpy())
        yerr_hi = np.maximum(0.0, part["ci_high_pct"].to_numpy() - y)
        ax.errorbar(
            x_base + offset, y, yerr=[yerr_lo, yerr_hi],
            fmt="none", ecolor="#333333", elinewidth=1.0, capsize=3.0, zorder=2
        )
        for j, m in enumerate(methods):
            ax.scatter(
                x_base[j] + offset, y[j],
                color=colors[m] if br == "high" else "white",
                edgecolor=colors[m], linewidth=1.4,
                marker=markers[m], s=44, zorder=4,
                label=lbl if j == 0 else None,
            )
        ax.plot(x_base + offset, y, color="#666666", ls=ls, lw=0.8, zorder=1)
    ax.set_xticks(x_base, mlabs)
    ax.set_title(f"({ 'a' if dim=='1D' else 'b' }) {dim} Bratu Benchmark ($n=120$)", loc="left", fontweight="normal")
    ax.set_ylim(-8, 125)
    ax.grid(axis="y", alpha=0.18)
    ax.annotate("60/60 (100%)\nupper-branch failure", xy=(2.14, 100.0), xytext=(1.32, 72.0),
                ha="center", fontsize=6.6, color="#D55E00",
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.9))

axs[0].set_ylabel("Safety violations (%) with Wilson 95% CI")
# Custom legend on panel (a)
axs[0].scatter([], [], color="white", edgecolor="#333333", marker="o", s=36, label="Low truth ($n=60$)")
axs[0].scatter([], [], color="#333333", edgecolor="#333333", marker="o", s=36, label="High truth ($n=60$)")
handles, labs = axs[0].get_legend_handles_labels()
axs[0].legend(handles[-2:], labs[-2:], loc="upper left", fontsize=6.7, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

fig.tight_layout(pad=0.95)
for ext in ("pdf", "svg", "png"):
    kw = {"dpi": 600} if ext == "png" else {}
    fig.savefig(HERE / f"fig4.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
plt.close(fig)
