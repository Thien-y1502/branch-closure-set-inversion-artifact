"""Generate Figure 6: Conservatism-Safety Pareto Trade-off across 1D and 2D."""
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

fig, axs = plt.subplots(1, 2, figsize=(7.15, 2.7))

# Panel (a): Mean action vs Violation Rate (1D & 2D)
pa = df[df["panel"] == "a"]
m_styles = {
    "proposed_robust": ("Set-valued design", "#0072B2", "o"),
    "oracle": ("Truth-informed oracle", "#009E73", "D"),
    "closure_aware_low": ("Low-branch fallback", "#CC79A7", "s"),
    "single_closure_point": ("Single-closure point", "#D55E00", "^"),
}
for _, row in pa.iterrows():
    m = row["method"]
    dim = row["dimension"]
    lab, col, mk = m_styles[m]
    filled = (dim == "1D")
    axs[0].scatter(
        row["x"], row["y"],
        color=col if filled else "white",
        edgecolor=col, linewidth=1.4,
        marker=mk, s=55 if filled else 62,
        zorder=4 if m == "proposed_robust" else 3,
    )
# Legend entries
for m, (lab, col, mk) in m_styles.items():
    axs[0].scatter([], [], color=col, edgecolor=col, marker=mk, s=44, label=lab)
axs[0].scatter([], [], color="#333333", marker="o", s=40, label="Filled: 1D  |  Open: 2D")
axs[0].annotate("1D Set = Oracle\n(0.319, 0%)", xy=(0.31875, 0.0), xytext=(0.14, 13.0),
                fontsize=6.5, color="#0072B2", arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.8))
axs[0].annotate("2D Set (0.346, 0%)\nvs Oracle (0.344, 0%)", xy=(0.34625, 0.0), xytext=(0.15, 29.0),
                fontsize=6.5, color="#009E73", arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.8))
axs[0].annotate("Point inverse\n(0.0, 50% viol.)", xy=(0.0, 50.0), xytext=(0.06, 46.0),
                fontsize=6.5, color="#D55E00")
axs[0].set_xlabel(r"Mean normalized cooling action $d$")
axs[0].set_ylabel("Safety violations (%)")
axs[0].set_title("(a) Action-Safety Pareto Trade-off", loc="left", fontweight="normal")
axs[0].set_xlim(-0.04, 0.57)
axs[0].set_ylim(-5, 62)
axs[0].grid(alpha=0.18)
axs[0].legend(loc="upper right", fontsize=6.1, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

# Panel (b): Mean action by generating theta (normalized to [0, 1] index across 6 levels)
pb = df[df["panel"] == "b"]
for dim, ls_mod in [("1D", "-"), ("2D", "--")]:
    for m, (lab, col, mk) in m_styles.items():
        if m == "oracle" and dim == "1D":
            continue
        if m in ("closure_aware_low", "single_closure_point") and dim == "2D":
            continue
        sub = pb[(pb["dimension"] == dim) & (pb["method"] == m)].sort_values("x")
        if m in ("closure_aware_low", "single_closure_point"):
            lbl = f"1D/2D {lab}"
        else:
            lbl = f"{dim} {lab}"
        axs[1].plot(sub["x"], sub["y"], color=col, ls=ls_mod, marker=mk, ms=3.8, lw=1.35, label=lbl)

axs[1].set_xticks([0, 1, 2, 3, 4, 5], ["Level 1\n(1.8/3.6)", "Level 2\n(2.0/4.0)", "Level 3\n(2.2/4.4)",
                                        "Level 4\n(2.4/4.8)", "Level 5\n(2.6/5.2)", "Level 6\n(2.8/5.6)"], fontsize=6.4)
axs[1].set_xlabel(r"Balanced $\theta$ level (1D / 2D)")
axs[1].set_ylabel(r"Mean cooling action $d$")
axs[1].set_title(r"(b) Mean Action Across $\theta$ Levels", loc="left", fontweight="normal")
axs[1].set_ylim(-0.05, 0.65)
axs[1].grid(alpha=0.18)
axs[1].legend(loc="lower right", bbox_to_anchor=(0.99, 0.08), fontsize=5.5, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

fig.tight_layout(pad=0.95)
for ext in ("pdf", "svg", "png"):
    kw = {"dpi": 600} if ext == "png" else {}
    fig.savefig(HERE / f"fig6.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
plt.close(fig)
