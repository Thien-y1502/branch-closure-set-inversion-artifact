"""Generate Figure 3: 120-Case 1D Design Action ECDF & Candidate-Set Cardinality."""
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
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "plot_data.csv")

fig, axs = plt.subplots(1, 2, figsize=(7.15, 2.65))

# Panel (a): 1D Design Action ECDF
ecdf_df = df[df["panel"] == "a"]
styles = {
    "proposed_robust": ("Set-valued design", "#0072B2", "-", "o"),
    "oracle": ("Truth-informed oracle", "#009E73", "--", "D"),
    "closure_aware_low": ("Low-branch fallback", "#CC79A7", "-.", "s"),
    "single_closure_point": ("Single-closure point", "#D55E00", ":", "^"),
}
for m, (lab, col, ls, mk) in styles.items():
    sub = ecdf_df[ecdf_df["series"] == m].sort_values("x")
    axs[0].step(sub["x"], sub["y"], where="post", color=col, ls=ls, lw=1.7, label=lab)
    idx = np.linspace(0, len(sub) - 1, 7, dtype=int)
    axs[0].plot(sub["x"].iloc[idx], sub["y"].iloc[idx], ls="none", marker=mk, ms=4.2, color=col)

axs[0].set_xlabel(r"Normalized cooling action $d$")
axs[0].set_ylabel("Empirical cumulative fraction")
axs[0].set_title("(a) 1D Action ECDF ($n=120$ cases)", loc="left", fontweight="normal")
axs[0].set_xlim(-0.03, 1.04)
axs[0].set_ylim(0.0, 1.05)
axs[0].grid(alpha=0.18)
axs[0].legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

# Panel (b): Candidate-set cardinality by closure & branch (stacked horizontal counts)
card_df = df[df["panel"] == "b"]
groups = ["maxwell_low", "maxwell_high", "bruggeman_low", "bruggeman_high"]
labels = ["Maxwell / Low", "Maxwell / High", "Bruggeman / Low", "Bruggeman / High"]
y_pos = np.arange(len(groups))

single_counts = [float(card_df[(card_df["series"] == g) & (card_df["x"] == 1)]["y"].iloc[0]) for g in groups]
double_counts = [float(card_df[(card_df["series"] == g) & (card_df["x"] == 2)]["y"].iloc[0]) for g in groups]

axs[1].barh(y_pos, single_counts, height=0.55, color="#0072B2", alpha=0.88, label=r"$|\widehat{\mathcal{A}}|=1$ (Unique)")
axs[1].barh(y_pos, double_counts, left=single_counts, height=0.55, color="#E69F00", alpha=0.90,
            hatch="///", edgecolor="#333333", lw=0.6, label=r"$|\widehat{\mathcal{A}}|=2$ (Same-branch closures)")

for i, (s_val, d_val) in enumerate(zip(single_counts, double_counts)):
    axs[1].text(s_val / 2, i, f"{int(s_val)}", ha="center", va="center", fontsize=7.2, color="white")
    axs[1].text(s_val + d_val / 2, i, f"{int(d_val)}", ha="center", va="center", fontsize=7.2, color="#111111")

axs[1].set_yticks(y_pos, labels)
axs[1].set_xlabel("Number of 1D cases ($n=30$ per group; 0 cross-branch)")
axs[1].set_title("(b) Candidate-Set Cardinality Breakdown", loc="left", fontweight="normal")
axs[1].set_xlim(0, 33)
axs[1].set_ylim(-0.55, 4.45)
axs[1].grid(axis="x", alpha=0.18)
axs[1].legend(loc="upper center", ncol=2, fontsize=6.1, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

fig.tight_layout(pad=0.95)
for ext in ("pdf", "svg", "png"):
    kw = {"dpi": 600} if ext == "png" else {}
    fig.savefig(HERE / f"fig3.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
plt.close(fig)
