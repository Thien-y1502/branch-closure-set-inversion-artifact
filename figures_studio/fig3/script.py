"""Generate Figure 3: 1D Action ECDF & Candidate-Set Cardinality Breakdown."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
import q1_figure_kit as qk

qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.8)
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = HERE / "plot_data.csv"
df = pd.read_csv(DATA)

fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.85))
fig.subplots_adjust(wspace=0.40, top=0.71, bottom=0.17, left=0.08, right=0.985)

pa = df[df["panel"] == "a"]
styles = {
    "proposed_robust": ("Set-valued design", qk.OI["blue"], "-", "o"),
    "oracle": ("Truth-informed oracle", qk.OI["green"], "--", "D"),
    "closure_aware_low": ("Low-branch fallback", qk.OI["purple"], "-.", "s"),
    "single_closure_point": ("Single-closure point", qk.OI["orange"], ":", "^"),
}
for m, (lab, col, ls, mk) in styles.items():
    sub = pa[pa["series"] == m].sort_values("x")
    axs[0].step(sub["x"], sub["y"], where="post", color=col, ls=ls, lw=1.85, label=lab)
    idx = np.linspace(0, len(sub) - 1, 7, dtype=int)
    axs[0].plot(sub["x"].iloc[idx], sub["y"].iloc[idx], ls="none", marker=mk, ms=4.8, color=col)

axs[0].set_xlim(-0.04, 1.05)
axs[0].set_ylim(0.0, 1.06)
axs[0].set_xlabel(r"Normalized cooling action $d$")
axs[0].set_ylabel("Empirical cumulative fraction")
axs[0].set_title(r"(a) 1D Action ECDF ($n=120$)", pad=42)
qk.style_axes(axs[0])
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.6, columnspacing=0.65, frameon=True)

pb = df[df["panel"] == "b"]
groups = ["maxwell_low", "maxwell_high", "bruggeman_low", "bruggeman_high"]
labels = ["Maxwell / Low", "Maxwell / High", "Bruggeman / Low", "Bruggeman / High"]
y_pos = np.arange(len(groups))
single_counts = [float(pb[(pb["series"] == g) & (pb["x"] == 1)]["y"].iloc[0]) for g in groups]
double_counts = [float(pb[(pb["series"] == g) & (pb["x"] == 2)]["y"].iloc[0]) for g in groups]

axs[1].barh(y_pos, single_counts, height=0.56, color=qk.OI["blue"], alpha=0.92,
            label=r"$|\widehat{\mathcal{A}}|=1$ (Unique)")
axs[1].barh(y_pos, double_counts, left=single_counts, height=0.56, color=qk.OI["gold"], alpha=0.88,
            hatch="///", edgecolor=qk.OI["slate"], lw=0.7,
            label=r"$|\widehat{\mathcal{A}}|=2$ (Same-branch)")

for i, (s_val, d_val) in enumerate(zip(single_counts, double_counts)):
    axs[1].text(s_val / 2, i, f"{int(s_val)}", ha="center", va="center", fontsize=9.2, fontweight="bold",
                color="white")
    axs[1].text(s_val + d_val / 2, i, f"{int(d_val)}", ha="center", va="center", fontsize=9.2, fontweight="bold",
                color=qk.OI["black"],
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.92))

axs[1].set_yticks(y_pos)
axs[1].set_yticklabels(labels)
axs[1].set_xlim(0, 32.5)
axs[1].set_ylim(-0.55, 3.65)
axs[1].set_xlabel(r"Cases ($n=30$/group; $0$ cross-branch)")
axs[1].set_title("(b) Candidate-Set Cardinality", pad=42)
qk.style_axes(axs[1], grid="major")
axs[1].grid(axis="y", visible=False)
axs[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.6, columnspacing=0.6, frameon=True)

qk.export_figure(
    fig, HERE, "fig3",
    overleaf_pdf=PAPER / "overleaf_package" / "fig3.pdf",
    source_csvs=[DATA],
    preset="ieee_journal",
    dpi=600,
    notes="V2 STIX serif 1D ECDF and candidate-set cardinality with external top legends.",
)
