"""Generate Figure 6: Pareto Trade-off (1D, 2D, FK) & Mean Action Across Theta Levels."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import q1_figure_kit as qk

qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = HERE / "plot_data.csv"
df = pd.read_csv(DATA)

fig, axs = plt.subplots(1, 2, figsize=(8.2, 4.15))
fig.subplots_adjust(wspace=0.28, top=0.71, bottom=0.17, left=0.08, right=0.985)

pa = df[df["panel"] == "a"]
m_styles = {
    "proposed_robust": ("Set-valued design", qk.OI["blue"], "o"),
    "oracle": ("Truth-informed oracle", qk.OI["green"], "D"),
    "closure_aware_low": ("Low-branch fallback", qk.OI["purple"], "s"),
    "single_closure_point": ("Single-closure point", qk.OI["orange"], "^"),
}

for _, row in pa.iterrows():
    m = row["method"]
    dim = row["dimension"]
    lab, col, mk = m_styles[m]
    edge_col = qk.OI["black"] if dim == "FK" else col
    face_col = col if dim in ("1D", "FK") else "white"
    mk_use = "P" if (dim == "FK" and m == "proposed_robust") else mk
    axs[0].scatter(
        row["x"], row["y"],
        color=face_col, edgecolor=edge_col, linewidth=1.45,
        marker=mk_use, s=62, zorder=4 if m == "proposed_robust" else 3,
    )

for m, (lab, col, mk) in m_styles.items():
    axs[0].scatter([], [], color=col, edgecolor=col, marker=mk, s=46, label=lab)
axs[0].scatter([], [], color=qk.OI["blue"], edgecolor=qk.OI["black"], marker="P", s=50, label="FK Set (0.327, 0%)")
axs[0].scatter([], [], color="white", edgecolor=qk.OI["slate"], linewidth=1.4, marker="o", s=44, label="Hollow = 2D; Solid = 1D")

qk.add_clean_lateral_callout(
    axs[0], xy=(0.31875, 0.0), xytext=(0.24, 14.0),
    text="1D Set = Oracle\n(0.319, 0%)",
    color=qk.OI["blue"], side="left", shrinkB=5.5, fontsize=8.6, bold=True,
)
qk.add_clean_lateral_callout(
    axs[0], xy=(0.34625, 0.0), xytext=(0.35, 31.0),
    text="2D (0.346) & FK (0.327)\n0% violations",
    color=qk.OI["green"], side="right", ha="center", shrinkB=5.5, fontsize=8.6, bold=True,
)
axs[0].text(0.03, 52.0, "Point (0.0, 50%)", fontsize=9.0, fontweight="bold", color=qk.OI["orange"])
axs[0].set_xlim(-0.04, 0.56)
axs[0].set_ylim(-5, 64)
axs[0].set_xlabel(r"Mean normalized cooling action $d$")
axs[0].set_ylabel("Safety violations (%)")
axs[0].set_title("(a) Action\u2013Safety Pareto Trade-off")
qk.style_axes(axs[0])
qk.place_panel_top_legend(axs[0], ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.90)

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
        axs[1].plot(sub["x"], sub["y"], color=col, ls=ls_mod, marker=mk, ms=4.4, lw=1.65, label=lbl)

axs[1].set_xticks([0, 1, 2, 3, 4, 5])
axs[1].set_xticklabels(["L1\n1.8/3.6", "L2\n2.0/4.0", "L3\n2.2/4.4", "L4\n2.4/4.8", "L5\n2.6/5.2", "L6\n2.8/5.6"])
axs[1].set_xlabel(r"Balanced $\theta$ level (1D / 2D)")
axs[1].set_ylabel(r"Mean cooling action $d$")
axs[1].set_title(r"(b) Mean Action Across $\theta$ Levels")
axs[1].set_ylim(-0.04, 0.58)
axs[1].set_yticks([0.0, 0.2, 0.4])
qk.style_axes(axs[1])
qk.place_panel_top_legend(axs[1], ncol=2, fontsize=8.5, pad=6.0, columnspacing=0.80, handlelength=1.3)

qk.export_figure(
    fig, HERE, "fig6",
    overleaf_pdf=PAPER / "overleaf_package" / "fig6.pdf",
    source_csvs=[DATA],
    preset="ieee_journal",
    dpi=600,
    notes="V2 STIX serif Pareto trade-off (1D, 2D, FK) and theta-level actions with external top legends.",
)
