"""Generate Figure 2: 1D Bratu, 2D Bratu, and Frank-Kamenetskii Fold Geometry."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import q1_figure_kit as qk

qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.8)
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = HERE / "plot_data.csv"
df = pd.read_csv(DATA)

fig, axs = plt.subplots(1, 3, figsize=(8.2, 3.80))
fig.subplots_adjust(wspace=0.33, top=0.72, bottom=0.17, left=0.075, right=0.985)

specs = [
    ("1D Low", "1d_low", qk.OI["blue"], "-"),
    ("1D High", "1d_high", qk.OI["blue"], "--"),
    ("2D Low", "2d_low", qk.OI["orange"], "-"),
    ("2D High", "2d_high", qk.OI["orange"], "--"),
    ("FK Low", "fk_low", qk.OI["green"], "-"),
    ("FK High", "fk_high", qk.OI["green"], "--"),
]

pa = df[df["panel"] == "a"]
for lbl, ser, col, ls in specs:
    g = pa[pa["series"] == ser]
    axs[0].plot(g["x"], g["y"], color=col, ls=ls, lw=1.75, label=lbl)
axs[0].axhline(1.0, color=qk.OI["slate"], ls=":", lw=1.1)
axs[0].axvline(1.0, color=qk.OI["grey"], ls=":", lw=0.9)
axs[0].text(0.14, 1.12, r"$L=1.0$", fontsize=9.0, color=qk.OI["slate"])
axs[0].set_xlim(0.10, 1.04)
axs[0].set_ylim(0.0, 5.10)
axs[0].set_xlabel(r"Normalized loading $\lambda/\lambda_{\ast}$")
axs[0].set_ylabel(r"Uncontrolled peak $P$")
axs[0].set_title("(a) 1D, 2D & FK Fold Curves")
qk.style_axes(axs[0])

pb = df[df["panel"] == "b"]
for lbl, ser, col, ls in specs:
    g = pb[pb["series"] == ser]
    axs[1].plot(g["x"], g["y"], color=col, ls=ls, lw=1.70, label=lbl)
axs[1].set_yscale("log")
axs[1].set_xlim(0.45, 1.02)
axs[1].set_ylim(0.08, 95.0)
axs[1].set_xlabel(r"Normalized loading $\lambda/\lambda_{\ast}$")
axs[1].set_ylabel(r"Sensitivity $|dP / d\lambda|$")
axs[1].set_title("(b) Fold Sensitivity Blowup")
qk.style_axes(axs[1])

pc = df[df["panel"] == "c"]
low_p = pc[pc["series"] == "2d_prof_low"].sort_values("x")
high_p = pc[pc["series"] == "2d_prof_high"].sort_values("x")
sens = pc[pc["series"] == "2d_sensors"]
axs[2].plot(low_p["x"], low_p["y"], color=qk.OI["green"], ls="-", lw=1.9, label=r"2D Low ($u_{\mathrm{2D}}^-$)")
axs[2].plot(high_p["x"], high_p["y"], color=qk.OI["purple"], ls="--", lw=1.9, label=r"2D High ($u_{\mathrm{2D}}^+$)")
axs[2].scatter(sens["x"], sens["y"], color=qk.OI["black"], s=28, zorder=5, label=r"Sensors ($x=y$)")
axs[2].axhline(1.0, color=qk.OI["slate"], ls=":", lw=1.1)
axs[2].set_xlim(0.0, 1.0)
axs[2].set_ylim(0.0, 4.15)
axs[2].set_xlabel(r"Diagonal $x=y$")
axs[2].set_ylabel(r"2D field $u(x,x)$ ($\lambda=5.2$)")
axs[2].set_title("(c) 2D Branch Profiles")
qk.style_axes(axs[2])
# Shared aligned top legends: one compact 2-row shared legend centered above (a)-(b) and aligned 2-row legend above (c)
h0, l0 = axs[0].get_legend_handles_labels()
fig.canvas.draw()
b0 = axs[0].get_position()
b1 = axs[1].get_position()
mid_ab = 0.5 * (b0.x0 + b1.x1)
fig.legend(
    h0, l0,
    loc="lower center",
    bbox_to_anchor=(mid_ab, 0.79),
    ncol=3, fontsize=8.6, columnspacing=0.80, handlelength=1.45, frameon=True,
)
qk.place_panel_top_legend(axs[2], ncol=2, fontsize=8.6, pad=6.0, columnspacing=0.60, handlelength=1.4)

qk.export_figure(
    fig, HERE, "fig2",
    overleaf_pdf=PAPER / "overleaf_package" / "fig2.pdf",
    source_csvs=[DATA],
    preset="ieee_journal",
    dpi=600,
    notes="V2 STIX serif 3-panel fold curves (1D Bratu, 2D Bratu, FK thermal), sensitivity blowup, and 2D spatial profiles with external top legends.",
)
