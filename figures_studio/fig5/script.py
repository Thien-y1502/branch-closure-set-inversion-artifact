"""Generate Figure 5: Noise Breakdown, Bounded Conservatism & Out-of-Catalog Closure."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
import q1_figure_kit as qk

qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = HERE / "plot_data.csv"
df = pd.read_csv(DATA)

fig, axs = plt.subplots(1, 3, figsize=(8.4, 4.10))
fig.subplots_adjust(wspace=0.33, top=0.67, bottom=0.16, left=0.07, right=0.985)

pa = df[df["panel"] == "a"]
for lbl, ser, col, ls, mk in [
    ("Theory", "theory_cov", qk.OI["black"], ":", None),
    ("1D Cov.", "1d_cov", qk.OI["blue"], "-", "o"),
    ("2D Cov.", "2d_cov", qk.OI["sky"], "--", "s"),
    ("FK Cov.", "fk_cov", qk.OI["green"], "-.", "D"),
    ("1D Empty", "1d_empty", qk.OI["orange"], "-", "^"),
    ("FK Empty", "fk_empty", qk.OI["purple"], "--", "v"),
]:
    g = pa[pa["series"] == ser]
    axs[0].plot(g["x"], 100.0 * g["y"], color=col, ls=ls, marker=mk, ms=4.2 if mk else None, lw=1.55, label=lbl)
axs[0].axvline(0.004, color=qk.OI["grey"], ls=":", lw=0.85)
axs[0].set_xscale("log")
axs[0].set_xticks([0.002, 0.004, 0.008, 0.016, 0.032])
axs[0].set_xticklabels([".002", ".004", ".008", ".016", ".032"])
axs[0].xaxis.set_minor_formatter(plt.NullFormatter())
axs[0].set_xlabel(r"Noise $\sigma_\varepsilon$ ($\eta=0.012$)")
axs[0].set_ylabel("Rate (%)")
axs[0].set_title(r"(a) Fixed-$\eta$ Noise", pad=54)
axs[0].set_yticks([0, 25, 50, 75, 100])
axs[0].set_ylim(-5, 108)
qk.style_axes(axs[0])
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.5, columnspacing=0.5, handlelength=1.2, frameon=True)

pb = df[df["panel"] == "b"]
for lbl, ser, col, ls, mk in [
    (r"Thm. 3 ($2\eta/L+h$)", "thm5_bound", qk.OI["black"], ":", None),
    ("1D Max gap", "1d_max_gap", qk.OI["blue"], "-", "o"),
    ("2D Max gap", "2d_max_gap", qk.OI["sky"], "--", "s"),
    ("1D Mean", "1d_mean_gap", qk.OI["green"], "-", "^"),
    ("FK Mean", "fk_mean_gap", qk.OI["purple"], "-.", "D"),
]:
    g = pb[pb["series"] == ser]
    axs[1].plot(g["x"], g["y"], color=col, ls=ls, marker=mk, ms=4.2 if mk else None, lw=1.55, label=lbl)
axs[1].set_xlabel(r"Tolerance $\eta_{\mathrm{obs}}=3\sigma_\varepsilon$")
axs[1].set_ylabel(r"Gap $R(\widehat{\mathcal{A}})-d_{\mathrm{oracle}}$")
axs[1].set_title(r"(b) Conservatism Bound", pad=54)
axs[1].set_ylim(-0.02, 0.38)
qk.style_axes(axs[1])
axs[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.5, columnspacing=0.45, handlelength=1.2, frameon=True)

pc = df[df["panel"] == "c"]
for lbl, ser, col, ls, mk in [
    (r"1D Emp. ($.012$)", "1d_empty_012", qk.OI["blue"], "-", "o"),
    (r"FK Emp. ($.012$)", "fk_empty_012", qk.OI["purple"], "--", "s"),
    (r"1D Emp. ($.050$)", "1d_empty_050", qk.OI["green"], "-", "^"),
    (r"1D Viol. ($.050$)", "1d_viol_050", qk.OI["orange"], "-.", "D"),
    (r"Buf. Viol. ($\delta_P$)", "1d_buf_viol_050", qk.OI["black"], ":", None),
]:
    g = pc[pc["series"] == ser]
    axs[2].plot(g["x"], 100.0 * g["y"], color=col, ls=ls, marker=mk, ms=4.2 if mk else None, lw=1.55, label=lbl)
axs[2].axvline(0.90, color=qk.OI["grey"], ls=":", lw=0.85)
axs[2].axvline(1.10, color=qk.OI["grey"], ls=":", lw=0.85)
axs[2].set_xlabel(r"True closure $\kappa_*$")
axs[2].set_ylabel("Fallback / Viol. (%)")
axs[2].set_title(r"(c) Out-of-Catalog $\kappa_*$", pad=54)
axs[2].set_yticks([0, 25, 50, 75, 100])
axs[2].set_ylim(-5, 108)
qk.style_axes(axs[2])
axs[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.5, columnspacing=0.45, handlelength=1.1, frameon=True)

qk.export_figure(
    fig, HERE, "fig5",
    overleaf_pdf=PAPER / "overleaf_package" / "fig5.pdf",
    source_csvs=[DATA],
    preset="ieee_journal",
    dpi=600,
    notes="V2 STIX serif stress tests across 1D Bratu, 2D Bratu, and FK thermal with external top legends.",
)
