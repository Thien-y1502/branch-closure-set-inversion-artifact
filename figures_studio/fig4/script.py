"""Generate Figure 4: Branch-Conditioned Safety Violations (1D Bratu, 2D Bratu, FK Thermal)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
import q1_figure_kit as qk

qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.9)
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = HERE / "plot_data.csv"
df = pd.read_csv(DATA)

fig, axs = plt.subplots(1, 3, figsize=(8.0, 3.45), sharey=True)
fig.subplots_adjust(wspace=0.14, top=0.77, bottom=0.17, left=0.08, right=0.985)

methods = ["proposed_robust", "closure_aware_low", "single_closure_point", "oracle"]
mlabs = ["Set", "Low", "Point", "Oracle"]
colors = {
    "proposed_robust": qk.OI["blue"],
    "closure_aware_low": qk.OI["purple"],
    "single_closure_point": qk.OI["orange"],
    "oracle": qk.OI["green"],
}
markers = {"proposed_robust": "o", "closure_aware_low": "s", "single_closure_point": "^", "oracle": "D"}
titles = {"1D": r"(a) 1D Bratu ($n=120$)", "2D": r"(b) 2D Bratu ($n=120$)", "FK": r"(c) FK Thermal ($n=120$)"}

for idx, (ax, dim) in enumerate(zip(axs, ["1D", "2D", "FK"])):
    sub = df[df["dimension"] == dim]
    x_base = np.arange(len(methods))
    for br, offset, ls in [("low", -0.15, "-"), ("high", 0.15, "--")]:
        part = sub[sub["branch"] == br].set_index("method").loc[methods]
        y = part["rate_pct"].to_numpy()
        yerr_lo = np.maximum(0.0, y - part["ci_low_pct"].to_numpy())
        yerr_hi = np.maximum(0.0, part["ci_high_pct"].to_numpy() - y)
        ax.errorbar(
            x_base + offset, y, yerr=[yerr_lo, yerr_hi],
            fmt="none", ecolor=qk.OI["slate"], elinewidth=1.05, capsize=3.0, zorder=2
        )
        for j, m in enumerate(methods):
            ax.scatter(
                x_base[j] + offset, y[j],
                color=colors[m] if br == "high" else "white",
                edgecolor=colors[m], linewidth=1.5,
                marker=markers[m], s=46, zorder=4,
            )
        ax.plot(x_base + offset, y, color=qk.OI["grey"], ls=ls, lw=0.85, zorder=1)
    ax.set_xticks(x_base)
    ax.set_xticklabels(mlabs)
    ax.set_title(titles[dim])
    ax.set_ylim(-8, 120)
    ax.set_yticks([0, 25, 50, 75, 100])
    qk.style_axes(ax)
    qk.add_clean_lateral_callout(
        ax,
        xy=(2.15, 100.0),
        xytext=(1.42, 68.0),
        text="60/60\n(100%)",
        color=qk.OI["orange"],
        side="left",
        shrinkB=5.5,
        fontsize=8.8,
        bold=True,
    )

axs[0].set_ylabel("Violations (%) & 95% CI")
h_low = axs[0].scatter([], [], color="white", edgecolor=qk.OI["slate"], linewidth=1.4, marker="o", s=40, label="Low ($n=60$)")
h_high = axs[0].scatter([], [], color=qk.OI["slate"], edgecolor=qk.OI["slate"], linewidth=1.4, marker="o", s=40, label="High ($n=60$)")
qk.place_top_legend(fig, handles=[h_low, h_high], labels=["Low branch ($n=60$)", "High branch ($n=60$)"], ncol=2, y=0.98, fontsize=9.0, top_margin=0.77)

qk.export_figure(
    fig, HERE, "fig4",
    overleaf_pdf=PAPER / "overleaf_package" / "fig4.pdf",
    source_csvs=[DATA],
    preset="ieee_journal",
    dpi=600,
    notes="V2 STIX serif 3-panel violation comparison (1D Bratu, 2D Bratu, FK thermal) with external top legend.",
)
