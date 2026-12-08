"""Generate Figure 4: Branch-Conditioned Safety Violations (1D Bratu, 2D Bratu, FK Thermal)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, r"D:\\AI_WORK\\Fix_paper\\Q1_UPGRADE_202612\\_SHARED_Q1_STUDIO_V2")
import q1_figure_kit as qk

qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = HERE / "plot_data.csv"
df = pd.read_csv(DATA)

fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.95), sharey=True, constrained_layout=True)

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
    ax.set_ylim(-8, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    qk.style_axes(ax)
    qk.ortho_callout(
        ax, "60/60\n(100%)",
        xy=(2.15, 100.0), xytext=(0.95, 68.0),
        color=qk.OI["orange"], mode="hv", fontsize=9.0,
    )

axs[0].set_ylabel("Violations (%) & 95% CI")
axs[0].scatter([], [], color="white", edgecolor=qk.OI["slate"], linewidth=1.4, marker="o", s=40, label="Low ($n=60$)")
axs[0].scatter([], [], color=qk.OI["slate"], edgecolor=qk.OI["slate"], linewidth=1.4, marker="o", s=40, label="High ($n=60$)")
axs[0].legend(loc="upper left", fontsize=9.0, borderpad=0.25)

qk.export_figure(
    fig, HERE, "fig4",
    overleaf_pdf=PAPER / "overleaf_package" / "fig4.pdf",
    source_csvs=[DATA],
    preset="ieee_journal",
    dpi=600,
    notes="V2 STIX serif 3-panel violation comparison (1D Bratu, 2D Bratu, FK thermal) with ortho_callout.",
)
