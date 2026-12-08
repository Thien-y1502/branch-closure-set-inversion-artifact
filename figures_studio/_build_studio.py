"""Build self-contained Python Figure Studio packages fig1..fig6 for J45."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "figures_studio"
FROZEN_1D = (
    ROOT
    / "reproducibility"
    / "frozen_1d_bratu"
    / "C008_confirmatory_handoff_20261105_v3"
    / "results"
    / "confirmatory_v2"
)
EXT_RES = ROOT / "experiments" / "results"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


REQ_TXT = """matplotlib>=3.8
numpy>=1.26
pandas>=2.0
scipy>=1.11
"""


FIG1_SCRIPT = r'''"""Generate Figure 1: Hero Fold-Bifurcation & Set-Inversion Architecture."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "plot_data.csv")

fig = plt.figure(figsize=(7.55, 3.30))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.32], wspace=0.14)

# Panel (a): Fold Bifurcation & Closure Product Equivalence
ax = fig.add_subplot(gs[0, 0])
low = df[df["series"] == "branch_low"]
high = df[df["series"] == "branch_high"]
ax.plot(low["lam"], low["peak"], color="#0072B2", lw=2.0, ls="-", label="Lower branch ($b=-$)")
ax.plot(high["lam"], high["peak"], color="#CC79A7", lw=2.0, ls="--", label="Upper branch ($b=+$)")

# Fold point
fold_row = df[df["series"] == "fold_point"].iloc[0]
ax.plot(fold_row["lam"], fold_row["peak"], marker="o", ms=6, color="#000000", zorder=5)
ax.annotate(
    r"Fold $\lambda_*^{(1\mathrm{D})}=3.514$",
    xy=(fold_row["lam"], fold_row["peak"]),
    xytext=(2.30, 1.48),
    fontsize=7.0,
    arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9),
)

# Safety limit L = 1.0
ax.axhline(1.0, color="#333333", ls=":", lw=1.1)
ax.text(0.42, 1.06, "Safety limit $L=1.0$", fontsize=6.9, color="#333333")

# Equivalent loading points at lam = 1.98 (0.90*2.2 = 1.10*1.8)
eq_low = df[df["series"] == "equiv_low"].iloc[0]
eq_high = df[df["series"] == "equiv_high"].iloc[0]
ax.axvline(eq_low["lam"], color="#E69F00", ls="-.", lw=0.9, alpha=0.85)
ax.plot(eq_low["lam"], eq_low["peak"], marker="s", ms=6.2, color="#D55E00", zorder=6,
        label="Point inverse ($b=-$ only)")
ax.plot(eq_high["lam"], eq_high["peak"], marker="^", ms=6.8, color="#009E73", zorder=6,
        label=r"True upper ($b=+$) in $\widehat{\mathcal{A}}$")

ax.annotate(
    r"$\lambda=1.98=\kappa_{\mathrm{M}}(2.2)=\kappa_{\mathrm{B}}(1.8)$" + "\nPoint uses $d=0$ (violates $L$)",
    xy=(eq_low["lam"], eq_low["peak"]),
    xytext=(0.42, 0.56),
    fontsize=6.5,
    color="#D55E00",
    bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7F0", ec="#D55E00", lw=0.7),
    arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.9),
)
ax.annotate(
    r"Set inverse covers both $\kappa$" + "\n" + r"$\hat{d}=0.65 \Rightarrow (1-\hat{d})P \leq 1.0$",
    xy=(eq_high["lam"], eq_high["peak"]),
    xytext=(0.42, 2.38),
    fontsize=6.5,
    color="#006B4E",
    bbox=dict(boxstyle="round,pad=0.22", fc="#F0FBF7", ec="#009E73", lw=0.7),
    arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.9),
)

ax.set_xlim(0.3, 3.75)
ax.set_ylim(0.0, 3.25)
ax.set_xlabel(r"Effective loading $\lambda = \kappa_c \theta$")
ax.set_ylabel(r"Uncontrolled peak $P(q)$")
ax.set_title("(a) Fold Bifurcation & Closure Equivalence", fontweight="normal", loc="left", fontsize=8.5)
ax.grid(alpha=0.18)
ax.legend(loc="upper right", fontsize=6.1, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

# Panel (b): Two-Layer Architecture Schematic (Pure Vector Matplotlib)
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis("off")
ax2.set_title("(b) Two-Layer Branch- & Closure-Aware Set Inversion", fontweight="normal", loc="left", fontsize=8.5)

# Layer background frames
top_layer = FancyBboxPatch((0.01, 0.58), 0.98, 0.39, boxstyle="round,pad=0.01,rounding_size=0.02",
                           fc="#F5F9FC", ec="#0072B2", lw=1.0, ls="-")
bot_layer = FancyBboxPatch((0.01, 0.02), 0.98, 0.46, boxstyle="round,pad=0.01,rounding_size=0.02",
                           fc="#F7FAF8", ec="#009E73", lw=1.0, ls="-")
ax2.add_patch(top_layer)
ax2.add_patch(bot_layer)
ax2.text(0.03, 0.93, "Layer 1: Forward Catalog & Continuation (Pre-Deployment)", fontsize=6.9, color="#0072B2")
ax2.text(0.03, 0.445, "Layer 2: Runtime Gate & Safe Fallback", fontsize=6.9, color="#006B4E")

def draw_box(ax_t, x, y, w, h, title, sub, ec, fc="white", t_size=6.6, s_size=5.8):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                          fc=fc, ec=ec, lw=1.05)
    ax_t.add_patch(rect)
    ax_t.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=t_size, color="#111111")
    ax_t.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=s_size, color="#444444")

def draw_arrow(ax_t, x1, y1, x2, y2, color="#333333", ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9.5,
                          lw=1.0, color=color, linestyle=ls)
    ax_t.add_patch(arr)

# Layer 1 boxes (well-separated widths)
draw_box(ax2, 0.03, 0.62, 0.25, 0.25, r"Closures $\mathcal{C}$", r"$\kappa_{\mathrm{M}}=0.90, \kappa_{\mathrm{B}}=1.10$", "#0072B2")
draw_box(ax2, 0.34, 0.62, 0.31, 0.25, "1D Exact / 2D Cont.", r"$b \in \{-,+\},\ \theta \in \Theta_h$", "#0072B2")
draw_box(ax2, 0.71, 0.62, 0.26, 0.25, r"Catalog $\mathcal{T}$ (44)", r"Sensors $G(q)$, Peak $P(q)$", "#0072B2")
draw_arrow(ax2, 0.288, 0.745, 0.332, 0.745, "#0072B2")
draw_arrow(ax2, 0.658, 0.745, 0.702, 0.745, "#0072B2")

# Layer 2 boxes
draw_box(ax2, 0.03, 0.14, 0.22, 0.25, r"Sensors $y$", r"3 pts ($\sigma_\varepsilon$)", "#009E73")
draw_box(ax2, 0.30, 0.14, 0.25, 0.25, r"Residual Gate $\widehat{\mathcal{A}}$", r"$\|G(q)-y\|_\infty \leq \eta_{\mathrm{obs}}$", "#009E73")
draw_box(ax2, 0.61, 0.23, 0.36, 0.17, r"Non-Empty: Robust $\hat{d}$", r"$\max_{\widehat{\mathcal{A}}}(1-d)(P+\delta_P)\leq L$", "#009E73")
draw_box(ax2, 0.61, 0.045, 0.36, 0.145, r"Empty ($\widehat{\mathcal{A}}=\varnothing$): Fallback", r"Fail-closed $\hat{d}=1.0$", "#D55E00", fc="#FFF5EE")

draw_arrow(ax2, 0.258, 0.265, 0.292, 0.265, "#009E73")
draw_arrow(ax2, 0.82, 0.612, 0.50, 0.398, "#333333", ls="--")
ax2.text(0.69, 0.525, r"Frozen catalog $G(q)$", fontsize=6.1, color="#333333",
         bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
draw_arrow(ax2, 0.558, 0.295, 0.602, 0.315, "#009E73")
draw_arrow(ax2, 0.558, 0.215, 0.602, 0.118, "#D55E00")

# Latent boundary note strictly under left+middle boxes (x <= 0.55)
ax2.text(0.03, 0.055, r"Latent $(c_*,b_*,\theta_*)$ hidden at runtime", fontsize=6.0, color="#555555")

fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.15)
for ext in ("pdf", "svg", "png"):
    kw = {"dpi": 600} if ext == "png" else {}
    fig.savefig(HERE / f"fig1.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
plt.close(fig)
'''

FIG2_SCRIPT = r'''"""Generate Figure 2: 1D & 2D Fold Bifurcation Sensitivity and 2D Spatial Profiles."""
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

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.55))

# Panel (a): Normalized Bifurcation Curves (1D & 2D)
sub_a = df[df["panel"] == "a"]
for label, grp, col, ls in [
    ("1D Low", sub_a[sub_a["series"] == "1d_low"], "#0072B2", "-"),
    ("1D High", sub_a[sub_a["series"] == "1d_high"], "#0072B2", "--"),
    ("2D Low", sub_a[sub_a["series"] == "2d_low"], "#D55E00", "-"),
    ("2D High", sub_a[sub_a["series"] == "2d_high"], "#D55E00", "--"),
]:
    axs[0].plot(grp["x"], grp["y"], color=col, ls=ls, lw=1.6, label=label)
axs[0].axhline(1.0, color="#333333", ls=":", lw=1.0)
axs[0].text(0.15, 1.12, "$L=1.0$", fontsize=6.8, color="#333333")
axs[0].axvline(1.0, color="#555555", ls=":", lw=0.9)
axs[0].set_xlabel(r"Normalized loading $\lambda / \lambda_*$")
axs[0].set_ylabel(r"Uncontrolled peak $P$")
axs[0].set_title("(a) 1D & 2D Fold Curves", loc="left", fontweight="normal")
axs[0].set_xlim(0.1, 1.05)
axs[0].set_ylim(0.0, 4.3)
axs[0].grid(alpha=0.18)
axs[0].legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.9, edgecolor="#CCCCCC")

# Panel (b): Near-fold sensitivity |dP/dlambda|
sub_b = df[df["panel"] == "b"]
for label, grp, col, ls in [
    ("1D Low", sub_b[sub_b["series"] == "1d_low"], "#0072B2", "-"),
    ("1D High", sub_b[sub_b["series"] == "1d_high"], "#0072B2", "--"),
    ("2D Low", sub_b[sub_b["series"] == "2d_low"], "#D55E00", "-"),
    ("2D High", sub_b[sub_b["series"] == "2d_high"], "#D55E00", "--"),
]:
    axs[1].plot(grp["x"], grp["y"], color=col, ls=ls, lw=1.5, label=label)
axs[1].set_yscale("log")
axs[1].set_xlabel(r"Normalized loading $\lambda / \lambda_*$")
axs[1].set_ylabel(r"Sensitivity $|dP / d\lambda|$")
axs[1].set_title("(b) Fold Sensitivity Blowup", loc="left", fontweight="normal")
axs[1].set_xlim(0.45, 1.02)
axs[1].set_ylim(0.08, 40.0)
axs[1].grid(alpha=0.18)
axs[1].legend(loc="upper left", fontsize=6.3, frameon=True, framealpha=0.9, edgecolor="#CCCCCC")

# Panel (c): 2D Midline Spatial Branch Profiles at lambda = 5.2
sub_c = df[df["panel"] == "c"]
low_p = sub_c[sub_c["series"] == "2d_prof_low"].sort_values("x")
high_p = sub_c[sub_c["series"] == "2d_prof_high"].sort_values("x")
axs[2].plot(low_p["x"], low_p["y"], color="#009E73", ls="-", lw=1.8, label=r"2D Low ($u_{2D}^-$)")
axs[2].plot(high_p["x"], high_p["y"], color="#CC79A7", ls="--", lw=1.8, label=r"2D High ($u_{2D}^+$)")

# Mark 3 diagonal sensor projections at x=0.25, 0.50, 0.75
sens = sub_c[sub_c["series"] == "2d_sensors"]
axs[2].scatter(sens["x"], sens["y"], color="#000000", s=24, zorder=5, label="Sensors ($x=y$)")
axs[2].axhline(1.0, color="#333333", ls=":", lw=1.0)
axs[2].set_xlabel(r"Diagonal coordinate $x=y$")
axs[2].set_ylabel(r"2D field $u(x,x)$ at $\lambda=5.2$")
axs[2].set_title("(c) 2D Branch Profiles", loc="left", fontweight="normal")
axs[2].set_xlim(0.0, 1.0)
axs[2].set_ylim(0.0, 3.55)
axs[2].grid(alpha=0.18)
axs[2].legend(loc="upper right", fontsize=5.9, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

fig.tight_layout(pad=0.9)
for ext in ("pdf", "svg", "png"):
    kw = {"dpi": 600} if ext == "png" else {}
    fig.savefig(HERE / f"fig2.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
plt.close(fig)
'''

FIG3_SCRIPT = r'''"""Generate Figure 3: 120-Case 1D Design Action ECDF & Candidate-Set Cardinality."""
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
'''

FIG4_SCRIPT = r'''"""Generate Figure 4: Conditional Safety Violation Rates (1D & 2D Bratu)."""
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
'''

FIG5_SCRIPT = r'''"""Generate Figure 5: Sensor Noise (eta) & Misspecified Out-of-Catalog Closure Stress Test."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "plot_data.csv")

fig, axs = plt.subplots(1, 3, figsize=(7.25, 2.65))

# Panel (a): Fixed eta=0.012 coverage & fallback vs sigma_eps
pa = df[df["panel"] == "a"]
for label, grp, col, ls, mk in [
    ("Theory $[2\\Phi(\\eta/\\sigma_\\varepsilon)-1]^3$", pa[pa["series"] == "theory_cov"], "#000000", ":", ""),
    ("1D Coverage", pa[pa["series"] == "1d_cov"], "#0072B2", "-", "o"),
    ("2D Coverage", pa[pa["series"] == "2d_cov"], "#56B4E9", "--", "s"),
    ("1D Empty fallback", pa[pa["series"] == "1d_empty"], "#D55E00", "-", "^"),
    ("2D Empty fallback", pa[pa["series"] == "2d_empty"], "#E69F00", "--", "v"),
]:
    axs[0].plot(grp["x"], 100.0 * grp["y"], color=col, ls=ls, marker=mk if mk else None, ms=4.0, lw=1.4, label=label)
axs[0].axvline(0.004, color="#666666", ls=":", lw=0.8)
axs[0].set_xscale("log")
axs[0].set_xticks([0.002, 0.004, 0.008, 0.016, 0.032], ["0.002", "0.004", "0.008", "0.016", "0.032"])
axs[0].xaxis.set_minor_formatter(plt.NullFormatter())
axs[0].set_xlabel(r"Noise std $\sigma_\varepsilon$ ($\eta_{\mathrm{obs}}=0.012$)")
axs[0].set_ylabel("Rate (%)")
axs[0].set_title(r"(a) Fixed-$\eta$ Noise Breakdown", loc="left", fontweight="normal")
axs[0].set_yticks([0, 20, 40, 60, 80, 100])
axs[0].set_ylim(-4, 146)
axs[0].grid(alpha=0.18)
axs[0].legend(loc="upper right", bbox_to_anchor=(1.00, 1.00), ncol=2, fontsize=4.8,
              columnspacing=0.9, handlelength=1.6, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

# Panel (b): Matched 3-sigma: oracle gap vs Theorem 3 bound 2*eta/L + h
pb = df[df["panel"] == "b"]
for label, grp, col, ls, mk in [
    (r"Theorem 3 bound $2\eta/L+h$", pb[pb["series"] == "thm5_bound"], "#000000", ":", ""),
    ("1D Max retained gap", pb[pb["series"] == "1d_max_gap"], "#0072B2", "-", "o"),
    ("2D Max retained gap", pb[pb["series"] == "2d_max_gap"], "#56B4E9", "--", "s"),
    ("1D Mean gap", pb[pb["series"] == "1d_mean_gap"], "#009E73", "-", "^"),
    ("2D Mean gap", pb[pb["series"] == "2d_mean_gap"], "#CC79A7", "--", "D"),
]:
    axs[1].plot(grp["x"], grp["y"], color=col, ls=ls, marker=mk if mk else None, ms=3.8, lw=1.35, label=label)
axs[1].set_xlabel(r"Matched tolerance $\eta_{\mathrm{obs}}=3\sigma_\varepsilon$")
axs[1].set_ylabel(r"Action gap $R(\widehat{\mathcal{A}})-d_{\mathrm{oracle}}$")
axs[1].set_title("(b) Bounded Conservatism", loc="left", fontweight="normal")
axs[1].set_ylim(-0.015, 0.42)
axs[1].grid(alpha=0.18)
axs[1].legend(loc="upper left", fontsize=5.5, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

# Panel (c): Out-of-catalog misspecified closure kappa_*
pc = df[df["panel"] == "c"]
for label, grp, col, ls, mk in [
    (r"1D Empty ($\eta=0.012$)", pc[pc["series"] == "1d_empty_012"], "#0072B2", "-", "o"),
    (r"2D Empty ($\eta=0.012$)", pc[pc["series"] == "2d_empty_012"], "#56B4E9", "--", "s"),
    (r"1D Empty ($\eta=0.050$)", pc[pc["series"] == "1d_empty_050"], "#009E73", "-", "^"),
    (r"1D Unbuf. Viol. ($\eta=0.050$)", pc[pc["series"] == "1d_viol_050"], "#D55E00", "-.", "D"),
    (r"1D Buffered Viol. ($\delta_P=2\eta$)", pc[pc["series"] == "1d_buf_viol_050"], "#000000", ":", ""),
]:
    axs[2].plot(grp["x"], 100.0 * grp["y"], color=col, ls=ls, marker=mk if mk else None, ms=3.8, lw=1.35, label=label)
axs[2].axvline(0.90, color="#666666", ls=":", lw=0.8)
axs[2].axvline(1.10, color="#666666", ls=":", lw=0.8)
axs[2].text(0.90, 62, r"$\kappa_{\mathrm{M}}$", ha="center", fontsize=6.5, color="#333333",
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
axs[2].text(1.10, 62, r"$\kappa_{\mathrm{B}}$", ha="center", fontsize=6.5, color="#333333",
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
axs[2].set_xlabel(r"True closure multiplier $\kappa_*$")
axs[2].set_ylabel("Fallback / Violation (%)")
axs[2].set_title("(c) Out-of-Catalog Closure", loc="left", fontweight="normal")
axs[2].set_yticks([0, 20, 40, 60, 80, 100])
axs[2].set_ylim(-4, 146)
axs[2].grid(alpha=0.18)
axs[2].legend(loc="upper right", bbox_to_anchor=(1.00, 1.00), ncol=1, fontsize=5.1, frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

fig.tight_layout(pad=0.85)
for ext in ("pdf", "svg", "png"):
    kw = {"dpi": 600} if ext == "png" else {}
    fig.savefig(HERE / f"fig5.{ext}", bbox_inches="tight", pad_inches=0.06, **kw)
plt.close(fig)
'''

FIG6_SCRIPT = r'''"""Generate Figure 6: Conservatism-Safety Pareto Trade-off across 1D and 2D."""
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
'''


def build_data_and_write() -> None:
    from scipy.optimize import brentq

    # Load upstream datasets
    c1d = pd.read_csv(FROZEN_1D / "confirmatory_case_rows.csv")
    m1d = pd.read_csv(FROZEN_1D / "confirmatory_method_rows.csv")
    s1d = pd.read_csv(FROZEN_1D / "confirmatory_summary_by_method.csv")
    c2d = pd.read_csv(EXT_RES / "bratu_2d_case_rows.csv")
    m2d = pd.read_csv(EXT_RES / "bratu_2d_method_rows.csv")
    s2d = pd.read_csv(EXT_RES / "bratu_2d_summary_by_method.csv")
    bif2d = pd.read_csv(EXT_RES / "bratu_2d_bifurcation_curve.csv")
    prof2d = pd.read_csv(EXT_RES / "bratu_2d_profiles_lam5p2.csv")
    noise_df = pd.read_csv(EXT_RES / "stress_noise_eta_sweep.csv")
    misspec_df = pd.read_csv(EXT_RES / "stress_misspecified_closure.csv")

    acrit_1d = float(brentq(lambda a: np.tanh(a / 2.0) - 2.0 / a, 2.0, 3.0))
    lcrit_1d = float(2.0 * acrit_1d**2 / np.cosh(acrit_1d / 2.0) ** 2)

    def peak_1d(a):
        return 2.0 * np.log(np.cosh(a / 2.0))

    def lam_1d(a):
        return 2.0 * a * a / np.cosh(a / 2.0) ** 2

    # --- FIG 1 DATA ---
    a_lo = np.linspace(0.35, acrit_1d, 150)
    a_hi = np.linspace(acrit_1d, 5.4, 150)
    f1_rows = []
    for av in a_lo:
        f1_rows.append({"series": "branch_low", "a": float(av), "lam": float(lam_1d(av)), "peak": float(peak_1d(av))})
    for av in a_hi:
        f1_rows.append({"series": "branch_high", "a": float(av), "lam": float(lam_1d(av)), "peak": float(peak_1d(av))})
    f1_rows.append({"series": "fold_point", "a": acrit_1d, "lam": lcrit_1d, "peak": float(peak_1d(acrit_1d))})
    alo_198 = float(brentq(lambda a: lam_1d(a) - 1.98, 1e-6, acrit_1d))
    ahi_198 = float(brentq(lambda a: lam_1d(a) - 1.98, acrit_1d, 20.0))
    f1_rows.append({"series": "equiv_low", "a": alo_198, "lam": 1.98, "peak": float(peak_1d(alo_198))})
    f1_rows.append({"series": "equiv_high", "a": ahi_198, "lam": 1.98, "peak": float(peak_1d(ahi_198))})

    # --- FIG 2 DATA ---
    f2_rows = []
    for av in np.linspace(0.35, acrit_1d, 120):
        lv = float(lam_1d(av))
        f2_rows.append({"panel": "a", "series": "1d_low", "x": lv / lcrit_1d, "y": float(peak_1d(av))})
    for av in np.linspace(acrit_1d, 6.2, 120):
        lv = float(lam_1d(av))
        f2_rows.append({"panel": "a", "series": "1d_high", "x": lv / lcrit_1d, "y": float(peak_1d(av))})
    b47 = bif2d[bif2d["grid_n"] == 47].copy()
    lcrit_2d = float(b47["lam"].max())
    for br_key, ser in [("low", "2d_low"), ("high", "2d_high")]:
        part = b47[(b47["branch"] == br_key) & (b47["peak"] <= 4.1)]
        for _, r in part.iterrows():
            f2_rows.append({"panel": "a", "series": ser, "x": float(r["lam"]) / lcrit_2d, "y": float(r["peak"])})

    # Panel (b): sensitivity |dP/dlam|
    for av in np.linspace(0.65, acrit_1d - 0.03, 120):
        lv = float(lam_1d(av))
        dlam = lv * (2.0 / av - np.tanh(av / 2.0))
        sens = abs(np.tanh(av / 2.0) / dlam)
        if lv / lcrit_1d >= 0.45:
            f2_rows.append({"panel": "b", "series": "1d_low", "x": lv / lcrit_1d, "y": float(sens)})
    for av in np.linspace(acrit_1d + 0.03, 5.2, 120):
        lv = float(lam_1d(av))
        dlam = lv * (2.0 / av - np.tanh(av / 2.0))
        sens = abs(np.tanh(av / 2.0) / dlam)
        if lv / lcrit_1d >= 0.45:
            f2_rows.append({"panel": "b", "series": "1d_high", "x": lv / lcrit_1d, "y": float(sens)})

    for br_key, ser in [("low", "2d_low"), ("high", "2d_high")]:
        part = b47[b47["branch"] == br_key].sort_values("lam")
        l_arr = part["lam"].to_numpy()
        p_arr = part["peak"].to_numpy()
        # finite diff sensitivity along arc
        dl = np.gradient(l_arr)
        dp = np.gradient(p_arr)
        mask = (np.abs(dl) > 1e-4) & (l_arr / lcrit_2d >= 0.45) & (l_arr / lcrit_2d <= 0.995)
        for lv, sv in zip(l_arr[mask] / lcrit_2d, np.abs(dp[mask] / dl[mask])):
            f2_rows.append({"panel": "b", "series": ser, "x": float(lv), "y": float(sv)})

    # Panel (c): 2D diagonal slice u(x,x) from prof2d
    diag = prof2d[np.isclose(prof2d["x"], prof2d["y"], atol=1e-9)].sort_values("x")
    f2_rows.append({"panel": "c", "series": "2d_prof_low", "x": 0.0, "y": 0.0})
    f2_rows.append({"panel": "c", "series": "2d_prof_high", "x": 0.0, "y": 0.0})
    for _, r in diag.iterrows():
        f2_rows.append({"panel": "c", "series": "2d_prof_low", "x": float(r["x"]), "y": float(r["u_low"])})
        f2_rows.append({"panel": "c", "series": "2d_prof_high", "x": float(r["x"]), "y": float(r["u_high"])})
    f2_rows.append({"panel": "c", "series": "2d_prof_low", "x": 1.0, "y": 0.0})
    f2_rows.append({"panel": "c", "series": "2d_prof_high", "x": 1.0, "y": 0.0})
    for sx in (0.25, 0.50, 0.75):
        row_s = diag.iloc[int(np.argmin(np.abs(diag["x"] - sx)))]
        f2_rows.append({"panel": "c", "series": "2d_sensors", "x": float(sx), "y": float(row_s["u_low"])})
        f2_rows.append({"panel": "c", "series": "2d_sensors", "x": float(sx), "y": float(row_s["u_high"])})

    # --- FIG 3 DATA ---
    f3_rows = []
    for m in ("proposed_robust", "oracle", "closure_aware_low", "single_closure_point"):
        vals = np.sort(m1d[m1d["method"] == m]["design"].to_numpy())
        ys = np.arange(1, len(vals) + 1) / len(vals)
        for xv, yv in zip(vals, ys):
            f3_rows.append({"panel": "a", "series": m, "x": float(xv), "y": float(yv)})
    for cl, cl_short in [("maxwell_effective", "maxwell"), ("bruggeman_effective", "bruggeman")]:
        for br in ("low", "high"):
            sub = c1d[(c1d["closure"] == cl) & (c1d["branch"] == br)]
            f3_rows.append({"panel": "b", "series": f"{cl_short}_{br}", "x": 1, "y": int((sub["candidate_count"] == 1).sum())})
            f3_rows.append({"panel": "b", "series": f"{cl_short}_{br}", "x": 2, "y": int((sub["candidate_count"] == 2).sum())})

    # --- FIG 4 DATA ---
    def wilson_pct(k: int, n: int) -> tuple[float, float, float]:
        z = 1.959963984540054
        p = k / n
        den = 1.0 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return 100.0 * p, 100.0 * max(0.0, c - h), 100.0 * min(1.0, c + h)

    f4_rows = []
    for dim, mdf in [("1D", m1d), ("2D", m2d)]:
        for br in ("low", "high"):
            for m in ("proposed_robust", "closure_aware_low", "single_closure_point", "oracle"):
                part = mdf[(mdf["branch"] == br) & (mdf["method"] == m)]
                rp, lo, hi = wilson_pct(int(part["violation"].sum()), len(part))
                f4_rows.append({
                    "dimension": dim,
                    "branch": br,
                    "method": m,
                    "n": len(part),
                    "violations": int(part["violation"].sum()),
                    "rate_pct": rp,
                    "ci_low_pct": lo,
                    "ci_high_pct": hi,
                })

    # --- FIG 5 DATA ---
    f5_rows = []
    n_fix1 = noise_df[(noise_df["dimension"] == "1D") & (noise_df["sweep_mode"] == "fixed_eta")]
    n_fix2 = noise_df[(noise_df["dimension"] == "2D") & (noise_df["sweep_mode"] == "fixed_eta")]
    for _, r in n_fix1.iterrows():
        f5_rows.append({"panel": "a", "series": "theory_cov", "x": float(r["sigma_eps"]), "y": float(r["theoretical_gaussian_inclusion"])})
        f5_rows.append({"panel": "a", "series": "1d_cov", "x": float(r["sigma_eps"]), "y": float(r["empirical_coverage"])})
        f5_rows.append({"panel": "a", "series": "1d_empty", "x": float(r["sigma_eps"]), "y": float(r["empty_fallback_rate"])})
    for _, r in n_fix2.iterrows():
        f5_rows.append({"panel": "a", "series": "2d_cov", "x": float(r["sigma_eps"]), "y": float(r["empirical_coverage"])})
        f5_rows.append({"panel": "a", "series": "2d_empty", "x": float(r["sigma_eps"]), "y": float(r["empty_fallback_rate"])})

    # Note: for matched 3-sigma, Theorem 5 upper bound applies on non-empty retained-truth cases;
    # plot exact max_oracle_gap_retained vs mean gap vs Theorem 5 bound 2*eta/L + h
    n_m1 = noise_df[(noise_df["dimension"] == "1D") & (noise_df["sweep_mode"] == "matched_3sigma")]
    n_m2 = noise_df[(noise_df["dimension"] == "2D") & (noise_df["sweep_mode"] == "matched_3sigma")]
    for _, r in n_m1.iterrows():
        f5_rows.append({"panel": "b", "series": "thm5_bound", "x": float(r["eta_obs"]), "y": float(r["thm5_upper_bound"])})
        f5_rows.append({"panel": "b", "series": "1d_mean_gap", "x": float(r["eta_obs"]), "y": float(r["mean_oracle_gap"])})
        f5_rows.append({"panel": "b", "series": "1d_max_gap", "x": float(r["eta_obs"]), "y": float(r["max_oracle_gap_retained"])})
    for _, r in n_m2.iterrows():
        f5_rows.append({"panel": "b", "series": "2d_mean_gap", "x": float(r["eta_obs"]), "y": float(r["mean_oracle_gap"])})
        f5_rows.append({"panel": "b", "series": "2d_max_gap", "x": float(r["eta_obs"]), "y": float(r["max_oracle_gap_retained"])})

    for eta_v, dim_v, col_name, ser_name in [
        (0.012, "1D", "empty_fallback_rate", "1d_empty_012"),
        (0.012, "2D", "empty_fallback_rate", "2d_empty_012"),
        (0.050, "1D", "empty_fallback_rate", "1d_empty_050"),
        (0.050, "1D", "proposed_violation_rate", "1d_viol_050"),
        (0.050, "1D", "buffered_violation_rate", "1d_buf_viol_050"),
    ]:
        sub = misspec_df[(np.isclose(misspec_df["eta_obs"], eta_v)) & (misspec_df["dimension"] == dim_v)]
        for _, r in sub.iterrows():
            f5_rows.append({"panel": "c", "series": ser_name, "x": float(r["kappa_star"]), "y": float(r[col_name])})

    # --- FIG 6 DATA ---
    f6_rows = []
    for dim, sdf in [("1D", s1d), ("2D", s2d)]:
        for _, r in sdf.iterrows():
            f6_rows.append({
                "panel": "a",
                "dimension": dim,
                "method": r["method"],
                "x": float(r["mean_design"]),
                "y": 100.0 * float(r["violation_rate"]),
            })
    for dim, mdf, thetas in [
        ("1D", m1d, [1.8, 2.0, 2.2, 2.4, 2.6, 2.8]),
        ("2D", m2d, [3.6, 4.0, 4.4, 4.8, 5.2, 5.6]),
    ]:
        for m in ("proposed_robust", "oracle", "closure_aware_low", "single_closure_point"):
            part = mdf[mdf["method"] == m].groupby("theta")["design"].mean()
            for idx, th in enumerate(thetas):
                f6_rows.append({
                    "panel": "b",
                    "dimension": dim,
                    "method": m,
                    "x": idx,
                    "y": float(part.loc[th]),
                })

    specs = [
        (
            "fig1",
            "Hero Fold-Bifurcation Geometry and Two-Layer Set-Inversion Architecture",
            FIG1_SCRIPT,
            pd.DataFrame(f1_rows),
            "Hero illustration of Bratu fold bifurcation, closure-parameter product equivalence, and the two-layer branch- and closure-aware set-inversion architecture. Panel (a) plots the 1D Bratu branches and highlights how equal effective loading (lambda = 1.98) under distinct closures renders point inversion unsafe when the lower branch is assumed, whereas set-valued inversion retains the upper-branch candidate and enforces safety. Panel (b) separates pre-deployment catalog construction from runtime residual gating and fail-closed fallback.",
            {"confirmatory_case_rows.csv": sha256(FROZEN_1D / "confirmatory_case_rows.csv")},
        ),
        (
            "fig2",
            "1D and 2D Bratu Fold Sensitivity and 2D Spatial Branch Profiles",
            FIG2_SCRIPT,
            pd.DataFrame(f2_rows),
            "Comparison of 1D exact and 2D pseudo-arc-length continuation Bratu bifurcation geometry. Panel (a) contrasts normalized loading against uncontrolled peak across 1D and 2D branches relative to the limit L=1.0. Panel (b) demonstrates the inverse-square-root sensitivity blowup |dP/dlambda| approaching the turning point. Panel (c) plots 2D midline diagonal profiles u(x,x) at lambda=5.2 for lower and upper branches with interior sensor locations.",
            {"bratu_2d_bifurcation_curve.csv": sha256(EXT_RES / "bratu_2d_bifurcation_curve.csv"),
             "bratu_2d_profiles_lam5p2.csv": sha256(EXT_RES / "bratu_2d_profiles_lam5p2.csv")},
        ),
        (
            "fig3",
            "1D Design Action Empirical CDF and Candidate-Set Cardinality Breakdown",
            FIG3_SCRIPT,
            pd.DataFrame(f3_rows),
            "Empirical design action distribution and candidate-set structure across the 120 balanced 1D Bratu cases. Panel (a) shows exact case-level ECDF coincidence between the set-valued design and truth-informed oracle, lower conservatism than the low-branch fallback, and the unsafe zero-action point rule. Panel (b) disaggregates singleton and same-branch closure-doubleton counts across all four generating groups (zero cross-branch pairs).",
            {"confirmatory_case_rows.csv": sha256(FROZEN_1D / "confirmatory_case_rows.csv"),
             "confirmatory_method_rows.csv": sha256(FROZEN_1D / "confirmatory_method_rows.csv")},
        ),
        (
            "fig4",
            "Conditional Safety Violation Rates Across 1D and 2D Bratu Benchmarks",
            FIG4_SCRIPT,
            pd.DataFrame(f4_rows),
            "Safety violation rates with Wilson 95% confidence intervals conditioned on the generating Bratu branch (n=60 low, n=60 high) for both 1D (Panel a) and 2D (Panel b) benchmarks. Lower-branch point inversion incurs 60/60 (100%) upper-branch violations in both dimensions, whereas branch- and closure-aware set inversion maintains 0/120 violations.",
            {"confirmatory_method_rows.csv": sha256(FROZEN_1D / "confirmatory_method_rows.csv"),
             "bratu_2d_method_rows.csv": sha256(EXT_RES / "bratu_2d_method_rows.csv")},
        ),
        (
            "fig5",
            "Sensor Noise Sweeps and Out-of-Catalog Misspecified Closure Safety Frontier",
            FIG5_SCRIPT,
            pd.DataFrame(f5_rows),
            "Tier-2 stress tests across sensor noise and out-of-catalog closure misspecification (n=120 cases per operating point). Panel (a) shows fixed-eta=0.012 coverage tracking the Gaussian containment law and transitioning to fail-closed empty-set fallback. Panel (b) verifies that matched 3-sigma tolerances obey the Theorem 5 conservatism bound. Panel (c) maps out-of-catalog closure multipliers kappa_* in [0.82, 1.18], showing empty-set fallback surge at eta=0.012 and elimination of the 8.33% unbuffered violation at kappa_*=1.05, eta=0.050 via the Theorem 3 peak margin delta_P=2*eta.",
            {"stress_noise_eta_sweep.csv": sha256(EXT_RES / "stress_noise_eta_sweep.csv"),
             "stress_misspecified_closure.csv": sha256(EXT_RES / "stress_misspecified_closure.csv")},
        ),
        (
            "fig6",
            "Conservatism-Safety Pareto Trade-off Across 1D and 2D Benchmarks",
            FIG6_SCRIPT,
            pd.DataFrame(f6_rows),
            "Conservatism-versus-safety Pareto trade-off and parameter-level cooling action curves across 1D and 2D benchmarks. Panel (a) plots mean normalized action against safety violation rate, placing set-valued inversion directly beside the truth-informed oracle at zero violations. Panel (b) shows mean cooling action across the six balanced generating theta levels in 1D and 2D.",
            {"confirmatory_summary_by_method.csv": sha256(FROZEN_1D / "confirmatory_summary_by_method.csv"),
             "bratu_2d_summary_by_method.csv": sha256(EXT_RES / "bratu_2d_summary_by_method.csv")},
        ),
    ]

    for fig_id, title, script_src, plot_df, caption_txt, up_sources in specs:
        fdir = STUDIO / fig_id
        fdir.mkdir(parents=True, exist_ok=True)
        csv_path = fdir / "plot_data.csv"
        plot_df.to_csv(csv_path, index=False)
        (fdir / "script.py").write_text(script_src, encoding="utf-8")
        (fdir / "plot.py").write_text(script_src, encoding="utf-8")
        (fdir / "caption_en.md").write_text(caption_txt + "\n", encoding="utf-8")
        (fdir / "requirements.figure.txt").write_text(REQ_TXT, encoding="utf-8")

        # Execute script.py
        subprocess.run([sys.executable, str(fdir / "script.py")], check=True)

        csv_sha = sha256(csv_path)
        outputs = {
            f"{fig_id}.pdf": sha256(fdir / f"{fig_id}.pdf"),
            f"{fig_id}.svg": sha256(fdir / f"{fig_id}.svg"),
            f"{fig_id}.png": sha256(fdir / f"{fig_id}.png"),
        }
        spec_json = {
            "figure_id": fig_id,
            "title": title,
            "palette": "Okabe-Ito",
            "source_sha256": csv_sha,
            "upstream_sources": up_sources,
        }
        prov_json = {
            "figure_id": fig_id,
            "source_csv": str(csv_path),
            "source_sha256": csv_sha,
            "rows": int(len(plot_df)),
            "outputs": outputs,
            "upstream_sources": up_sources,
            "qa_human_visual": "PENDING_INSPECTION",
        }
        (fdir / "figure_spec.json").write_text(json.dumps(spec_json, indent=2), encoding="utf-8")
        (fdir / "provenance.json").write_text(json.dumps(prov_json, indent=2), encoding="utf-8")
        cap_prov = (
            f"# {fig_id}: {title}\n\n"
            f"## Caption\n{caption_txt}\n\n"
            f"## Provenance\n- `plot_data.csv` SHA-256: `{csv_sha}` ({len(plot_df)} rows)\n"
            + "".join(f"- `{k}` SHA-256: `{v}`\n" for k, v in outputs.items())
            + "\n## Visual QA Log\n- QA-0..QA-4: Generated with Okabe-Ito palette, `pdf.fonttype=42`, `svg.fonttype='none'`, 600 DPI PNG.\n"
        )
        (fdir / "caption_and_provenance.md").write_text(cap_prov, encoding="utf-8")
        print(f"Built {fig_id}: {len(plot_df)} rows")


if __name__ == "__main__":
    build_data_and_write()
