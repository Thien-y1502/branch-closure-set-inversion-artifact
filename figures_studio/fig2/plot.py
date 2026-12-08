"""Generate Figure 2: 1D & 2D Fold Bifurcation Sensitivity and 2D Spatial Profiles."""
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
