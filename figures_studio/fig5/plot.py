"""Generate Figure 5: Sensor Noise (eta) & Misspecified Out-of-Catalog Closure Stress Test."""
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
