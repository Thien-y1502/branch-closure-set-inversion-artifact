"""Generate 7 publication-grade, native 7.16-in (IEEEtran full-width) vector PDF figures
for Paper #07: Branch- and Closure-Aware Set Inversion (Q1 Firm Upgrade).

Standards enforced:
- Native exact 7.16-in width (IEEEtran two-column figure* \textwidth -> ZERO LaTeX downscaling).
- Crisp STIX / Times typography at 9.0-10.5 pt (readable without zooming).
- Okabe-Ito colorblind-safe publication palette.
- 100% vector PDFs (imgs == 0 verified via PyMuPDF).
- Fail-closed CSV loading (zero silent defaults).
- Zero text/marker/legend/tick collisions (verified via eyes-on PNG QA).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "figures"
PNG_DIR = ROOT / "figure_qa_pngs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.2,
        "axes.linewidth": 0.85,
        "lines.linewidth": 1.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "standard",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

C_BCSI = "#0072B2"
C_BCSI_DARK = "#004C77"
C_SIVIA = "#E69F00"
C_PCE = "#D55E00"
C_LAP = "#CC79A7"
C_MCMC = "#009E73"
C_ORACLE = "#222222"
C_SLATE = "#5C6B73"
C_RED = "#B22222"
C_LIGHT_BG = "#F6F8FA"
C_WARN_BG = "#FDF3F2"
C_SAFE_BG = "#EEF7FC"

W_FULL = 7.16


def save_and_verify(fig: plt.Figure, filename: str) -> Path:
    pdf_path = FIG_DIR / filename
    fig.savefig(pdf_path, format="pdf", dpi=300)
    plt.close(fig)
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    n_imgs = len(page.get_images(full=True))
    w_in = page.rect.width / 72.0
    h_in = page.rect.height / 72.0
    if n_imgs != 0:
        raise RuntimeError(f"Raster image embedded in {filename}: imgs={n_imgs}")
    if abs(w_in - W_FULL) > 0.05:
        raise RuntimeError(f"Figure {filename} width {w_in:.3f} in != {W_FULL:.2f} in")
    pix = page.get_pixmap(dpi=200)
    pix.save(PNG_DIR / filename.replace(".pdf", ".png"))
    doc.close()
    print(f"  [OK] {filename}: {w_in:.2f} x {h_in:.2f} in, imgs={n_imgs}")
    return pdf_path


def ortho_arrow(ax, pts: list[tuple[float, float]], color: str = "#333333", lw: float = 1.25, ls: str = "-"):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=5)
    arr = FancyArrowPatch(
        pts[-2],
        pts[-1],
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color,
        lw=lw,
        linestyle=ls,
        mutation_scale=1.0,
        zorder=6,
    )
    ax.add_patch(arr)


# ===========================================================================
# FIGURE 1: Graphic-Rich Domain-Glyph Architecture & Mechanistic Contrast
# ===========================================================================
def build_fig1(df_cyl: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(W_FULL, 4.00))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 55.8)
    ax.axis("off")

    card1 = FancyBboxPatch((0.8, 1.4), 26.2, 52.6, boxstyle="round,pad=0.3,rounding_size=1.2",
                           fc=C_LIGHT_BG, ec="#C8D2DC", lw=0.9, zorder=1)
    card2 = FancyBboxPatch((28.8, 1.4), 32.4, 52.6, boxstyle="round,pad=0.3,rounding_size=1.2",
                           fc="#FFFFFF", ec="#C8D2DC", lw=0.9, zorder=1)
    card3_top = FancyBboxPatch((63.0, 28.6), 36.2, 25.4, boxstyle="round,pad=0.3,rounding_size=1.2",
                               fc=C_WARN_BG, ec="#E2B4AE", lw=1.0, zorder=1)
    card3_bot = FancyBboxPatch((63.0, 1.4), 36.2, 25.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                               fc=C_SAFE_BG, ec="#7AB2D3", lw=1.1, zorder=1)
    for c in (card1, card2, card3_top, card3_bot):
        ax.add_patch(c)

    ax.text(13.9, 51.6, "(a) 18650 Cell & Sparse Sensors", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#1D2D3A", zorder=4)
    ax.text(45.0, 51.6, "(b) Fold Manifold & Closure Ridge", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#1D2D3A", zorder=4)
    ax.text(81.1, 51.6, "(c) Branch-Blind Baselines Fail", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=C_RED, zorder=4)
    ax.text(81.1, 24.3, "(d) Proposed BCSI Certification", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=C_BCSI, zorder=4)

    # Panel (a): Cylindrical 18650 cutaway vector glyph
    cx, cy = 13.9, 35.4
    ax.add_patch(Circle((cx, cy), 10.0, fc="#DCE4EC", ec="#3A4A58", lw=1.3, zorder=2))
    ring_colors = ["#8B1E1E", "#C93B2B", "#E67E22", "#F4B942", "#FBE39E"]
    ring_radii = [2.2, 4.1, 6.0, 7.8, 9.3]
    for r_val, r_col in zip(reversed(ring_radii), reversed(ring_colors)):
        ax.add_patch(Circle((cx, cy), r_val, fc=r_col, ec="none", alpha=0.88, zorder=2.5))
    theta_sp = np.linspace(0.5, 6.2 * np.pi, 300)
    r_sp = 0.47 * theta_sp
    mask_sp = r_sp <= 9.0
    ax.plot(cx + r_sp[mask_sp] * np.cos(theta_sp[mask_sp]),
            cy + r_sp[mask_sp] * np.sin(theta_sp[mask_sp]),
            color="#3B2F2F", lw=0.45, alpha=0.42, zorder=3)

    for ang_deg in (35, 145, 215, 325):
        ang = math.radians(ang_deg)
        x0, y0 = cx + 10.4 * math.cos(ang), cy + 10.4 * math.sin(ang)
        x1, y1 = cx + 12.7 * math.cos(ang), cy + 12.7 * math.sin(ang)
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                     arrowstyle="-|>,head_length=3.5,head_width=2.2",
                                     color=C_BCSI, lw=1.0, zorder=4))
    ax.text(13.9, 47.4, r"Convective cooling $\mathrm{Bi} = hR/k_r$", ha="center", va="center",
            fontsize=8.1, color=C_BCSI, zorder=4)

    ax.plot([cx, cx + 9.5], [cy, cy], color="#111111", lw=0.8, ls="--", zorder=4)
    for sx in (cx, cx + 4.7, cx + 9.4):
        ax.plot(sx, cy, "o", ms=4.4, mfc="#FFFFFF", mec="#111111", mew=1.2, zorder=6)
    ax.text(cx - 0.2, cy - 2.5, r"$r=0$", ha="center", va="top", fontsize=7.8, color="#FFFFFF", fontweight="bold", zorder=6)
    ax.text(cx + 4.7, cy + 2.2, r"$0.5R$", ha="center", va="bottom", fontsize=7.6, color="#1D2D3A",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.85), zorder=6)
    ax.text(cx + 9.4, cy - 3.3, r"$q_{\mathrm{wall}}$", ha="center", va="top", fontsize=7.8, color="#1D2D3A",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.88), zorder=6)

    ax.text(13.9, 21.6, r"Radius $R=9$ mm, $E_a=135.1$ kJ/mol", ha="center", va="center", fontsize=7.9, color="#2D3A45")
    ax.text(13.9, 18.6, r"Uncertain closure $\kappa_c = k_{r,0}/k_{r,c}$", ha="center", va="center", fontsize=7.9, color="#2D3A45")

    obs_box = FancyBboxPatch((2.6, 3.8), 22.6, 11.4, boxstyle="round,pad=0.2,rounding_size=0.8",
                             fc="#FFFFFF", ec="#4A6072", lw=1.0, zorder=3)
    ax.add_patch(obs_box)
    ax.text(13.9, 12.4, "Bounded Sensor Box", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1D2D3A", zorder=4)
    ax.text(13.9, 8.8, r"$y = G(q_*) + \varepsilon,\;\|\varepsilon\|_\infty \leq \eta_{\mathrm{obs}}$",
            ha="center", va="center", fontsize=8.2, color="#222222", zorder=4)
    ax.text(13.9, 5.6, "Primary or hidden-core BMS", ha="center", va="center", fontsize=7.8, color=C_SLATE, zorder=4)

    ortho_arrow(ax, [(13.9, 25.0), (13.9, 15.5)], color="#4A6072", lw=1.15)

    # Panel (b): Embedded True Fold Bifurcation Curve (generous left padding inside Card 2!)
    ax_b = fig.add_axes([0.352, 0.255, 0.242, 0.56])
    g4 = df_cyl[df_cyl["Bi"] == 4.0]
    g_lo = g4[g4["branch"] == "low"]
    g_hi = g4[g4["branch"] == "high"]

    ax_b.plot(g_lo["lam_norm"], g_lo["peak_u"], color=C_BCSI, lw=2.0, label=r"Safe lower ($b=-$)")
    ax_b.plot(g_hi["lam_norm"], g_hi["peak_u"], color=C_RED, lw=2.0, ls="--", label=r"Runaway ($b=+$)")
    idx_f = g_lo["lam_norm"].idxmax()
    lam_f, pk_f = float(g_lo.loc[idx_f, "lam_norm"]), float(g_lo.loc[idx_f, "peak_u"])
    ax_b.plot(lam_f, pk_f, "o", ms=5.5, mfc="#FFD700", mec="#111111", mew=1.1, zorder=6)
    ax_b.annotate(r"Fold $\lambda_c$" + "\n" + r"$d\lambda/du=0$",
                  xy=(lam_f, pk_f), xytext=(0.62, 1.56),
                  fontsize=7.8, color="#1D2D3A",
                  arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.9))

    ax_b.axhline(1.0, color="#444444", ls=":", lw=1.1)
    ax_b.text(0.15, 1.07, r"Limit $L=1.0$", fontsize=7.6, color="#333333")

    # Place vertical example at lam_ex = 0.62 so lower-right legend sits in open space
    lam_ex = 0.62
    u_lo_ex = float(np.interp(lam_ex, g_lo["lam_norm"], g_lo["peak_u"]))
    hi_ord = np.argsort(g_hi["lam_norm"].to_numpy())
    u_hi_ex = float(np.interp(lam_ex, g_hi["lam_norm"].to_numpy()[hi_ord], g_hi["peak_u"].to_numpy()[hi_ord]))
    ax_b.vlines(lam_ex, u_lo_ex, u_hi_ex, color=C_SLATE, ls="-.", lw=1.0)
    ax_b.plot([lam_ex], [u_lo_ex], "s", ms=4.8, mfc=C_BCSI, mec="#111111", zorder=7)
    ax_b.plot([lam_ex], [u_hi_ex], "^", ms=5.5, mfc=C_RED, mec="#111111", zorder=7)
    ax_b.text(0.32, 3.25, "Upper truth\n" + r"($u_{\max} > L$)", fontsize=7.5, color=C_RED, ha="center")
    ax_b.annotate("", xy=(lam_ex - 0.02, u_hi_ex), xytext=(0.47, 3.30),
                  arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=0.85))

    ax_b.set_xlim(0.12, 1.08)
    ax_b.set_ylim(0.0, 4.35)
    ax_b.set_xlabel(r"Normalized loading $\lambda / \lambda_c$", fontsize=8.3, labelpad=2)
    ax_b.set_ylabel(r"Core excess temp. $u_{\max}$", fontsize=8.3, labelpad=2)
    ax_b.tick_params(labelsize=7.7)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0, handlelength=1.4, borderpad=0.25)

    ax.text(45.0, 6.2, r"Closure ridge: $\kappa_{\mathrm{low}}\theta_1 = \kappa_{\mathrm{high}}\theta_2 = \lambda$",
            ha="center", va="center", fontsize=8.1, color="#1D2D3A",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F2F5F8", ec="#C8D2DC", lw=0.8), zorder=4)
    ax.text(45.0, 2.9, r"$\mathrm{rank}\,D_{(\kappa,\theta)}\widetilde{G}_b \leq 1$ (Theorem 1)",
            ha="center", va="center", fontsize=7.8, color=C_SLATE, zorder=4)

    ortho_arrow(ax, [(25.4, 9.5), (27.9, 9.5), (27.9, 28.0), (28.8, 28.0)], color="#4A6072", lw=1.2)
    ortho_arrow(ax, [(61.2, 38.6), (63.0, 38.6)], color=C_RED, lw=1.25)
    ortho_arrow(ax, [(61.2, 17.5), (63.0, 17.5)], color=C_BCSI, lw=1.35)

    # Panel (c): Branch-Blind Baselines Fail (clean Unicode en-dash!)
    b_pce = FancyBboxPatch((64.6, 39.2), 33.0, 9.4, boxstyle="round,pad=0.18,rounding_size=0.6",
                           fc="#FFFFFF", ec="#DDA39E", lw=0.9, zorder=3)
    ax.add_patch(b_pce)
    ax.text(65.8, 46.2, "PCE & Bayesian MAP+Laplace", ha="left", va="center",
            fontsize=8.3, fontweight="bold", color=C_PCE, zorder=4)
    ax.text(65.8, 43.0, "Single-sheet / local Gaussian breaks at fold", ha="left", va="center",
            fontsize=7.8, color="#333333", zorder=4)
    ax.text(65.8, 40.4, "50.0% false-safe  |  46\u201350% coverage", ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=C_RED, zorder=4)

    b_siv = FancyBboxPatch((64.6, 29.8), 33.0, 8.3, boxstyle="round,pad=0.18,rounding_size=0.6",
                           fc="#FFFFFF", ec="#E4C68D", lw=0.9, zorder=3)
    ax.add_patch(b_siv)
    ax.text(65.8, 36.0, "Branch-Blind SIVIA  /  Adaptive MCMC", ha="left", va="center",
            fontsize=8.2, fontweight="bold", color="#8A5A00", zorder=4)
    ax.text(65.8, 33.1, "SIVIA wraps branches: OER 41\u00d7\u2013229\u00d7, d=0.80", ha="left", va="center",
            fontsize=7.7, color="#333333", zorder=4)
    ax.text(65.8, 30.8, "MCMC: 95% tail risk (1\u20136% fail), 15 ms", ha="left", va="center",
            fontsize=7.7, color="#333333", zorder=4)

    # Panel (d): Proposed BCSI Certification
    step1 = FancyBboxPatch((64.6, 13.3), 15.5, 8.3, boxstyle="round,pad=0.15,rounding_size=0.6",
                           fc="#FFFFFF", ec=C_BCSI, lw=1.0, zorder=3)
    step2 = FancyBboxPatch((82.1, 13.3), 15.5, 8.3, boxstyle="round,pad=0.15,rounding_size=0.6",
                           fc="#FFFFFF", ec=C_BCSI, lw=1.0, zorder=3)
    ax.add_patch(step1)
    ax.add_patch(step2)
    ax.text(72.35, 19.2, "1. Arc-Length Map", ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_BCSI, zorder=4)
    ax.text(72.35, 15.7, r"Index $(c, b, s)$" + "\nNo fold singularity", ha="center", va="center", fontsize=7.6, color="#222222", zorder=4)
    ax.text(89.85, 19.2, "2. Exact Slab Gate", ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_BCSI, zorder=4)
    ax.text(89.85, 15.7, r"$\|G(q)-y\|_\infty \leq \eta_{\mathrm{eff}}$" + "\nFail-closed $d=1$", ha="center", va="center", fontsize=7.6, color="#222222", zorder=4)
    ortho_arrow(ax, [(80.2, 17.4), (82.0, 17.4)], color=C_BCSI, lw=1.25)

    badge = FancyBboxPatch((64.6, 2.8), 33.0, 8.6, boxstyle="round,pad=0.18,rounding_size=0.6",
                           fc="#0072B2", ec="#005587", lw=1.0, zorder=3)
    ax.add_patch(badge)
    ax.text(81.1, 9.0, "Certified Guarantees Under Bounded Error", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(81.1, 5.2, "100% cov. | OER 1.00\u20131.03 | 0.0% fail | 0.12 ms",
            ha="center", va="center", fontsize=7.6, color="#EAF6FF", zorder=4)
    ortho_arrow(ax, [(89.85, 13.1), (89.85, 11.6)], color=C_BCSI, lw=1.2)

    save_and_verify(fig, "fig1.pdf")


# ===========================================================================
# FIGURE 2: Multi-System Fold Geometry & Real Cylindrical 18650 Physics
# ===========================================================================
def build_fig2(df_1d: pd.DataFrame, df_2d: pd.DataFrame, df_cyl: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.85))
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.19, top=0.87, wspace=0.31)

    ax = axes[0]
    ax.plot(df_1d["lam_norm"], df_1d["peak"], color=C_BCSI, lw=1.8, label=r"1D Bratu ($\lambda_c=3.51$)")
    ax.plot(df_2d["lam_norm"], df_2d["peak"], color=C_MCMC, lw=1.8, ls="--", label=r"2D Bratu ($\lambda_c=6.81$)")
    c4 = df_cyl[df_cyl["Bi"] == 4.0]
    ax.plot(c4["lam_norm"], c4["peak_u"], color=C_PCE, lw=1.9, ls="-.", label=r"18650 Bi=4 ($\lambda_c=1.32$)")
    ax.axhline(1.0, color="#333333", ls=":", lw=1.1)
    ax.text(0.18, 1.12, r"Limit $L=1.0$", fontsize=7.9, color="#333333")
    ax.set_xlim(0.15, 1.06)
    ax.set_ylim(0.0, 5.1)
    ax.set_xlabel(r"Normalized loading $\lambda / \lambda_c$")
    ax.set_ylabel(r"Uncontrolled peak $u_{\max}$")
    ax.set_title("(a) Cross-System Fold Curves", fontweight="bold", pad=6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.1, borderpad=0.25)
    ax.grid(True, alpha=0.25, lw=0.6)

    ax = axes[1]
    bi_styles = [
        (1.0, C_PCE, "-", r"Bi=1 (Air, $T_c=117.6^\circ$C)"),
        (4.0, C_BCSI, "--", r"Bi=4 (Plate, $T_c=125.7^\circ$C)"),
        (10.0, C_MCMC, "-.", r"Bi=10 (Imm., $T_c=128.3^\circ$C)"),
    ]
    for bi_v, col, ls, lbl in bi_styles:
        gb = df_cyl[(df_cyl["Bi"] == bi_v) & (df_cyl["T0_C"].notna())]
        ax.plot(gb["T0_C"], gb["dT_core_K"], color=col, ls=ls, lw=1.8, label=lbl)
        idx_f = gb["T0_C"].idxmax()
        ax.plot(gb.loc[idx_f, "T0_C"], gb.loc[idx_f, "dT_core_K"], "o", ms=4.5, mfc=col, mec="#111111", mew=0.8)
    ax.axhline(9.51, color="#333333", ls=":", lw=1.1)
    ax.text(105.0, 10.6, r"$\Delta T_{\mathrm{lim}}=9.5$ K", fontsize=7.7, color="#333333")
    ax.set_xlim(104.0, 131.0)
    ax.set_ylim(0.0, 48.0)
    ax.set_xlabel(r"Ambient temperature $T_0$ ($^\circ$C)")
    ax.set_ylabel(r"Core excess $\Delta T_{\mathrm{core}}$ (K)")
    ax.set_title("(b) 18650 Convective Biot Regimes", fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.0, borderpad=0.22)
    ax.grid(True, alpha=0.25, lw=0.6)

    ax = axes[2]
    sys.path.insert(0, str(ROOT / "experiments"))
    from solvers_core import LIION_18650, continue_cyl_fk, liion_lambda_from_T0_C, solve_cyl_fk_exact

    beta_li = LIION_18650["beta_act_ref"]
    dT_fk = LIION_18650["dT_FK_ref_K"]
    L101, c101, f101 = continue_cyl_fk(n=101, bi=4.0, beta=beta_li, ds=0.04)
    lam_122 = liion_lambda_from_T0_C(122.0)
    u_lo, _ = solve_cyl_fk_exact(lam_122, "low", 4.0, beta_li, L101, c101, f101)
    u_hi, _ = solve_cyl_fk_exact(lam_122, "high", 4.0, beta_li, L101, c101, f101)
    r_mm = np.linspace(0.0, 9.0, 101)
    ax.plot(r_mm, u_lo * dT_fk, color=C_BCSI, lw=2.0, label="Lower safe branch")
    ax.plot(r_mm, u_hi * dT_fk, color=C_RED, lw=2.0, ls="--", label="Upper runaway branch")
    for r_pos in (0.0, 4.5, 9.0):
        idx_r = int(round(r_pos / 9.0 * 100))
        ax.plot([r_pos, r_pos], [u_lo[idx_r] * dT_fk, u_hi[idx_r] * dT_fk], color=C_SLATE, ls=":", lw=1.0)
        ax.plot(r_pos, u_lo[idx_r] * dT_fk, "o", ms=4.5, mfc=C_BCSI, mec="#111111", zorder=5)
        ax.plot(r_pos, u_hi[idx_r] * dT_fk, "^", ms=5.0, mfc=C_RED, mec="#111111", zorder=5)
    ax.text(0.30, 18.0, "Core", fontsize=7.8, color="#333333")
    ax.text(4.75, 13.0, "Mid", fontsize=7.8, color="#333333")
    ax.text(7.2, 8.8, "Wall", fontsize=7.8, color="#333333")
    ax.set_xlim(-0.35, 9.35)
    ax.set_ylim(0.0, 35.5)
    ax.set_xlabel(r"Radial coordinate $r$ (mm)")
    ax.set_ylabel(r"Excess temp. $T(r)-T_0$ (K)")
    ax.set_title(r"(c) 18650 Radial Profiles ($122^\circ$C)", fontweight="bold", pad=6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2, borderpad=0.25)
    ax.grid(True, alpha=0.25, lw=0.6)

    save_and_verify(fig, "fig2.pdf")


# ===========================================================================
# FIGURE 3: Empirical Verification of Theorem 6 (Fold Hausdorff Scaling & h^2)
# ===========================================================================
def build_fig3(df_t6: pd.DataFrame, df_h2: pd.DataFrame, master_json: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 3.05))
    fig.subplots_adjust(left=0.082, right=0.985, bottom=0.18, top=0.77, wspace=0.33)

    slopes = master_json["theorem6_slopes"]

    for idx_p, (ax, sys_tag, title_str) in enumerate((
        (axes[0], "Bratu_1D", "(a) 1D Bratu Fold Scaling"),
        (axes[1], "LiIon_18650_Bi4", "(b) 18650 Thermal Fold Scaling"),
    )):
        g = df_t6[df_t6["system"] == sys_tag].sort_values("eps")
        eps = g["eps"].to_numpy()
        sl = slopes[sys_tag]

        ax.loglog(eps, g["w_peak_param_fold"], "s-", color=C_PCE, ms=4.5, lw=1.7,
                  label=r"Param $\to$ peak ($O(\sqrt{\varepsilon})$)")
        ax.loglog(eps, g["w_peak_param_theory"], ":", color="#222222", lw=1.15,
                  label=r"Theory $2\sqrt{\varepsilon/\alpha}$")
        ax.loglog(eps, g["w_peak_bcsi_fold"], "o-", color=C_BCSI, ms=4.5, lw=1.8,
                  label=r"BCSI peak @ $\lambda_c$ ($O(\varepsilon)$)")
        ax.loglog(eps, g["w_lam_bcsi_away"], "^--", color=C_MCMC, ms=4.2, lw=1.5,
                  label=r"BCSI $\Delta\lambda$ interior ($O(\varepsilon)$)")
        ax.loglog(eps, g["w_lam_bcsi_fold"], "D-.", color=C_LAP, ms=4.0, lw=1.6,
                  label=r"BCSI $\Delta\lambda$ @ $\lambda_c$ ($O(\varepsilon^2)$)")

        # Compact inline slope box in empty lower-right corner (no curve overlap!)
        slope_txt = (
            f"Fitted slopes:\n"
            f"Param: {sl['slope_param_to_peak_fold']:.2f}\n"
            f"Peak@fold: {sl['slope_bcsi_peak_fold']:.2f}\n"
            f"$\\Delta\\lambda$@fold: {sl['slope_bcsi_lam_fold']:.2f}"
        )
        ax.text(0.96, 0.05, slope_txt, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.9, color="#1D2D3A",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#C8D2DC", alpha=0.92, lw=0.7))

        ax.set_xlabel(r"Error bound scale $\varepsilon$")
        ax.set_ylabel("Hausdorff enclosure width")
        ax.set_title(title_str, fontweight="bold", pad=6)
        ax.set_ylim(2e-8, 2.5)
        ax.grid(True, which="both", alpha=0.22, lw=0.55)

    # Panel (c): Clean O(h^2) finite-difference discretization convergence
    ax = axes[2]
    h_cyl = df_h2["h_fd"].to_numpy()
    err_cyl = df_h2["abs_err_vs_321"].to_numpy()
    ord_cyl = slopes["cyl18650_h_convergence_order"]
    ax.loglog(h_cyl, err_cyl, "o-", color=C_BCSI, ms=5.0, lw=1.9,
              label=rf"18650 Cyl ($h^{{{ord_cyl:.2f}}}$)")

    v2d = master_json["verification"]["bratu_2d"]
    l_ref = v2d["lam_crit_richardson"]
    h_2d = np.array([1.0 / 24.0, 1.0 / 48.0, 1.0 / 72.0])
    e_2d = np.array([abs(v2d["lam_crit_n23"] - l_ref),
                     abs(v2d["lam_crit_n47"] - l_ref),
                     abs(v2d["lam_crit_n71"] - l_ref)])
    ax.loglog(h_2d, e_2d, "s--", color=C_PCE, ms=4.8, lw=1.8, label=r"2D Bratu ($h^{2.0}$)")

    h_ref = np.array([0.006, 0.052])
    ax.loglog(h_ref, 0.26 * (h_ref ** 2), ":", color="#222222", lw=1.2, label=r"Ref. $O(h_{\mathrm{fd}}^2)$")

    ax.set_xticks([0.006, 0.01, 0.02, 0.05])
    ax.set_xticklabels(["0.006", "0.01", "0.02", "0.05"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(0.005, 0.062)
    ax.set_ylim(4e-6, 1.8e-2)
    ax.set_xlabel(r"Mesh spacing $h_{\mathrm{fd}}$")
    ax.set_ylabel(r"Fold error $|\lambda_c(h)-\lambda_c^*|$")
    ax.set_title("(c) Discretization Convergence", fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2, borderpad=0.25)
    ax.grid(True, which="both", alpha=0.22, lw=0.55)

    # Shared top legend for Panels (a) & (b) — zero overlap with curves!
    h_ab, l_ab = axes[0].get_legend_handles_labels()
    fig.legend(h_ab, l_ab, loc="upper center", bbox_to_anchor=(0.37, 0.985),
               ncol=3, frameon=True, framealpha=0.95, fontsize=7.5, columnspacing=0.9, handlelength=1.6)

    save_and_verify(fig, "fig3.pdf")


# ===========================================================================
# FIGURE 4: 5-Method Matched-Budget Benchmark Across All Systems (sigma=0.015)
# ===========================================================================
def build_fig4(df_sum: pd.DataFrame) -> None:
    sub = df_sum[df_sum["sigma_eps"] == 0.015].copy()
    systems = [
        ("Bratu_1D", "1D Bratu"),
        ("Bratu_2D", "2D Bratu"),
        ("LiIon_18650_Bi4", "18650\n(Core)"),
        ("LiIon_18650_Bi4_HiddenCore", "18650\n(Hidden)"),
        ("18650_MultiParam_3D", "18650\n(3D MP)"),
    ]
    methods = [
        ("PCE", "PCE", C_PCE),
        ("SIVIA_Blind", "SIVIA (Blind)", C_SIVIA),
        ("Bayes_Laplace", "Laplace", C_LAP),
        ("Adaptive_MCMC", "Adapt. MCMC", C_MCMC),
        ("BCSI", "BCSI (Proposed)", C_BCSI),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 4.60))
    fig.subplots_adjust(left=0.082, right=0.985, bottom=0.10, top=0.86, wspace=0.26, hspace=0.52)

    x = np.arange(len(systems))
    width = 0.155
    offsets = (np.arange(len(methods)) - 2.0) * width

    def get_vals(metric_col: str, lo_col: str | None = None, hi_col: str | None = None):
        out = {}
        for m_key, _, _ in methods:
            vals, elo, ehi = [], [], []
            for s_key, _ in systems:
                row = sub[(sub["system"] == s_key) & (sub["method"] == m_key)]
                if len(row) != 1:
                    raise RuntimeError(f"Expected 1 row for {(s_key, m_key)}, found {len(row)}")
                v = float(row[metric_col].iloc[0])
                vals.append(v)
                if lo_col and hi_col:
                    elo.append(max(0.0, v - float(row[lo_col].iloc[0])))
                    ehi.append(max(0.0, float(row[hi_col].iloc[0]) - v))
            out[m_key] = (np.array(vals), np.array(elo), np.array(ehi))
        return out

    ax = axes[0, 0]
    d_cov = get_vals("param_cov_pct", "param_cov_ci_lo", "param_cov_ci_hi")
    for (m_key, m_lbl, col), off in zip(methods, offsets):
        v, el, eh = d_cov[m_key]
        ax.bar(x + off, v, width=width * 0.92, color=col, edgecolor="#222222", lw=0.45,
               yerr=[el, eh], capsize=1.8, error_kw={"lw": 0.75}, label=m_lbl)
    ax.axhline(100.0, color="#222222", ls=":", lw=0.9)
    ax.set_ylim(0.0, 113.0)
    ax.set_ylabel("Param. coverage (%)")
    ax.set_title("(a) Parameter Containment Coverage (95% CI)", fontweight="bold", pad=5)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in systems], fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.25, lw=0.6)

    ax = axes[0, 1]
    d_oer = get_vals("oer_peak_mean", "oer_peak_ci_lo", "oer_peak_ci_hi")
    for (m_key, m_lbl, col), off in zip(methods, offsets):
        v, _, _ = d_oer[m_key]
        ax.bar(x + off, v, width=width * 0.92, color=col, edgecolor="#222222", lw=0.45)
    ax.axhline(1.0, color="#111111", ls="--", lw=1.15)
    ax.text(4.42, 1.18, "Oracle=1.0", ha="right", va="bottom", fontsize=7.6, color="#111111")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 130.0)
    ax.set_ylabel("Overestimation ratio (OER)")
    ax.set_title("(b) Outer-Enclosure Sharpness (Log Scale)", fontweight="bold", pad=5)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in systems], fontsize=8.0)
    ax.grid(True, axis="y", which="both", alpha=0.22, lw=0.55)

    ax = axes[1, 0]
    d_fs = get_vals("false_safe_cont_pct", "false_safe_cont_ci_lo", "false_safe_cont_ci_hi")
    for (m_key, m_lbl, col), off in zip(methods, offsets):
        v, el, eh = d_fs[m_key]
        ax.bar(x + off, v, width=width * 0.92, color=col, edgecolor="#222222", lw=0.45,
               yerr=[el, eh], capsize=1.8, error_kw={"lw": 0.75})
    ax.set_ylim(0.0, 62.0)
    ax.set_ylabel("False-safe rate (%)")
    ax.set_title("(c) False-Safe / Missed-Instability Rate (Lower = Safer)", fontweight="bold", pad=5)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in systems], fontsize=8.0)
    # Place badge cleanly in open upper-middle band y=28 (ZERO overlap with MCMC bars!)
    ax.text(2.0, 27.0, "BCSI & SIVIA: 0.0% false-safe across all systems", ha="center", va="center",
            fontsize=7.7, color=C_BCSI, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#EEF7FC", ec=C_BCSI, lw=0.8))
    ax.grid(True, axis="y", alpha=0.25, lw=0.6)

    ax = axes[1, 1]
    d_rt = get_vals("runtime_ms_mean", "runtime_ms_ci_lo", "runtime_ms_ci_hi")
    for (m_key, m_lbl, col), off in zip(methods, offsets):
        v, _, _ = d_rt[m_key]
        ax.bar(x + off, v, width=width * 0.92, color=col, edgecolor="#222222", lw=0.45)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 45.0)
    ax.set_ylabel("Runtime (ms / case)")
    ax.set_title("(d) Online Certification Wall-Clock Runtime", fontweight="bold", pad=5)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in systems], fontsize=8.0)
    ax.grid(True, axis="y", which="both", alpha=0.22, lw=0.55)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.985),
               ncol=5, frameon=True, framealpha=0.95, fontsize=8.4, columnspacing=1.1, handlelength=1.4)

    save_and_verify(fig, "fig4.pdf")


# ===========================================================================
# FIGURE 5: Noise Scaling & Convective Biot Regime Sensitivity on 18650 Cell
# ===========================================================================
def build_fig5(df_sum: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.95))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.79, wspace=0.32)

    sigmas = [0.004, 0.015, 0.035]
    sigma_K = [0.04, 0.15, 0.35]

    ax = axes[0]
    g_core = df_sum[df_sum["system"] == "LiIon_18650_Bi4"]
    g_hid = df_sum[df_sum["system"] == "LiIon_18650_Bi4_HiddenCore"]
    for m_key, col, mk in (
        ("BCSI", C_BCSI, "o"),
        ("Adaptive_MCMC", C_MCMC, "s"),
        ("PCE", C_PCE, "^"),
        ("Bayes_Laplace", C_LAP, "D"),
    ):
        ys = [float(g_core[(g_core["method"] == m_key) & (g_core["sigma_eps"] == s)]["param_cov_pct"].iloc[0]) for s in sigmas]
        ax.plot(sigma_K, ys, marker=mk, color=col, lw=1.8, ms=5.0)
    ys_bh = [float(g_hid[(g_hid["method"] == "BCSI") & (g_hid["sigma_eps"] == s)]["param_cov_pct"].iloc[0]) for s in sigmas]
    ax.plot(sigma_K, ys_bh, marker="v", color=C_BCSI_DARK, ls="--", lw=1.4, ms=4.5)
    ax.set_xscale("log")
    ax.set_xticks(sigma_K)
    ax.set_xticklabels(["0.04", "0.15", "0.35"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(0.032, 0.44)
    ax.set_ylim(30.0, 108.0)
    ax.set_xlabel(r"Sensor noise $\sigma_T$ (K)")
    ax.set_ylabel("Param. coverage (%)")
    ax.set_title("(a) 18650 Coverage vs. Noise", fontweight="bold", pad=6)
    ax.grid(True, alpha=0.25, lw=0.6)

    ax = axes[1]
    for m_key, col, mk in (
        ("SIVIA_Blind", C_SIVIA, "P"),
        ("BCSI", C_BCSI, "o"),
        ("Adaptive_MCMC", C_MCMC, "s"),
        ("PCE", C_PCE, "^"),
    ):
        ys = [float(g_core[(g_core["method"] == m_key) & (g_core["sigma_eps"] == s)]["oer_peak_mean"].iloc[0]) for s in sigmas]
        ax.plot(sigma_K, ys, marker=mk, color=col, lw=1.8, ms=5.2)
    ax.axhline(1.0, color="#111111", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sigma_K)
    ax.set_xticklabels(["0.04", "0.15", "0.35"])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(0.032, 0.44)
    ax.set_ylim(0.25, 360.0)
    ax.set_xlabel(r"Sensor noise $\sigma_T$ (K)")
    ax.set_ylabel("Overestimation ratio (OER)")
    ax.set_title("(b) Enclosure Sharpness vs. Noise", fontweight="bold", pad=6)
    ax.grid(True, which="both", alpha=0.22, lw=0.55)

    ax = axes[2]
    regimes = [
        ("LiIon_18650_Bi1", "Bi=1\nAir"),
        ("LiIon_18650_Bi4", "Bi=4\nPlate"),
        ("LiIon_18650_Bi10", "Bi=10\nImm."),
        ("18650_MultiParam_3D", "3D MP\nJoint"),
    ]
    sub15 = df_sum[df_sum["sigma_eps"] == 0.015]
    xr = np.arange(len(regimes))
    bw = 0.19
    for idx_m, (m_key, col) in enumerate((
        ("SIVIA_Blind", C_SIVIA),
        ("BCSI", C_BCSI),
        ("Oracle", C_ORACLE),
        ("PCE", C_PCE),
    )):
        vals = [float(sub15[(sub15["system"] == rk) & (sub15["method"] == m_key)]["mean_d"].iloc[0]) for rk, _ in regimes]
        ax.bar(xr + (idx_m - 1.5) * bw, vals, width=bw * 0.92, color=col, edgecolor="#222222", lw=0.45)
    ax.set_xticks(xr)
    ax.set_xticklabels([r[1] for r in regimes], fontsize=7.9)
    ax.set_ylim(0.0, 0.94)
    ax.set_ylabel(r"Mean cooling action $\bar{d}$")
    ax.set_title("(c) Cooling Cost Across Biot", fontweight="bold", pad=6)
    ax.grid(True, axis="y", alpha=0.25, lw=0.6)

    # Explicit clean deduplicated 7-item legend (including Oracle!)
    leg_handles = [
        plt.Line2D([0], [0], color=C_BCSI, marker="o", ms=5.0, lw=1.7, label="BCSI"),
        plt.Line2D([0], [0], color=C_BCSI_DARK, marker="v", ms=4.5, lw=1.4, ls="--", label="BCSI (Hidden)"),
        plt.Line2D([0], [0], color=C_ORACLE, marker="s", ms=5.5, lw=0, label="Oracle"),
        plt.Line2D([0], [0], color=C_SIVIA, marker="P", ms=5.5, lw=1.7, label="SIVIA (Blind)"),
        plt.Line2D([0], [0], color=C_MCMC, marker="s", ms=5.0, lw=1.7, label="Adapt. MCMC"),
        plt.Line2D([0], [0], color=C_LAP, marker="D", ms=4.8, lw=1.7, label="Laplace"),
        plt.Line2D([0], [0], color=C_PCE, marker="^", ms=5.2, lw=1.7, label="PCE"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.985),
               ncol=7, frameon=True, framealpha=0.95, fontsize=7.4, columnspacing=0.75, handlelength=1.4, handletextpad=0.35)

    save_and_verify(fig, "fig5.pdf")


# ===========================================================================
# FIGURE 6: Pareto Safety-Conservatism-Speed Synthesis
# ===========================================================================
def build_fig6(df_sum: pd.DataFrame) -> None:
    sub = df_sum[df_sum["sigma_eps"] == 0.015].copy()
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 3.15))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.80, wspace=0.28)

    sys_markers = {
        "Bratu_1D": ("o", "1D Bratu"),
        "Bratu_2D": ("s", "2D Bratu"),
        "LiIon_18650_Bi4": ("^", "18650 Bi=4"),
        "LiIon_18650_Bi4_HiddenCore": ("v", "18650 Hidden"),
        "18650_MultiParam_3D": ("D", "18650 3D MP"),
    }
    meth_colors = {
        "BCSI": (C_BCSI, "BCSI (Proposed)"),
        "Oracle": (C_ORACLE, "Oracle"),
        "Adaptive_MCMC": (C_MCMC, "Adapt. MCMC"),
        "SIVIA_Blind": (C_SIVIA, "SIVIA (Blind)"),
        "Bayes_Laplace": (C_LAP, "Laplace"),
        "PCE": (C_PCE, "PCE"),
    }

    ax = axes[0]
    ax.axvspan(-1.8, 1.0, color="#EEF7FC", alpha=0.75, zorder=0)
    for m_key, (col, _) in meth_colors.items():
        for s_key, (mk, _) in sys_markers.items():
            row = sub[(sub["system"] == s_key) & (sub["method"] == m_key)]
            fs = float(row["false_safe_cont_pct"].iloc[0])
            md = float(row["mean_d"].iloc[0])
            ms = 7.2 if m_key == "BCSI" else 5.8
            z = 6 if m_key == "BCSI" else 4
            ax.plot(fs, md, marker=mk, ms=ms, mfc=col, mec="#111111", mew=0.65, ls="none", zorder=z)

    ax.annotate("BCSI & Oracle\n(0% false-safe,\nnear-oracle cost)", xy=(0.5, 0.34), xytext=(12.5, 0.48),
                fontsize=7.8, color=C_BCSI, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=C_BCSI, lw=1.0))
    ax.annotate("SIVIA (Blind)\n(0% fail, severe\ncooling waste)", xy=(1.2, 0.79), xytext=(15.5, 0.73),
                fontsize=7.7, color="#996300", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#996300", lw=1.0))
    ax.annotate("Adaptive MCMC\n(1.0\u20133.1% fail)", xy=(2.7, 0.31), xytext=(14.0, 0.25),
                fontsize=7.8, color=C_MCMC, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=C_MCMC, lw=0.95))
    ax.annotate("PCE & Laplace\n(50% missed\nrunaway)", xy=(48.8, 0.16), xytext=(28.0, 0.05),
                fontsize=7.7, color=C_PCE, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=C_PCE, lw=0.95))

    ax.set_xlim(-2.2, 54.5)
    ax.set_ylim(0.01, 0.92)
    ax.set_xlabel("False-safe / missed-instability rate (%)")
    ax.set_ylabel(r"Mean cooling action $\bar{d}$")
    ax.set_title("(a) Safety vs. Cooling-Cost Pareto Plane", fontweight="bold", pad=6)
    ax.grid(True, alpha=0.25, lw=0.6)

    ax = axes[1]
    for m_key in ("BCSI", "Adaptive_MCMC", "SIVIA_Blind", "Bayes_Laplace", "PCE"):
        col, _ = meth_colors[m_key]
        for s_key, (mk, _) in sys_markers.items():
            row = sub[(sub["system"] == s_key) & (sub["method"] == m_key)]
            rt = float(row["runtime_ms_mean"].iloc[0])
            oer_err = abs(float(row["oer_peak_mean"].iloc[0]) - 1.0)
            ms = 7.2 if m_key == "BCSI" else 5.8
            ax.plot(rt, oer_err, marker=mk, ms=ms, mfc=col, mec="#111111", mew=0.65, ls="none", zorder=5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.075, 36.0)
    ax.set_ylim(0.0015, 160.0)
    ax.add_patch(Rectangle((0.078, 0.0016), 0.21, 0.020, fc="#EEF7FC", ec=C_BCSI, ls="--", lw=0.9, zorder=1))
    ax.text(0.33, 0.0045, "BCSI Pareto corner\n(<1% OER err, 0.12 ms)", fontsize=7.8, color=C_BCSI, fontweight="bold")

    # Zero marker-text overlaps!
    ax.annotate("SIVIA (Blind)\n(40\u201362\u00d7 OER)", xy=(8.8, 52.0), xytext=(1.3, 35.0),
                fontsize=7.7, color="#996300", fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-|>", color="#996300", lw=0.95))
    ax.annotate("Adaptive MCMC\n(11\u201315 ms)", xy=(13.5, 0.36), xytext=(11.5, 0.06),
                fontsize=7.7, color=C_MCMC, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-|>", color=C_MCMC, lw=0.95))
    ax.text(0.85, 1.55, "PCE & Laplace\n(under-cover)", fontsize=7.6, color=C_PCE, ha="center", fontweight="bold")

    ax.set_xlabel("Online wall-clock runtime (ms / case)")
    ax.set_ylabel(r"Enclosure error $|\mathrm{OER} - 1|$")
    ax.set_title("(b) Enclosure Fidelity vs. Online Speed", fontweight="bold", pad=6)
    ax.grid(True, which="both", alpha=0.22, lw=0.55)

    meth_handles = [plt.Line2D([0], [0], marker="o", color="w", mfc=c, mec="#111111", ms=6.2, label=lbl)
                    for _, (c, lbl) in meth_colors.items()]
    fig.legend(handles=meth_handles, loc="upper center", bbox_to_anchor=(0.53, 0.985),
               ncol=6, frameon=True, framealpha=0.95, fontsize=8.0, columnspacing=1.0, handletextpad=0.3)

    save_and_verify(fig, "fig6.pdf")


# ===========================================================================
# FIGURE 7: Stress Tests (Non-Gaussian Noise, Closure Misspecification, Scaling)
# ===========================================================================
def build_fig7(df_noise: pd.DataFrame, df_miss: pd.DataFrame, df_dim: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.95))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.20, top=0.86, wspace=0.33)

    # Panel (a): Heavy-tailed noise stress — legend sits cleanly in top white band!
    ax = axes[0]
    dists = ["Bounded_3sigma", "Gaussian_Unbounded", "Laplace_VarMatched", "StudentT3_VarMatched"]
    d_labels = ["Bounded\n3$\\sigma$", "Gauss.\nUnbnd.", "Laplace\nHeavy", "Student\n$t_3$"]
    xd = np.arange(len(dists))
    bw = 0.24
    for i, (sk, slbl, col) in enumerate((
        ("Bratu_1D", "1D", C_BCSI),
        ("Bratu_2D", "2D", C_MCMC),
        ("LiIon_18650_Bi4", "18650", C_PCE),
    )):
        g = df_noise[df_noise["system"] == sk]
        vals = [float(g[g["noise_dist"] == d]["bcsi_cov_pct"].iloc[0]) for d in dists]
        ax.bar(xd + (i - 1) * bw, vals, width=bw * 0.9, color=col, edgecolor="#222222", lw=0.45, label=slbl)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_labels, fontsize=7.5)
    ax.set_ylim(90.0, 105.5)
    ax.set_ylabel("BCSI coverage (%)")
    ax.set_title("(a) Heavy-Tailed Noise Stress", fontweight="bold", pad=6)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.0,
              columnspacing=0.6, handlelength=1.1, borderpad=0.22)
    ax.grid(True, axis="y", alpha=0.25, lw=0.6)

    # Panel (b): Out-of-catalog closure misspecification — raised ylim so legend has zero overlap!
    ax = axes[1]
    gm = df_miss[df_miss["system"] == "LiIon_18650_Bi4"]
    m12 = gm[gm["eta_obs"] == 0.012].sort_values("kappa_star")
    m50 = gm[gm["eta_obs"] == 0.050].sort_values("kappa_star")

    ax.plot(m12["kappa_star"], m12["bcsi_fallback_pct"], "o-", color=C_BCSI, ms=4.3, lw=1.7,
            label=r"Fallback ($\eta=0.012$)")
    ax.plot(m50["kappa_star"], m50["bcsi_fallback_pct"], "s--", color=C_MCMC, ms=4.3, lw=1.7,
            label=r"Fallback ($\eta=0.050$)")
    ax.plot(m50["kappa_star"], m50["allbranch_pt_fs_pct"], "^-.", color=C_PCE, ms=4.3, lw=1.6,
            label="All-branch pt. fail")
    ax.plot(m50["kappa_star"], m50["bcsi_buf_fs_pct"], "D-", color="#111111", ms=3.5, lw=1.3,
            label="Buffered BCSI (0%)")
    ax.axvline(0.90, color="#666666", ls=":", lw=0.9)
    ax.axvline(1.10, color="#666666", ls=":", lw=0.9)
    ax.set_xlim(0.80, 1.20)
    ax.set_ylim(-4.0, 114.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel(r"True continuous closure $\kappa_*$")
    ax.set_ylabel("Rate (%)")
    ax.set_title(r"(b) Out-of-Catalog $\kappa_*$ (18650)", fontweight="bold", pad=6)
    ax.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.94, fontsize=6.7, borderpad=0.22)
    ax.grid(True, alpha=0.25, lw=0.6)

    # Panel (c): Honest Curse-of-Dimensionality Scaling — raised ylim so legend sits in empty space!
    ax = axes[2]
    dp = df_dim["d_p"].to_numpy()
    ax.semilogy(dp, df_dim["bcsi_tensor_pdes"], "s--", color=C_PCE, ms=4.8, lw=1.8, label="BCSI tensor grid")
    ax.semilogy(dp, df_dim["bcsi_factorized_pdes"], "o-", color=C_BCSI, ms=5.0, lw=1.9, label="BCSI factorized (Thm. 1)")
    ax.semilogy(dp, df_dim["pce_deg5_basis_terms"], "^-.", color=C_MCMC, ms=4.8, lw=1.7, label="Sparse PCE (deg 5)")
    ax.set_xticks(dp)
    ax.set_xticklabels([r"$d_p=1$", r"$d_p=2$", r"$d_p=3$", r"$d_p=4$"], fontsize=8.0)
    ax.set_ylim(3.0, 6.0e5)
    ax.set_xlabel("Uncertain parameter dimension")
    ax.set_ylabel("Offline PDE solves / terms")
    ax.set_title("(c) Dimensionality Scaling Limit", fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9, borderpad=0.22)
    ax.grid(True, which="both", alpha=0.22, lw=0.55)

    save_and_verify(fig, "fig7.pdf")


def main() -> None:
    print("=== Regenerating 7 Polished Native 7.16-in Publication Vector Figures ===")
    df_sum = pd.read_csv(RES_DIR / "master_benchmark_summary.csv")
    df_1d = pd.read_csv(RES_DIR / "bratu1d_bifurcation_curve.csv")
    df_2d = pd.read_csv(RES_DIR / "bratu2d_bifurcation_curve.csv")
    df_cyl = pd.read_csv(RES_DIR / "cyl18650_bifurcation_curves.csv")
    df_t6 = pd.read_csv(RES_DIR / "theorem6_fold_scaling.csv")
    df_h2 = pd.read_csv(RES_DIR / "theorem6_discretization_h2.csv")
    df_noise = pd.read_csv(RES_DIR / "stress_nongaussian_noise.csv")
    df_miss = pd.read_csv(RES_DIR / "stress_misspecified_closure.csv")
    df_dim = pd.read_csv(RES_DIR / "dimensionality_scaling.csv")
    master_json = json.loads((RES_DIR / "q1_master_summary.json").read_text(encoding="utf-8"))

    build_fig1(df_cyl)
    build_fig2(df_1d, df_2d, df_cyl)
    build_fig3(df_t6, df_h2, master_json)
    build_fig4(df_sum)
    build_fig5(df_sum)
    build_fig6(df_sum)
    build_fig7(df_noise, df_miss, df_dim)
    print("=== All 7 polished figures generated and verified (imgs=0, width=7.16 in) ===")


if __name__ == "__main__":
    main()
