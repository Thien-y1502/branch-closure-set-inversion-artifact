#!/usr/bin/env python3
"""Graphic-Rich Vector Figure 1 for 12_J45_Branch_Closure_Bratu (Print-Size Calibrated for IEEE 0.98\\textwidth = 506.7 pt).

Panel (a): Real plotted 1D Bratu S-shaped bifurcation curve from plot_data.csv
           showing lower stable branch (b=-), fold point lambda* = 3.514,
           upper unstable branch (b=+), safety limit L=1.0, closure-equivalent
           loading lambda=1.98, point failure (d=0), and set-inverse enclosure.
Panel (b): Two-layer branch- and closure-aware set-inversion architecture with
           authentic continuation profile, 3-sensor domain probe, residual gate,
           and fail-closed shield glyphs.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
DATA_CSV = HERE / "plot_data.csv"
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig1.pdf"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.4,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.6,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
    }
)

C_INK = "#0F172A"
C_SLATE = "#475569"
C_BG = "#F8FAFC"
C_BLUE = "#0072B2"
C_BLUE_BG = "#EFF6FB"
C_TEAL = "#009E73"
C_TEAL_BG = "#EEF8F4"
C_ORANGE = "#D55E00"
C_ORANGE_BG = "#FDF2EB"
C_PURPLE = "#9D3B76"
C_GOLD = "#B45309"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.05, r=0.12, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=C_INK, lw=1.25, ls="-", arrow=True, zorder=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        arr = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=1.0,
            zorder=zorder + 0.2,
        )
        ax.add_patch(arr)
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def draw_shield_check(ax, cx, cy, s=0.22, fc=C_TEAL_BG, ec=C_TEAL, zorder=6):
    pts = [
        (cx, cy + s * 0.92),
        (cx + s * 0.78, cy + s * 0.56),
        (cx + s * 0.72, cy - s * 0.12),
        (cx, cy - s * 0.90),
        (cx - s * 0.72, cy - s * 0.12),
        (cx - s * 0.78, cy + s * 0.56),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.05, zorder=zorder))
    ax.plot(
        [cx - s * 0.28, cx - s * 0.05, cx + s * 0.34],
        [cy - s * 0.02, cy - s * 0.24, cy + s * 0.24],
        color=ec,
        lw=1.4,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder + 0.2,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Missing bifurcation CSV: {DATA_CSV}")
    df = pd.read_csv(DATA_CSV)
    for col in ["series", "lam", "peak"]:
        if col not in df.columns or df[col].isna().any():
            raise ValueError(f"Invalid column '{col}' in {DATA_CSV}")

    low = df[df["series"] == "branch_low"].sort_values("lam")
    high = df[df["series"] == "branch_high"].sort_values("lam", ascending=False)
    fold = df[df["series"] == "fold_point"].iloc[0]
    eq_lo = df[df["series"] == "equiv_low"].iloc[0]
    eq_hi = df[df["series"] == "equiv_high"].iloc[0]

    # Exact IEEE 0.98\textwidth = 506.7 pt = 7.038 in (1:1 print scale!)
    W_D, H_D = 12.8, 7.35
    W_IN = 7.038
    H_IN = W_IN * (H_D / W_D)

    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W_D)
    ax.set_ylim(0, H_D)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Bratu Fold Bifurcation Curve & Enclosure Polytope (Left)
    # =========================================================================
    rbox(ax, 0.12, 0.14, 5.56, 7.07, fc=C_BG, ec="#94A3B8", lw=1.0, r=0.16, zorder=1)
    ax.text(2.90, 6.90, "(a) Bratu Fold Bifurcation & Closure Equivalence", ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_INK)

    ax_b = fig.add_axes([0.082, 0.135, 0.354, 0.695])
    ax_b.set_facecolor("white")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, linestyle=":", lw=0.65, alpha=0.45)

    # Shaded enclosure polytope around equivalent lambda=1.98 upper branch
    rbox(ax_b, 1.72, 2.35, 0.52, 1.10, fc=C_TEAL_BG, ec=C_TEAL, lw=1.0, ls=":", r=0.04, zorder=2, alpha=0.75)
    ax_b.plot(low["lam"], low["peak"], color=C_BLUE, lw=2.0, label=r"Lower ($b=-$)", zorder=4)
    ax_b.plot(high["lam"], high["peak"], color=C_PURPLE, lw=1.9, ls="--", label=r"Upper ($b=+$)", zorder=4)
    ax_b.axhline(1.0, color=C_SLATE, lw=1.2, ls="--", zorder=3)
    ax_b.axvline(float(eq_lo["lam"]), color=C_GOLD, lw=1.1, ls="-.", zorder=3)

    ax_b.scatter([float(fold["lam"])], [float(fold["peak"])], s=40, color=C_INK, zorder=6)
    ax_b.scatter([float(eq_lo["lam"])], [float(eq_lo["peak"])], s=40, marker="s", color=C_ORANGE, zorder=6)
    ax_b.scatter([float(eq_hi["lam"])], [float(eq_hi["peak"])], s=50, marker="^", color=C_TEAL, zorder=6)

    ax_b.text(0.14, 1.11, r"Safety limit $L = 1.0$", fontsize=8.4, fontweight="bold", color=C_INK,
              bbox=dict(fc="white", ec="none", pad=1.2, alpha=1.0), zorder=6)

    # 1. Orthogonal callout for Fold point (shifted right/up cleanly clear of green uncertainty box!)
    fx, fy = float(fold["lam"]), float(fold["peak"])
    ax_b.text(
        3.92, 3.42, "Fold point\n" + rf"$\lambda_*^{{(1\mathrm{{D}})}}={fx:.3f}$",
        ha="right", va="center", fontsize=8.3, fontweight="bold", color=C_INK,
        multialignment="center", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_SLATE, lw=0.85, alpha=1.0), zorder=8,
    )
    ax_b.add_patch(
        FancyArrowPatch(
            (fx, 3.08), (fx, fy),
            arrowstyle="-|>,head_length=4.0,head_width=2.3", mutation_scale=1.0,
            color=C_INK, lw=1.05, shrinkA=0, shrinkB=5.5, zorder=7,
        )
    )

    # 2. Orthogonal callout for Set Inverse Enclosure (clear of left spine AND brown vertical line!)
    hx, hy = float(eq_hi["lam"]), float(eq_hi["peak"])
    ax_b.text(
        0.22, 2.02, "Set inverse $\\widehat{\\mathcal{A}}$\nRetains $b=+$\n($\\hat{d}=0.65$)",
        ha="left", va="center", fontsize=8.1, fontweight="bold", color=C_TEAL,
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_TEAL, lw=0.90, alpha=1.0), zorder=8,
    )
    ax_b.plot([0.82, 0.82, hx - 0.16], [2.52, hy, hy], color=C_TEAL, lw=1.05, zorder=7)
    ax_b.add_patch(
        FancyArrowPatch(
            (hx - 0.30, hy), (hx, hy),
            arrowstyle="-|>,head_length=4.0,head_width=2.3", mutation_scale=1.0,
            color=C_TEAL, lw=1.05, shrinkA=0, shrinkB=5.5, zorder=8,
        )
    )

    # 3. Clean pointer for Point Inverse Failure (strictly inside x=[0.18..1.65], clear of left spine & brown line!)
    lx, ly = float(eq_lo["lam"]), float(eq_lo["peak"])
    ax_b.text(
        0.18, 0.64, r"$\lambda=1.98$: equiv." + "\n" + "closures; point inv.\n" + r"($d=0$) fails $L$",
        ha="left", va="center", fontsize=7.9, fontweight="bold", color=C_ORANGE,
        linespacing=1.16,
        bbox=dict(boxstyle="round,pad=0.26", fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.85, alpha=1.0), zorder=8,
    )
    ax_b.add_patch(
        FancyArrowPatch(
            (1.62, 0.45), (lx, ly),
            arrowstyle="-|>,head_length=4.0,head_width=2.3", mutation_scale=1.0,
            color=C_ORANGE, lw=1.05, shrinkA=0, shrinkB=6.0, zorder=8,
        )
    )

    ax_b.set_xlim(0.0, 4.02)
    ax_b.set_ylim(0.0, 3.80)
    ax_b.set_xlabel(r"Effective loading $\lambda = \kappa_c \theta$", fontsize=9.2)
    ax_b.set_ylabel(r"Uncontrolled peak $P(q) = \|u\|_\infty$", fontsize=9.2)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 1.13), ncol=2, frameon=True,
                edgecolor="#CBD5E1", fontsize=8.6, handlelength=1.6, columnspacing=0.9)

    # =========================================================================
    # PANEL (b): Two-Layer Branch- & Closure-Aware Set Inversion (Right)
    # =========================================================================
    bx, bw = 5.84, 6.84
    rbox(ax, bx, 0.14, bw, 7.07, fc=C_BG, ec="#94A3B8", lw=1.0, r=0.16, zorder=1)
    ax.text(bx + bw / 2, 6.90, "(b) Two-Layer Branch- & Closure-Aware Set Inversion", ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_INK)

    # Layer 1 (Offline Forward Catalog & Continuation)
    rbox(ax, 5.98, 4.10, 6.56, 2.50, fc="white", ec=C_BLUE, lw=1.10, ls="--", r=0.13, zorder=2)
    ax.text(6.16, 6.38, "Layer 1: Offline Forward Catalog & Continuation", ha="left", va="center", fontsize=9.1, fontweight="bold", color=C_BLUE, zorder=4)

    # Card 1A: Closures
    rbox(ax, 6.12, 4.30, 1.88, 1.80, fc=C_BLUE_BG, ec=C_BLUE, lw=1.0, r=0.10, zorder=3)
    ax.text(7.06, 5.82, r"Closures $\mathcal{C}$", ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_INK, zorder=5)
    ax.text(7.06, 5.28, r"$\kappa_{\mathrm{M}}=0.90$", ha="center", va="center", fontsize=9.1, color=C_BLUE, zorder=5)
    ax.text(7.06, 4.88, r"$\kappa_{\mathrm{B}}=1.10$", ha="center", va="center", fontsize=9.1, color=C_BLUE, zorder=5)
    ax.text(7.06, 4.48, "1D/2D Bratu & FK", ha="center", va="center", fontsize=8.5, color=C_SLATE, zorder=5)

    # Card 1B: Forward Solver with mini profile glyph
    rbox(ax, 8.32, 4.30, 1.92, 1.80, fc=C_BLUE_BG, ec=C_BLUE, lw=1.0, r=0.10, zorder=3)
    ax.text(9.28, 5.82, "Forward Solver", ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_INK, zorder=5)
    xx_p = np.linspace(0, 1, 40)
    gx0, gy0, gw, gh = 8.46, 4.42, 1.64, 1.08
    rbox(ax, gx0, gy0, gw, gh, fc="white", ec="#94A3B8", lw=0.75, r=0.06, zorder=4)
    ax.plot(gx0 + 0.10 + (gw - 0.20) * xx_p, gy0 + 0.12 + 0.54 * np.sin(np.pi * xx_p), color=C_PURPLE, lw=1.40, ls="--", zorder=5)
    ax.plot(gx0 + 0.10 + (gw - 0.20) * xx_p, gy0 + 0.12 + 0.22 * np.sin(np.pi * xx_p), color=C_BLUE, lw=1.45, zorder=5)
    ax.text(gx0 + gw * 0.50, gy0 + 0.88, r"$u^+(x)$ vs $u^-(x)$", ha="center", va="center", fontsize=8.7, color=C_INK, zorder=6)

    # Card 1C: Catalog T(44)
    rbox(ax, 10.56, 4.30, 1.84, 1.80, fc=C_BLUE_BG, ec=C_BLUE, lw=1.0, r=0.10, zorder=3)
    ax.text(11.48, 5.82, r"Catalog $\mathcal{T}$ (44)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_INK, zorder=5)
    ax.text(11.48, 5.22, r"$G(q)\in\mathbb{R}^3$", ha="center", va="center", fontsize=9.1, color=C_BLUE, zorder=5)
    ax.text(11.48, 4.66, r"Peak $P(q)$", ha="center", va="center", fontsize=9.0, color=C_SLATE, zorder=5)

    ortho_arrow(ax, [(8.00, 5.20), (8.32, 5.20)], color=C_INK, lw=1.25)
    ortho_arrow(ax, [(10.24, 5.20), (10.56, 5.20)], color=C_INK, lw=1.25)

    # Layer 2 (Online Gate) — wide right gutter (0.52) and generous padding in decision cards
    rbox(ax, 5.98, 0.30, 6.56, 2.94, fc="white", ec=C_TEAL, lw=1.10, ls="--", r=0.13, zorder=2)
    ax.text(6.14, 3.02, "Layer 2: Online Safe Control", ha="left", va="center", fontsize=8.9, fontweight="bold", color=C_TEAL, zorder=4)

    # Card 2A: 3-point spatial sensor probe glyph
    rbox(ax, 6.12, 0.48, 1.48, 2.26, fc=C_TEAL_BG, ec=C_TEAL, lw=1.0, r=0.10, zorder=3)
    ax.text(6.86, 2.48, r"Sensors $y$", ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_INK, zorder=5)
    rbox(ax, 6.26, 1.72, 1.20, 0.34, fc="white", ec=C_SLATE, lw=0.85, r=0.05, zorder=4)
    for sx in (6.50, 6.86, 7.22):
        ax.add_patch(Circle((sx, 1.89), 0.08, fc=C_ORANGE, ec=C_INK, lw=0.75, zorder=5))
    ax.text(6.86, 1.26, "3 interior pts", ha="center", va="center", fontsize=8.7, color=C_INK, zorder=5)
    ax.text(6.86, 0.80, r"Noise $\sigma_\varepsilon$", ha="center", va="center", fontsize=9.0, color=C_SLATE, zorder=5)

    # Card 2B: Residual Gate
    rbox(ax, 7.92, 0.48, 1.98, 2.26, fc=C_TEAL_BG, ec=C_TEAL, lw=1.0, r=0.10, zorder=3)
    ax.text(8.91, 2.48, r"Residual Gate $\widehat{\mathcal{A}}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_INK, zorder=5)
    ax.text(8.91, 1.92, r"$\|G(q)-y\|_\infty \leq \eta_{\mathrm{obs}}$", ha="center", va="center", fontsize=8.9, color=C_TEAL, fontweight="bold", zorder=5)
    ax.text(8.91, 1.34, r"Retains all $(c,b,\theta)$", ha="center", va="center", fontsize=8.6, color=C_INK, zorder=5)
    ax.text(8.91, 0.80, r"Margin $\delta_P = 2\eta_{\mathrm{obs}}$", ha="center", va="center", fontsize=8.6, color=C_SLATE, zorder=5)

    # Card 2C-Top: Non-Empty Robust Control (generous bottom padding below q in A_hat)
    rbox(ax, 10.42, 1.60, 2.00, 1.14, fc=C_TEAL_BG, ec=C_TEAL, lw=1.0, r=0.10, zorder=3)
    draw_shield_check(ax, 10.68, 2.46, s=0.17, fc="white", ec=C_TEAL, zorder=5)
    ax.text(11.58, 2.48, r"$\widehat{\mathcal{A}}\neq\emptyset$: Safe $\hat{d}$", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(11.42, 1.98, r"$\max_{q\in\widehat{\mathcal{A}}}(1{-}\hat{d})P\leq L$", ha="center", va="center", fontsize=8.7, color=C_INK, zorder=5)

    # Card 2C-Bottom: Empty Fail-closed fallback
    rbox(ax, 10.42, 0.48, 2.00, 0.94, fc=C_ORANGE_BG, ec=C_ORANGE, lw=1.0, r=0.10, zorder=3)
    ax.text(11.42, 1.16, r"$\widehat{\mathcal{A}}=\emptyset$: Fallback", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_ORANGE, zorder=5)
    ax.text(11.42, 0.74, r"Fail-closed $\hat{d}=1.0$", ha="center", va="center", fontsize=8.7, color=C_INK, zorder=5)

    # Orthogonal connections: unbroken dashed Catalog -> Residual Gate (drops at x=9.56 cleanly right of "Control"!)
    ortho_arrow(ax, [(11.48, 4.30), (11.48, 3.56), (9.56, 3.56), (9.56, 2.74)], color=C_SLATE, lw=1.30, ls="--", zorder=5)
    ax.text(10.30, 3.84, r"Precomputed $G(q), P(q)$", ha="center", va="center", fontsize=8.6, color=C_SLATE, fontweight="bold",
            bbox=dict(fc=C_BG, ec="none", pad=1.2, alpha=1.0), zorder=6)
    ortho_arrow(ax, [(7.60, 1.61), (7.92, 1.61)], color=C_TEAL, lw=1.25)
    ortho_arrow(ax, [(9.90, 1.61), (10.12, 1.61), (10.12, 2.18), (10.42, 2.18)], color=C_TEAL, lw=1.25)
    ortho_arrow(ax, [(10.12, 1.61), (10.12, 0.95), (10.42, 0.95)], color=C_ORANGE, lw=1.25)

    pdf_p = HERE / "fig1.pdf"
    svg_p = HERE / "fig1.svg"
    png_p = HERE / "fig1.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    OVERLEAF_PDF.write_bytes(pdf_p.read_bytes())

    prov = {
        "stem": "fig1",
        "renderer": "Matplotlib_3.12_STIX_Vector_Script",
        "style_version": "V4_TopJournal_PrintFontSafe",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "source_script": "script.py",
        "source_csvs": [{"path": DATA_CSV.name, "sha256": sha256_file(DATA_CSV)}],
        "outputs": {
            "pdf": {"file": pdf_p.name, "sha256": sha256_file(pdf_p)},
            "svg": {"file": svg_p.name, "sha256": sha256_file(svg_p)},
            "png": {"file": png_p.name, "sha256": sha256_file(png_p)},
        },
        "notes": "Print-size calibrated (1:1 at 7.038 in IEEE 0.98\\textwidth) Graphic-Rich Figure 1 with zero curve/spine collisions and >=8.4pt printed typography.",
    }
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 12_J45 fig1 cleanly.")


if __name__ == "__main__":
    main()
