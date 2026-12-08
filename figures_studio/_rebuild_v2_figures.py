#!/usr/bin/env python3
"""Rebuild all V2 figures (fig1 TikZ + fig2..fig6 Matplotlib STIX) for 12_J45_Branch_Closure_Bratu."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STUDIO_V2 = Path(r"<LOCAL_WORKSPACE_REDACTED>")
PAPER = Path(r"<LOCAL_WORKSPACE_REDACTED>")
RES_DIR = PAPER / "experiments" / "results"
FS_DIR = PAPER / "figures_studio"
OV_DIR = PAPER / "overleaf_package"


def build_fig1_tikz() -> None:
    fdir = FS_DIR / "fig1"
    df = pd.read_csv(fdir / "plot_data.csv")
    low = df[df["series"] == "branch_low"].sort_values("lam")
    high = df[(df["series"] == "branch_high") & (df["peak"] <= 3.18)].sort_values("lam")

    # Map lam in [0.3, 3.75] -> X in [0, 5.865] cm; peak in [0, 3.35] -> Y in [0, 4.69] cm
    def mx(lam: float) -> float:
        return (lam - 0.30) * 1.70

    def my(pk: float) -> float:
        return pk * 1.40

    low_pts = " ".join(f"({mx(r.lam):.3f},{my(r.peak):.3f})" for r in low.itertuples())
    high_pts = " ".join(f"({mx(r.lam):.3f},{my(r.peak):.3f})" for r in high.itertuples())

    fold = df[df["series"] == "fold_point"].iloc[0]
    eq_l = df[df["series"] == "equiv_low"].iloc[0]
    eq_h = df[df["series"] == "equiv_high"].iloc[0]

    fx, fy = mx(float(fold["lam"])), my(float(fold["peak"]))
    elx, ely = mx(float(eq_l["lam"])), my(float(eq_l["peak"]))
    ehx, ehy = mx(float(eq_h["lam"])), my(float(eq_h["peak"]))
    lx_max = mx(3.75)
    ly_max = my(3.35)
    ly_lim = my(1.00)

    tikz = rf"""\documentclass[border=6pt]{{standalone}}
\usepackage[T1]{{fontenc}}
\usepackage{{mathptmx}}
\usepackage{{amsmath,amssymb}}
\usepackage{{xcolor}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta, positioning, calc, fit, backgrounds}}

\definecolor{{oiBlue}}{{HTML}}{{0072B2}}
\definecolor{{oiBlueBg}}{{HTML}}{{EFF6FB}}
\definecolor{{oiGreen}}{{HTML}}{{009E73}}
\definecolor{{oiGreenBg}}{{HTML}}{{EEF8F4}}
\definecolor{{oiOrange}}{{HTML}}{{D55E00}}
\definecolor{{oiOrangeBg}}{{HTML}}{{FDF2EB}}
\definecolor{{oiPurple}}{{HTML}}{{CC79A7}}
\definecolor{{oiPurpleBg}}{{HTML}}{{FAF1F6}}
\definecolor{{oiGold}}{{HTML}}{{B87D00}}
\definecolor{{oiGoldBg}}{{HTML}}{{FDF8EA}}
\definecolor{{oiSlate}}{{HTML}}{{2C3E50}}
\definecolor{{oiSlateBg}}{{HTML}}{{F4F6F8}}

\newcommand{{\btitle}}[1]{{{{\rmfamily\fontsize{{9.6}}{{11.2}}\selectfont\bfseries #1}}}}

\begin{{document}}
\begin{{tikzpicture}}[
  font=\rmfamily\fontsize{{9.5}}{{11.2}}\selectfont,
  >=Stealth,
  line cap=round,
  line join=round,
  oarr/.style={{->, line width=1.15pt, rounded corners=3pt}},
  lblpill/.style={{
    font=\rmfamily\fontsize{{8.8}}{{10.2}}\selectfont\bfseries,
    fill=white, inner sep=2.5pt, rounded corners=1.5pt, align=center
  }},
  box/.style={{
    draw=#1, fill=#1Bg, line width=1.05pt, rounded corners=3.5pt,
    inner sep=5.5pt, align=center
  }},
  hdr/.style={{
    font=\rmfamily\fontsize{{10.0}}{{11.8}}\selectfont\bfseries, anchor=west
  }},
  layerframe/.style={{
    draw=#1, fill=#1Bg!38!white, line width=1.10pt, dashed, rounded corners=5pt,
    inner sep=9pt
  }}
]

% =====================================================================
% PANEL (a): FOLD BIFURCATION & CLOSURE EQUIVALENCE (Left)
% =====================================================================
\begin{{scope}}[shift={{(0,0)}}]
  \draw[oiSlate!18, line width=0.5pt] (0,0) grid[xstep=1.70, ystep=1.40] ({lx_max:.3f},{ly_max:.3f});
  \draw[->, oiSlate, line width=1.0pt] (0,0) -- ({lx_max+0.18:.3f},0);
  \node[font=\rmfamily\fontsize{{9.5}}{{11}}\selectfont] at ({lx_max*0.5:.3f}, -0.68) {{Effective loading $\lambda = \kappa_c\theta$}};
  \draw[->, oiSlate, line width=1.0pt] (0,0) -- (0,{ly_max+0.18:.3f});
  \node[rotate=90, font=\rmfamily\fontsize{{9.5}}{{11}}\selectfont, anchor=south] at (-0.72,{ly_max*0.5:.3f}) {{Uncontrolled peak $P(q)$}};

  % Ticks
  \foreach \lv/\xt in {{0.5/0.340, 1.0/1.190, 1.5/2.040, 2.0/2.890, 2.5/3.740, 3.0/4.590, 3.5/5.440}} {{
    \draw[oiSlate, line width=0.7pt] (\xt,0) -- (\xt,-0.08) node[below, font=\rmfamily\fontsize{{8.8}}{{10}}\selectfont] {{\lv}};
  }}
  \foreach \pv/\yt in {{0/0.000, 1/1.400, 2/2.800, 3/4.200}} {{
    \draw[oiSlate, line width=0.7pt] (0,\yt) -- (-0.08,\yt) node[left, font=\rmfamily\fontsize{{8.8}}{{10}}\selectfont] {{\pv}};
  }}

  % Safety limit L = 1.0 & equiv loading line
  \draw[oiSlate, dotted, line width=1.15pt] (0,{ly_lim:.3f}) -- ({lx_max:.3f},{ly_lim:.3f});
  \node[lblpill, text=oiSlate, anchor=south west] at (0.10,{ly_lim+0.06:.3f}) {{Safety limit $L=1.0$}};
  \draw[oiGold, dash dot, line width=1.0pt] ({elx:.3f},0) -- ({elx:.3f},{ly_max:.3f});

  % Analytical Bratu curves
  \draw[oiBlue, line width=1.85pt] plot[smooth] coordinates {{{low_pts}}};
  \draw[oiPurple, dashed, line width=1.85pt] plot[smooth] coordinates {{{high_pts}}};

  % Key markers
  \fill[black] ({fx:.3f},{fy:.3f}) circle (2.7pt);
  \fill[oiOrange] ({elx-0.08:.3f},{ely-0.08:.3f}) rectangle ({elx+0.08:.3f},{ely+0.08:.3f});
  \fill[oiGreen] ({ehx:.3f},{ehy+0.11:.3f}) -- ({ehx-0.09:.3f},{ehy-0.07:.3f}) -- ({ehx+0.09:.3f},{ehy-0.07:.3f}) -- cycle;

  % Orthogonal callouts strictly placed in open areas (ZERO overlap!)
  \node[box=oiGreen, text width=2.85cm, inner sep=4pt, font=\rmfamily\fontsize{{8.8}}{{10.2}}\selectfont, anchor=west] (setcall) at (0.12, {my(2.28):.3f}) {{
    \textcolor{{oiGreen}}{{\textbf{{Set inverse $\widehat{{\mathcal{{A}}}}$}}}}\\
    $\hat{{d}}=0.65 \Rightarrow (1-\hat{{d}})P \le 1.0$
  }};
  % Orthogonal |- from setcall.north into marker on upper branch
  \draw[oarr, oiGreen] (setcall.north) |- ({ehx-0.14:.3f},{ehy:.3f});

  \node[box=oiOrange, text width=2.72cm, inner sep=3.5pt, font=\rmfamily\fontsize{{8.6}}{{10.0}}\selectfont, anchor=east] (ptcall) at ({elx-0.22:.3f}, {my(0.45):.3f}) {{
    $\lambda=1.98=\kappa_{{\mathrm{{M}}}}(2.2)=\kappa_{{\mathrm{{B}}}}(1.8)$\\
    \textcolor{{oiOrange}}{{\textbf{{Point ($d=0$) fails $L$}}}}
  }};
  \draw[oarr, oiOrange] (ptcall.east) -- ({elx-0.11:.3f},{ely:.3f});

  % Place Fold callout strictly left of fx so -| arrow enters cleanly from the right!
  \node[lblpill, text=oiSlate, draw=oiSlate!55, line width=0.6pt, anchor=east] (foldcall) at ({fx-0.38:.3f},{my(0.62):.3f}) {{
    Fold $\lambda_*^{{(1\mathrm{{D}})}}=3.514$
  }};
  \draw[oarr, oiSlate] (foldcall.east) -| ({fx:.3f},{fy-0.11:.3f});

  % Compact legend top-right strictly clear of upper branch
  \node[draw=oiSlate!40, fill=white, rounded corners=2.5pt, inner sep=3.5pt, anchor=north east, align=left, font=\rmfamily\fontsize{{8.8}}{{10.2}}\selectfont] at ({lx_max-0.04:.3f},{ly_max-0.02:.3f}) {{
    \textcolor{{oiBlue}}{{\rule[2pt]{{10pt}}{{1.6pt}}}} Lower ($b=-$)\\
    \textcolor{{oiPurple}}{{\rule[2pt]{{4pt}}{{1.6pt}}\,\rule[2pt]{{4pt}}{{1.6pt}}}} Upper ($b=+$)
  }};

  \node[hdr, text=oiSlate] (Atitle) at (-0.62, {ly_max+0.48:.3f})
    {{(a) Bratu Fold Bifurcation \& Closure Equivalence}};
  \coordinate (PA_SW) at (-0.95,-0.82);
  \coordinate (PA_NE) at ({lx_max+0.26:.3f},{ly_max+0.55:.3f});
  \begin{{scope}}[on background layer]
    \node[layerframe=oiSlate, draw=oiSlate!45, fill=oiSlateBg!22!white, fit=(Atitle)(PA_SW)(PA_NE)] (PanelA) {{}};
  \end{{scope}}
\end{{scope}}

% =====================================================================
% PANEL (b): TWO-LAYER BRANCH- & CLOSURE-AWARE SET INVERSION (Right)
% =====================================================================
\coordinate (Bleft) at ($(PanelA.east) + (0.60cm, 0)$);

% Layer 1 (Top): shifted cleanly below Btitle (-1.42cm from PanelA.north!)
\node[box=oiBlue, text width=2.95cm, minimum height=1.42cm, anchor=north west] (clos)
  at ($(Bleft |- PanelA.north) + (0.28cm, -1.42cm)$) {{
  \btitle{{Closures $\mathcal{{C}}$}}\\[3pt]
  $\kappa_{{\mathrm{{M}}}}=0.90$, $\kappa_{{\mathrm{{B}}}}=1.10$\\
  Bratu 1D/2D \& FK
}};

\node[box=oiBlue, text width=3.20cm, minimum height=1.42cm, right=0.45cm of clos] (cont) {{
  \btitle{{Forward Solver}}\\[3pt]
  1D exact, 2D FD, FK\\
  $b \in \{{-,+\}},\ \theta \in \Theta_h$
}};

\node[box=oiBlue, text width=3.05cm, minimum height=1.42cm, right=0.45cm of cont] (cat) {{
  \btitle{{Catalog $\mathcal{{T}}$ ($44$)}}\\[3pt]
  Sensors $G(q) \in \mathbb{{R}}^3$\\
  Peak field $P(q)$
}};

\draw[oarr, oiBlue] (clos.east) -- (cont.west);
\draw[oarr, oiBlue] (cont.east) -- (cat.west);

\node[hdr, text=oiBlue] (L1title) at ($(clos.north west) + (0, 0.36cm)$)
  {{Layer 1: Offline Forward Catalog \& Continuation}};
\begin{{scope}}[on background layer]
  \node[layerframe=oiBlue, fit=(L1title)(clos)(cont)(cat)] (L1box) {{}};
\end{{scope}}

% Layer 2 (Bottom): plenty of vertical separation & zero overlap with emp box!
\coordinate (L2topY) at ($(L1box.south) + (0, -0.78cm)$);

\node[box=oiGreen, text width=2.45cm, minimum height=1.60cm, anchor=north west] (sens)
  at ($(clos.west |- L2topY) + (0, -0.45cm)$) {{
  \btitle{{Sensors $y$}}\\[3pt]
  $3$ interior pts\\
  Noise std $\sigma_\varepsilon$
}};

\node[box=oiGreen, text width=3.15cm, minimum height=1.60cm, right=0.42cm of sens] (gate) {{
  \btitle{{Residual Gate $\widehat{{\mathcal{{A}}}}$}}\\[3pt]
  $\|G(q)-y\|_\infty \le \eta_{{\mathrm{{obs}}}}$\\
  Retains all $(c,b,\theta)$
}};

\node[box=oiGreen, text width=3.55cm, minimum height=0.86cm, anchor=north west] (nonemp)
  at ($(gate.east |- gate.north) + (0.56cm, 0.14cm)$) {{
  \btitle{{Non-Empty: Robust $\hat{{d}}$}}\\[1.5pt]
  $\max_{{\widehat{{\mathcal{{A}}}}}}(1-d)(P+\delta_P)\le L$
}};

\node[box=oiOrange, text width=3.55cm, minimum height=0.86cm, below=0.28cm of nonemp] (emp) {{
  \btitle{{Empty ($\widehat{{\mathcal{{A}}}}=\varnothing$): Fallback}}\\[1.5pt]
  Fail-closed $\hat{{d}} = 1.0$
}};

\draw[oarr, oiGreen] (sens.east) -- (gate.west);

\coordinate (forkX) at ($(gate.east) + (0.28cm, 0)$);
\draw[line width=1.15pt, oiSlate] (gate.east) -- (forkX);
\draw[oarr, oiGreen]  (forkX) |- (nonemp.west);
\draw[oarr, oiOrange] (forkX) |- (emp.west);

\node[hdr, text=oiGreen] (L2title) at ($(sens.north west) + (0, 0.36cm)$)
  {{Layer 2: Online Gate}};

% Place latent note strictly under sens + gate (left of forkX) so it NEVER touches emp!
\node[font=\rmfamily\fontsize{{8.8}}{{10.2}}\selectfont, text=oiSlate, anchor=north west, align=left] (latentnote)
  at ($(sens.south west) + (0, -0.22cm)$)
  {{Latent $(c_*,b_*,\theta_*)$ hidden online;\\optional peak margin $\delta_P = 2\eta_{{\mathrm{{obs}}}}$}};

\begin{{scope}}[on background layer]
  \node[layerframe=oiGreen, fit=(L2title)(sens)(gate)(nonemp)(emp)(latentnote)] (L2box) {{}};
\end{{scope}}

% STRICT ORTHOGONAL CROSS-LAYER CONNECTOR
\coordinate (midGapY) at ($(L1box.south)!0.50!(L2box.north)$);
\draw[oarr, oiSlate, dashed, line width=1.20pt]
  (cat.south) -- (cat.south |- midGapY) -| (gate.north);
\node[lblpill, text=oiSlate, draw=oiSlate!60, line width=0.6pt]
  at ($(cat.south |- midGapY)!0.50!(gate.north |- midGapY)$) {{Frozen catalog $G(q),\,P(q)$}};

\node[hdr, text=oiSlate] (Btitle) at (Bleft |- Atitle.base)
  {{(b) Two-Layer Branch- \& Closure-Aware Set Inversion}};
\begin{{scope}}[on background layer]
  \node[layerframe=oiSlate, draw=oiSlate!45, fill=oiSlateBg!16!white, fit=(Btitle)(L1box)(L2box)] (PanelB) {{}};
\end{{scope}}

\end{{tikzpicture}}
\end{{document}}
"""
    tex_path = fdir / "fig1.tikz.tex"
    tex_path.write_text(tikz, encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(STUDIO_V2 / "compile_tikz.py"),
            str(tex_path),
            str(fdir),
            "fig1",
            "--overleaf-pdf",
            str(OV_DIR / "fig1.pdf"),
            "--dpi",
            "600",
        ],
        check=True,
    )


def write_and_run_mpl(fig_num: int, script_code: str) -> None:
    fdir = FS_DIR / f"fig{fig_num}"
    sp = fdir / "script.py"
    sp.write_text(script_code, encoding="utf-8")
    subprocess.run([sys.executable, str(sp)], check=True)


def build_fig2_script() -> None:
    code = r'''"""Generate Figure 2: 1D Bratu, 2D Bratu, and Frank-Kamenetskii Fold Geometry."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
import q1_figure_kit as qk

qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = HERE / "plot_data.csv"
df = pd.read_csv(DATA)

fig, axs = plt.subplots(1, 3, figsize=(7.16, 3.05), constrained_layout=True)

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
axs[0].set_xlabel(r"Normalized loading $\lambda / \lambda_*$")
axs[0].set_ylabel(r"Uncontrolled peak $P$")
axs[0].set_title("(a) 1D, 2D & FK Fold Curves")
qk.style_axes(axs[0])
axs[0].legend(loc="upper left", ncol=2, fontsize=8.8, columnspacing=0.55, handlelength=1.3, borderpad=0.22)

pb = df[df["panel"] == "b"]
for lbl, ser, col, ls in specs:
    g = pb[pb["series"] == ser]
    axs[1].plot(g["x"], g["y"], color=col, ls=ls, lw=1.70, label=lbl)
axs[1].set_yscale("log")
axs[1].set_xlim(0.45, 1.02)
axs[1].set_ylim(0.08, 95.0)
axs[1].set_xlabel(r"Normalized loading $\lambda / \lambda_*$")
axs[1].set_ylabel(r"Sensitivity $|dP / d\lambda|$")
axs[1].set_title("(b) Fold Sensitivity Blowup")
qk.style_axes(axs[1])
axs[1].legend(loc="upper left", ncol=2, fontsize=8.8, columnspacing=0.55, handlelength=1.3, borderpad=0.22)

pc = df[df["panel"] == "c"]
low_p = pc[pc["series"] == "2d_prof_low"].sort_values("x")
high_p = pc[pc["series"] == "2d_prof_high"].sort_values("x")
sens = pc[pc["series"] == "2d_sensors"]
axs[2].plot(low_p["x"], low_p["y"], color=qk.OI["green"], ls="-", lw=1.9, label=r"2D Low ($u_{2D}^-$)")
axs[2].plot(high_p["x"], high_p["y"], color=qk.OI["purple"], ls="--", lw=1.9, label=r"2D High ($u_{2D}^+$)")
axs[2].scatter(sens["x"], sens["y"], color=qk.OI["black"], s=28, zorder=5, label=r"Sensors ($x=y$)")
axs[2].axhline(1.0, color=qk.OI["slate"], ls=":", lw=1.1)
axs[2].set_xlim(0.0, 1.0)
axs[2].set_ylim(0.0, 4.15)
axs[2].set_xlabel(r"Diagonal $x=y$")
axs[2].set_ylabel(r"2D field $u(x,x)$ ($\lambda=5.2$)")
axs[2].set_title("(c) 2D Branch Profiles")
qk.style_axes(axs[2])
axs[2].legend(loc="upper right", fontsize=8.8, borderpad=0.22)

qk.export_figure(
    fig, HERE, "fig2",
    overleaf_pdf=PAPER / "overleaf_package" / "fig2.pdf",
    source_csvs=[DATA],
    preset="ieee_journal",
    dpi=600,
    notes="V2 STIX serif 3-panel fold curves (1D Bratu, 2D Bratu, FK thermal), sensitivity blowup, and 2D spatial profiles.",
)
'''
    write_and_run_mpl(2, code)


def build_fig6_script() -> None:
    code = r'''"""Generate Figure 6: Pareto Trade-off (1D, 2D, FK) & Mean Action Across Theta Levels."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, r"<LOCAL_WORKSPACE_REDACTED>")
import q1_figure_kit as qk

qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=9.0)
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = HERE / "plot_data.csv"
df = pd.read_csv(DATA)

fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.15), constrained_layout=True)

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

qk.ortho_callout(
    axs[0], "1D Set = Oracle\n(0.319, 0%)",
    xy=(0.31875, 0.0), xytext=(0.125, 10.5),
    color=qk.OI["blue"], mode="hv", fontsize=8.8,
)
qk.ortho_callout(
    axs[0], "2D (0.346) & FK (0.327)\n0% violations",
    xy=(0.34625, 0.0), xytext=(0.385, 25.0),
    color=qk.OI["green"], mode="vh", fontsize=8.8,
)
axs[0].text(0.03, 53.0, "Point (0.0, 50%)", fontsize=9.0, fontweight="bold", color=qk.OI["orange"])
axs[0].set_xlim(-0.04, 0.56)
axs[0].set_ylim(-5, 70)
axs[0].set_xlabel(r"Mean normalized cooling action $d$")
axs[0].set_ylabel("Safety violations (%)")
axs[0].set_title("(a) Action--Safety Pareto Trade-off")
qk.style_axes(axs[0])
axs[0].legend(loc="upper right", fontsize=8.8, borderpad=0.22)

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
axs[1].set_ylim(-0.04, 0.88)
axs[1].set_yticks([0.0, 0.2, 0.4, 0.6])
qk.style_axes(axs[1])
axs[1].legend(loc="upper center", ncol=2, fontsize=8.8, columnspacing=0.55, handlelength=1.3, borderpad=0.22)

qk.export_figure(
    fig, HERE, "fig6",
    overleaf_pdf=PAPER / "overleaf_package" / "fig6.pdf",
    source_csvs=[DATA],
    preset="ieee_journal",
    dpi=600,
    notes="V2 STIX serif Pareto trade-off (1D, 2D, FK) and theta-level actions with zero legend overlap.",
)
'''
    write_and_run_mpl(6, code)


if __name__ == "__main__":
    build_fig1_tikz()
    build_fig2_script()
    build_fig6_script()
    print("REFINED fig1, fig2, fig6 FOR 12_J45!")
