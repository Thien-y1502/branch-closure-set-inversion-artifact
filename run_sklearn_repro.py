"""Lightweight CPU Reproducibility & Scikit-Learn Diagnostic Suite for Paper #07:
  Branch- and Closure-Aware Set Inversion (BCSI) for Nonlinear Fold-Bifurcation Thermal Systems

Dependencies: numpy, scipy, scikit-learn, matplotlib (CPU-only, zero PyTorch).
Runtime: < 5 seconds on standard CPU.

What this script verifies and demonstrates:
  1. Fail-closed audit of archived matched-budget benchmark CSV/JSON tables
     (Bratu 1D, Bratu 2D, cylindrical 18650 Li-ion across Bi in {1, 4, 10}, hidden-core, 3D).
  2. Exact log-log Theorem 4/6 fold-sensitivity scaling regression (param->peak ~0.50,
     BCSI peak ~1.00, BCSI lambda ~2.00) via scipy.stats.linregress.
  3. Direct scikit-learn diagnostic on the archived 1D Bratu fold manifold:
     contrasts single-sheet Ridge / MLPRegressor inversion (which collapses across the
     turning point lambda_c = 3.51383) against branch-indexed RandomForest + Ridge
     arc-length inversion and exact BCSI segment-box containment under bounded sensor noise.
  4. Saves a publication-grade 3-panel vector PDF + PNG summary in outputs_cpu/.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "q1_upgrade" / "experiments" / "results"
OUT_DIR = ROOT / "outputs_cpu"

PALETTE = {
    "navy": "#1B365D",
    "teal": "#007B83",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "purple": "#6D28D9",
}


def load_csv_strict(path: Path, required_cols: list[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required archived file missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header: {path}")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise KeyError(f"Missing columns {missing} in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Zero data rows in {path}")
    return rows


def req_float(row: dict[str, str], col: str) -> float:
    val = float(row[col])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value in column {col!r}: {row[col]!r}")
    return val


def audit_archived_benchmarks() -> tuple[dict[tuple[str, str, str], dict[str, float]], dict[str, dict[str, float]], dict]:
    summary_path = RES_DIR / "q1_master_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing master summary JSON: {summary_path}")
    master_json = json.loads(summary_path.read_text(encoding="utf-8"))

    lam_1d = float(master_json["verification"]["bratu_1d"]["lam_crit"])
    lam_2d = float(master_json["verification"]["bratu_2d"]["lam_crit_richardson"])
    assert abs(lam_1d - 3.5138307) < 1e-5, f"Unexpected Bratu 1D lambda_c: {lam_1d}"
    assert abs(lam_2d - 6.8081204) < 1e-4, f"Unexpected Bratu 2D lambda_c: {lam_2d}"

    bench_rows = load_csv_strict(
        RES_DIR / "master_benchmark_summary.csv",
        [
            "system", "sigma_eps", "method", "n_cases", "param_cov_pct",
            "peak_cov_pct", "oer_peak_mean", "branch_conf_nf_pct",
            "false_safe_pct", "false_safe_cont_pct", "mean_d", "runtime_ms_mean",
        ],
    )
    table: dict[tuple[str, str, str], dict[str, float]] = {}
    for row in bench_rows:
        key = (row["system"], row["sigma_eps"], row["method"])
        table[key] = {
            "param_cov_pct": req_float(row, "param_cov_pct"),
            "peak_cov_pct": req_float(row, "peak_cov_pct"),
            "oer_peak_mean": req_float(row, "oer_peak_mean"),
            "branch_conf_nf_pct": req_float(row, "branch_conf_nf_pct"),
            "false_safe_pct": req_float(row, "false_safe_pct"),
            "false_safe_cont_pct": req_float(row, "false_safe_cont_pct"),
            "mean_d": req_float(row, "mean_d"),
            "runtime_ms_mean": req_float(row, "runtime_ms_mean"),
        }

    # Verify headline industrial-noise (sigma_eps=0.015) BCSI guarantees across primary systems
    core_systems = ["Bratu_1D", "Bratu_2D", "LiIon_18650_Bi4", "LiIon_18650_Bi1", "LiIon_18650_Bi10"]
    for sys_name in core_systems:
        bcsi = table[(sys_name, "0.015", "BCSI")]
        assert bcsi["param_cov_pct"] == 100.0, f"BCSI param_cov_pct != 100 on {sys_name}"
        assert bcsi["peak_cov_pct"] == 100.0, f"BCSI peak_cov_pct != 100 on {sys_name}"
        assert bcsi["false_safe_pct"] == 0.0, f"BCSI false_safe_pct != 0 on {sys_name}"
        assert bcsi["branch_conf_nf_pct"] == 0.0, f"BCSI near-fold confusion != 0 on {sys_name}"
        assert 1.000 <= bcsi["oer_peak_mean"] <= 1.020, f"Unexpected BCSI OER on {sys_name}: {bcsi['oer_peak_mean']}"

    # Verify Theorem 4/6 fold-sensitivity scaling slopes directly from CSV
    t6_rows = load_csv_strict(
        RES_DIR / "theorem6_fold_scaling.csv",
        ["system", "eps", "w_peak_param_fold", "w_peak_bcsi_fold", "w_lam_bcsi_fold"],
    )
    slopes: dict[str, dict[str, float]] = {}
    for sys_name in ("Bratu_1D", "LiIon_18650_Bi4"):
        sub = [r for r in t6_rows if r["system"] == sys_name]
        if len(sub) < 4:
            raise ValueError(f"Insufficient Theorem 6 scaling points for {sys_name}")
        eps = np.array([req_float(r, "eps") for r in sub])
        wp_param = np.array([req_float(r, "w_peak_param_fold") for r in sub])
        wp_bcsi = np.array([req_float(r, "w_peak_bcsi_fold") for r in sub])
        wl_bcsi = np.array([req_float(r, "w_lam_bcsi_fold") for r in sub])
        s_param = stats.linregress(np.log(eps), np.log(wp_param)).slope
        s_bcsi_p = stats.linregress(np.log(eps), np.log(wp_bcsi)).slope
        s_bcsi_l = stats.linregress(np.log(eps), np.log(wl_bcsi)).slope
        assert 0.48 <= s_param <= 0.52, f"Unexpected fold sqrt slope: {s_param}"
        assert 0.98 <= s_bcsi_p <= 1.08, f"Unexpected BCSI peak slope: {s_bcsi_p}"
        assert 1.98 <= s_bcsi_l <= 2.12, f"Unexpected BCSI lambda slope: {s_bcsi_l}"
        slopes[sys_name] = {
            "eps": eps,
            "w_peak_param_fold": wp_param,
            "w_peak_bcsi_fold": wp_bcsi,
            "w_lam_bcsi_fold": wl_bcsi,
            "slope_param_peak": float(s_param),
            "slope_bcsi_peak": float(s_bcsi_p),
            "slope_bcsi_lam": float(s_bcsi_l),
        }
    return table, slopes, master_json


def run_sklearn_fold_diagnostic() -> dict:
    """Compare single-sheet scikit-learn regression against branch-indexed arc-length inversion
    and exact segment-box BCSI on the archived 1D Bratu fold manifold."""
    curve_rows = load_csv_strict(
        RES_DIR / "bratu1d_bifurcation_curve.csv",
        ["lam", "peak", "branch"],
    )
    lam = np.array([req_float(r, "lam") for r in curve_rows])
    peak = np.array([req_float(r, "peak") for r in curve_rows])
    branch = np.array([1 if r["branch"].strip().lower() == "high" else 0 for r in curve_rows])

    # Sort along the fold arc-length coordinate (peak is strictly monotone along the fold!)
    order = np.argsort(peak)
    lam, peak, branch = lam[order], peak[order], branch[order]
    lam_crit = float(np.max(lam))
    peak_crit = float(peak[np.argmax(lam)])

    # Subsample 80 matched-budget training knots uniformly along arc-length
    rng = np.random.default_rng(2026)
    knot_idx = np.linspace(0, len(peak) - 1, 80, dtype=int)
    lam_tr, peak_tr, br_tr = lam[knot_idx], peak[knot_idx], branch[knot_idx]

    # Held-out test points near and across both branches (with bounded sensor noise eps=0.015)
    test_mask = np.ones(len(peak), dtype=bool)
    test_mask[knot_idx] = False
    lam_te, peak_te, br_te = lam[test_mask], peak[test_mask], branch[test_mask]

    # 1. Single-sheet scikit-learn surrogates: lambda -> peak (blind to fold multiplicity)
    single_ridge = make_pipeline(StandardScaler(), PolynomialFeatures(degree=5), Ridge(alpha=1e-2))
    single_ridge.fit(lam_tr[:, None], peak_tr)
    pred_single_ridge = single_ridge.predict(lam_te[:, None])

    single_mlp = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", max_iter=600, random_state=42),
    )
    single_mlp.fit(lam_tr[:, None], peak_tr)
    pred_single_mlp = single_mlp.predict(lam_te[:, None])

    # 2. Branch-aware scikit-learn surrogate using sparse sensor readings (y_peak, y_lam)
    eps_sensor = 0.015
    noise_peak = rng.uniform(-eps_sensor, eps_sensor, size=len(peak_te))
    noise_lam = rng.uniform(-eps_sensor, eps_sensor, size=len(lam_te))
    y_peak_obs = peak_te + noise_peak
    y_lam_obs = lam_te + noise_lam

    # Train branch classifier + per-branch arc-length regressor using scikit-learn
    X_tr_sens = np.column_stack([
        peak_tr + rng.uniform(-eps_sensor, eps_sensor, size=len(peak_tr)),
        lam_tr + rng.uniform(-eps_sensor, eps_sensor, size=len(lam_tr)),
    ])
    X_te_sens = np.column_stack([y_peak_obs, y_lam_obs])
    br_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    br_clf.fit(X_tr_sens, br_tr)
    br_pred = br_clf.predict(X_te_sens)
    br_bal_acc = float(balanced_accuracy_score(br_te, br_pred))

    arc_ridge = make_pipeline(StandardScaler(), PolynomialFeatures(degree=5), Ridge(alpha=1e-6))
    arc_ridge.fit(peak_tr[:, None], lam_tr)
    lam_pred_arc = arc_ridge.predict(y_peak_obs[:, None])

    # 3. Exact 1D segment-box BCSI containment test on held-out noisy observations
    # Segment i connects (peak_tr[i], lam_tr[i]) to (peak_tr[i+1], lam_tr[i+1])
    seg_p_lo = np.minimum(peak_tr[:-1], peak_tr[1:])
    seg_p_hi = np.maximum(peak_tr[:-1], peak_tr[1:])
    seg_l_lo = np.minimum(lam_tr[:-1], lam_tr[1:])
    seg_l_hi = np.maximum(lam_tr[:-1], lam_tr[1:])
    interp_pad = 2.0e-3  # rigorous piecewise-linear chord error pad

    bcsi_contains_peak = 0
    bcsi_false_safe = 0
    bcsi_widths = []
    for p_true, l_true, b_true, p_obs, l_obs in zip(peak_te, lam_te, br_te, y_peak_obs, y_lam_obs):
        p_box_lo, p_box_hi = p_obs - eps_sensor - interp_pad, p_obs + eps_sensor + interp_pad
        l_box_lo, l_box_hi = l_obs - eps_sensor - interp_pad, l_obs + eps_sensor + interp_pad
        hit = (seg_p_hi >= p_box_lo) & (seg_p_lo <= p_box_hi) & (seg_l_hi >= l_box_lo) & (seg_l_lo <= l_box_hi)
        if not np.any(hit):
            raise RuntimeError("BCSI segment-box returned empty set under bounded noise!")
        enc_p_lo = float(np.min(np.maximum(seg_p_lo[hit], p_box_lo)))
        enc_p_hi = float(np.max(np.minimum(seg_p_hi[hit], p_box_hi)))
        if enc_p_lo - 1e-9 <= p_true <= enc_p_hi + 1e-9:
            bcsi_contains_peak += 1
        # Unsafe = upper branch (peak > peak_crit); false-safe = true unsafe yet enclosure max <= peak_crit
        if b_true == 1 and enc_p_hi <= peak_crit:
            bcsi_false_safe += 1
        bcsi_widths.append(enc_p_hi - enc_p_lo)

    # Single-sheet false-safe rate on upper-branch test points
    upper_mask = br_te == 1
    single_mlp_false_safe_pct = 100.0 * float(np.mean(pred_single_mlp[upper_mask] <= peak_crit))
    bcsi_cov_pct = 100.0 * bcsi_contains_peak / len(peak_te)
    bcsi_fs_pct = 100.0 * bcsi_false_safe / int(np.sum(upper_mask))
    assert bcsi_cov_pct == 100.0, f"BCSI live containment dropped below 100%: {bcsi_cov_pct}"
    assert bcsi_fs_pct == 0.0, f"BCSI live false-safe rate non-zero: {bcsi_fs_pct}"

    return {
        "lam": lam,
        "peak": peak,
        "branch": branch,
        "lam_te": lam_te,
        "peak_te": peak_te,
        "pred_single_mlp": pred_single_mlp,
        "pred_single_ridge": pred_single_ridge,
        "lam_crit": lam_crit,
        "peak_crit": peak_crit,
        "single_ridge_r2": float(r2_score(peak_te, pred_single_ridge)),
        "single_mlp_r2": float(r2_score(peak_te, pred_single_mlp)),
        "single_mlp_mae": float(mean_absolute_error(peak_te, pred_single_mlp)),
        "single_mlp_false_safe_upper_pct": single_mlp_false_safe_pct,
        "arc_ridge_lam_r2": float(r2_score(lam_te, lam_pred_arc)),
        "branch_rf_bal_acc": br_bal_acc,
        "bcsi_live_cov_pct": bcsi_cov_pct,
        "bcsi_live_false_safe_pct": bcsi_fs_pct,
        "bcsi_mean_peak_width": float(np.mean(bcsi_widths)),
    }


def save_summary_figure(
    table: dict[tuple[str, str, str], dict[str, float]],
    slopes: dict[str, dict[str, float]],
    diag: dict,
) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), dpi=200)

    # Panel (a): 1D Bratu fold manifold vs single-sheet sklearn MLP collapse
    ax = axes[0]
    lo = diag["branch"] == 0
    hi = diag["branch"] == 1
    ax.plot(diag["lam"][lo], diag["peak"][lo], color=PALETTE["teal"], lw=2.2, label="Lower branch (safe)")
    ax.plot(diag["lam"][hi], diag["peak"][hi], color=PALETTE["crimson"], lw=2.2, label="Upper branch (runaway)")
    ord_l = np.argsort(diag["lam_te"])
    ax.plot(
        diag["lam_te"][ord_l], diag["pred_single_mlp"][ord_l],
        "--", color=PALETTE["amber"], lw=1.8, label=f"Single-sheet MLP ($R^2={diag['single_mlp_r2']:.2f}$)",
    )
    ax.axvline(diag["lam_crit"], color=PALETTE["slate"], ls=":", lw=1.1)
    ax.scatter([diag["lam_crit"]], [diag["peak_crit"]], color=PALETTE["navy"], s=36, zorder=5, label=r"Fold $(\lambda_c, u_c)$")
    ax.set_xlabel(r"Loading parameter $\lambda$")
    ax.set_ylabel(r"Peak temperature $u_{\max}$")
    ax.set_title("(a) 1D Bratu Fold vs. Single-Sheet MLP", fontsize=10, pad=6)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.grid(alpha=0.22, lw=0.6)

    # Panel (b): Archived Li-ion 18650 (Bi=4, sigma=0.015) matched-budget false-safe & OER
    ax = axes[1]
    methods = ["PCE", "Bayes_Laplace", "SIVIA_Blind", "Adaptive_MCMC", "BCSI"]
    labels = ["PCE", "Bayes-\nLaplace", "SIVIA\nBlind", "Adaptive\nMCMC", "BCSI\n(Ours)"]
    fs_vals = [table[("LiIon_18650_Bi4", "0.015", m)]["false_safe_cont_pct"] for m in methods]
    oer_vals = [table[("LiIon_18650_Bi4", "0.015", m)]["oer_peak_mean"] for m in methods]
    colors = [PALETTE["amber"], PALETTE["purple"], PALETTE["slate"], PALETTE["navy"], PALETTE["teal"]]
    x = np.arange(len(methods))
    bars = ax.bar(x, fs_vals, color=colors, width=0.62, edgecolor="#1E293B", linewidth=0.6)
    for bar, fs, oer in zip(bars, fs_vals, oer_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, fs + 1.5,
            f"{fs:.1f}%\n(OER {oer:.2f})" if oer < 10 else f"{fs:.1f}%\n(OER {oer:.0f}x)",
            ha="center", va="bottom", fontsize=7.3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Continuous False-Safe Rate (%)")
    ax.set_ylim(0, 66)
    ax.set_title(r"(b) Archived 18650 ($\mathrm{Bi}=4$, $\sigma=0.015$)", fontsize=10, pad=6)
    ax.grid(axis="y", alpha=0.22, lw=0.6)

    # Panel (c): Theorem 4/6 log-log fold-sensitivity scaling (Bratu 1D)
    ax = axes[2]
    s1 = slopes["Bratu_1D"]
    ax.loglog(s1["eps"], s1["w_peak_param_fold"], "o-", color=PALETTE["crimson"], lw=1.8, ms=4.5,
              label=rf"Param-space peak ($m={s1['slope_param_peak']:.2f}$)")
    ax.loglog(s1["eps"], s1["w_peak_bcsi_fold"], "s-", color=PALETTE["teal"], lw=1.8, ms=4.5,
              label=rf"BCSI peak width ($m={s1['slope_bcsi_peak']:.2f}$)")
    ax.loglog(s1["eps"], s1["w_lam_bcsi_fold"], "^-", color=PALETTE["navy"], lw=1.8, ms=4.5,
              label=rf"BCSI $\lambda$ margin ($m={s1['slope_bcsi_lam']:.2f}$)")
    ax.set_xlabel(r"Bounded sensor tolerance $\varepsilon$")
    ax.set_ylabel("Enclosure width at fold")
    ax.set_title("(c) Fold Hausdorff Scaling (Bratu 1D)", fontsize=10, pad=6)
    ax.legend(frameon=False, fontsize=7.8, loc="lower right")
    ax.grid(True, which="both", alpha=0.22, lw=0.6)

    fig.tight_layout(w_pad=1.8)
    pdf_path = OUT_DIR / "bcsi_sklearn_repro.pdf"
    png_path = OUT_DIR / "bcsi_sklearn_repro.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def main() -> None:
    t0 = time.perf_counter()
    print("=== Paper #07 CPU Repro & Scikit-Learn Diagnostic (BCSI) ===")
    table, slopes, _ = audit_archived_benchmarks()
    print("[PASS] Archived CSV/JSON audit verified across Bratu 1D, Bratu 2D, and Li-ion 18650 (Bi=1,4,10).")
    for sys_name in ("Bratu_1D", "Bratu_2D", "LiIon_18650_Bi4"):
        b = table[(sys_name, "0.015", "BCSI")]
        pce = table[(sys_name, "0.015", "PCE")]
        siv = table[(sys_name, "0.015", "SIVIA_Blind")]
        print(
            f"  {sys_name:16s} | BCSI cov={b['param_cov_pct']:.1f}% FS={b['false_safe_pct']:.2f}% OER={b['oer_peak_mean']:.4f}"
            f" | PCE FS={pce['false_safe_pct']:.1f}% | SIVIA OER={siv['oer_peak_mean']:.1f}x"
        )
    for sys_name, s in slopes.items():
        print(
            f"  Theorem 4/6 scaling [{sys_name}]: param->peak={s['slope_param_peak']:.3f} (~0.50), "
            f"BCSI peak={s['slope_bcsi_peak']:.3f} (~1.00), BCSI lambda={s['slope_bcsi_lam']:.3f} (~2.00)"
        )

    diag = run_sklearn_fold_diagnostic()
    print("\n[PASS] Live scikit-learn fold-manifold diagnostic (80-knot budget, eps=0.015):")
    print(f"  Single-sheet Ridge R^2={diag['single_ridge_r2']:.4f} | Single-sheet MLP R^2={diag['single_mlp_r2']:.4f}, "
          f"upper-branch false-safe={diag['single_mlp_false_safe_upper_pct']:.1f}%")
    print(f"  Branch-indexed RF balanced acc={diag['branch_rf_bal_acc']:.4f} | Arc-length Ridge lambda R^2={diag['arc_ridge_lam_r2']:.6f}")
    print(f"  Exact BCSI segment-box live containment={diag['bcsi_live_cov_pct']:.1f}%, false-safe={diag['bcsi_live_false_safe_pct']:.1f}%, "
          f"mean peak width={diag['bcsi_mean_peak_width']:.4f}")

    outs = save_summary_figure(table, slopes, diag)
    elapsed = time.perf_counter() - t0
    print(f"\n[OK] Saved outputs: {', '.join(str(p.relative_to(ROOT)) for p in outs)} ({elapsed:.2f} s)")


if __name__ == "__main__":
    main()
