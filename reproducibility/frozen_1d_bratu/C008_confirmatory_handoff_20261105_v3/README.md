# C008 — Branch- and closure-aware set-valued inverse design for nonlinear nanofluid boundary-value systems from partial observations

Status date: 2026-11-05  
Release class: `CONFIRMATORY_EVIDENCE_HANDOFF`  
Execution: `CONFIRMATORY_v2_EXECUTED`; research code and MATLAB figure path are included.  
Readiness: `CONDITIONAL_SYNTHETIC_PASS`; **not automatically Q1-ready or submission-ready**.

## Central scientific question

When sparse observations cannot distinguish nonlinear BVP branches or thermophysical closures, can inverse design return a certified admissible set and robust design envelope instead of a potentially wrong point estimate?

## Scientific chain

**Obstruction.** Sparse boundary observations may be matched by multiple stable/unstable BVP branches and multiple effective-property closures. A residual-minimizing PINN or point inverse solver can select the wrong branch while reporting a small loss.

**New technical object.** A branch- and closure-indexed admissible inverse set A(y,eta), built from validated continuation, stability filtering, observation residual intervals and explicit model-form alternatives.

**Mechanism.** Enumerate isolated branches over a declared compact domain with validated continuation; reject unstable/nonphysical branches; invert observations to a set; propagate that set to robust heat/mass-transfer design constraints.

**Algorithmic consequence.** Design claims are stated as set coverage, branch recall and worst-case constraint validity; AI may propose candidates but cannot certify completeness or safety.

**Falsifiable prediction.** The proposed method must improve its preregistered safety/coverage–performance trade-off against the closest matched baselines; otherwise the central contribution is rejected or narrowed.

## Scope boundary

The executable benchmark is a manufactured Bratu thermal BVP with two analytic
branches and two explicit effective-property multipliers. It certifies the
branch/closure mechanism on a compact synthetic domain and cross-checks selected
solutions with an independent collocation solver. It does not replace the full
experimental nine-state nanofluid system and does not establish causal physical
intervention effects.

## How to read this ZIP

Start with `RELEASE_DECISION_CONFIRMATORY_V2.md`, `CONFIRMATORY_RESULT_FORENSICS.md`, `CLOSEST_WORK_MATRIX.md`, `THEORY_AND_PROOFS.md`, and `EXPERIMENT_CONTRACT.md`. Executable source is under `src/`, tests under `tests/`, locked configs under `configs/` and `data/`, results under `results/confirmatory_v2/`, and MATLAB vector figures under `figures/generated_matlab/`.
