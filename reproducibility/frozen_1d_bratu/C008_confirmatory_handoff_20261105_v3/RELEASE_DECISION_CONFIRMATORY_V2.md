# C008 confirmatory handoff decision — 2026-11-05

## Overall status

**CONDITIONAL_SYNTHETIC_PASS; NOT_AUTOMATICALLY_Q1_READY.** The v2 lock passes
all frozen benchmark rules. The package is suitable for writing the method and
benchmark sections, but physical nanofluid validation remains outstanding.

## Executed evidence

- 120 fresh balanced cases across two closure alternatives, two branches and
  six loading values.
- Admissible-set coverage: 1.000 (Wilson 95% interval 0.969–1.000).
- Branch recall: 1.000.
- Proposed robust safety violation: 0.000.
- Single-closure point baseline violation: 0.500.
- Proposed and oracle mean design: 0.31875; paired cost gap: 0.0.
- Closure-aware-low mean design: 0.500; proposed paired gap: -0.18125.
- Independent collocation discrepancy: 5.67e-11.

## Reproduction

```powershell
pytest -q tests
python validation/run_confirmatory.py --config configs/confirmatory_v2.json --lock data/C008_CONFIRMATORY_V2_LOCK.json --out results/confirmatory_v2
& 'C:\Program Files\MATLAB\R2026b\bin\matlab.exe' -batch "run('validation/matlab_figures_c008.m')"
```

The v2 command reproduces the opened lock; it is not a second confirmatory
opening. The v1 NaN analysis issue is preserved in
`CONFIRMATORY_RESULT_FORENSICS.md`.

## Prohibited claims

Do not claim global branch completeness outside the compact analytic benchmark,
causal real-world intervention efficacy, or Q1 acceptance. Those claims require
new physical data, full-model validation, and a new frozen contract.
