# Baseline protocol

| Baseline | Role | Source | Fairness constraint |
|---|---|---|---|
| Single-closure point inverse collocation | classical | inherited BVP lineage | same observations/tolerances |
| Inverse PINN | closest | 10.1016/j.rineng.2026.110994 | same observations and wall-clock/model-call budget |
| FlowPINN variational UQ | strong-recent | PMLR v300 | same prior and compute budget |
| Structure-informed boundary network | closest | 10.1016/j.cma.2026.119226 | same operator/observations |
| Homotopy neural branch method | closest | 10.1016/j.cjph.2026.06.015 | same branch anchors and domain |
| Continuation plus independent collocation/shooting | best-known | classical numerical baseline | tighter/equal tolerances |
| Bayesian inverse with closure indicator | strong-recent | 10.1017/S0962492910000061 | same prior/likelihood/data |
| Interval inverse without branch/closure index | closest | 10.1061/(ASCE)EM.1943-7889.0000815 | same interval bounds |
| Known-branch/known-closure oracle | oracle | synthetic truth | truth access only for bound |

All methods receive the same train/validation/test information, physical constraints, stopping rules and matched compute/model-call budgets. Oracle baselines are excluded from deployable rankings. Failed baselines are diagnosed, not silently weakened.
