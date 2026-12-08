# Metrics and statistical plan

| Metric | Definition | Direction | Independent unit |
|---|---|---|---|
| admissible_set_coverage | I{truth in Ahat} | maximize | parameter-case or experiment |
| branch_recall | certified true branches/certified reference branches | maximize | parameter box |
| false_branch_rate | spurious accepted branches/all accepted | minimize | parameter box |
| observation_set_width | volume/diameter of Ahat | minimize | experiment/case |
| certified_residual | sup norm interval residual bound | minimize | branch segment |
| solver_discrepancy | norm(u_collocation-u_shooting) | minimize | parameter box |
| worst_case_violation | sup_{q in Ahat}(constraint(q,d))_+ | minimize | experiment/case |
| robust_regret | J(d_robust)-J(d_oracle) | minimize | parameter case |
| model_calls | forward/validator evaluations | minimize | case |

Primary estimands use paired differences at the declared independent unit. Report effect sizes and 95% cluster/bootstrap confidence intervals. Correct multiplicity within each primary metric family using Holm; exploratory results are labeled. Time steps, mesh nodes and solver-grid rows are never treated as independent replicates. Final seed/repetition counts require pilot variance or power/precision justification before execution.
