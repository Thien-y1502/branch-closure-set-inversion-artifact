# Baseline audit — C008

All deployable methods received the same noisy sensor vector, theta grid,
closure catalogue and design grid. The proposed method is the only method that
retains both closure and branch indices in the admissible set. The baselines are:

1. `single_closure_point`: published-like Maxwell closure and low branch only;
   nearest residual grid point.
2. `closure_aware_low`: both closures but low branch only; same residual bound.
3. `oracle`: true closure, branch and theta, excluded from deployable ranking.

The v2 result is not a comparison against a learned PINN or Bayesian sampler;
those baselines remain planned for the full physical-model phase. The current
benchmark isolates the branch/closure obstruction and provides an auditable
classical point baseline.
