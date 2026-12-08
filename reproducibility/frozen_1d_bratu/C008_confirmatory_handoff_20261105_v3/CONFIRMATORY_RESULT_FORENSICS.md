# C008 confirmatory result forensics

## v1 negative analysis evidence

The first lock used 120 balanced cases and met the main safety checks, but the
paired design-cost calculation subtracted pandas Series with nonmatching indices
and produced `NaN`. That artifact is not treated as evidence. The v1 lock and
result remain in the package and were not reused.

## v2 confirmatory result

The v2 lock used 120 fresh balanced cases (six loading values, two closure
alternatives and two analytic branches). All rules were frozen before opening.

| Metric | Result |
|---|---:|
| Admissible-set coverage | 1.000 (Wilson 95%: 0.969–1.000) |
| Branch recall | 1.000 |
| Proposed safety violation | 0.000 |
| Closure-aware-low violation | 0.000 |
| Single-closure point violation | 0.500 |
| Oracle violation | 0.000 |
| Closure-aware-low mean action | 0.500 |
| Proposed mean action | 0.31875 |
| Proposed–closure-aware-low paired action gap | -0.18125 |
| Proposed–oracle paired design gap | 0.000 |
| Maximum independent collocation error | 5.67e-11 |

The v2 run therefore passes the declared compact synthetic contract. The result
supports a scoped mechanism claim: retaining closure and branch indices avoids
the safety failures of a point inverse under sparse observations in the
manufactured benchmark.

## Scope limits

The analytic branch catalogue is complete only for the declared Bratu compact
benchmark. The closure multipliers are explicit model-form alternatives, not a
physical survey of all nanofluids. No causal physical intervention claim is
supported, and a full nine-state experimental nanofluid validation remains a
separate gate.
