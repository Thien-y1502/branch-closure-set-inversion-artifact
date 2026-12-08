# Algorithm specification (no implementation authorized)

Status: `EXECUTED_COMPACT_BENCHMARK; FULL_PHYSICAL_MODEL_PENDING`.

1. Enumerate closure models and continue every detected BVP branch over the compact declared parameter box.
2. Use interval Newton/Krawczyk or validated residual bounds to certify isolated branch segments; mark inconclusive boxes, never discard silently.
3. Solve the perturbation eigenproblem and filter by physical/stability criteria.
4. Perform set inversion against partial observations to obtain the branch/closure-indexed admissible set.
5. Optimize design against all admissible models; AI may rank/propose boxes but the validator decides inclusion and feasibility.

The executable compact benchmark uses the exact Bratu branch catalogue in
`src/c008_nanofluid.py`, explicit Maxwell/Bruggeman closure multipliers,
residual-bounded set inversion, robust cooling-action selection and an
independent collocation audit. All tolerances, information access and fallback
reasons are recorded in `configs/confirmatory_v2.json` and the result manifest.
No full physical nanofluid result is implied.
