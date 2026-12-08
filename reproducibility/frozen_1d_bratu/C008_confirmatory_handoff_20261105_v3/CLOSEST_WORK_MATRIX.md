# Closest-work and equivalence matrix

| ID | Work | Occupied object | Surviving difference / collision consequence |
|---|---|---|---|
| N04 | Physics-informed neural network analysis of mixed convection boundary layer flow with melting effect in a hybrid nanofluid | PINN with parameter recovery | Point recovery can select an anchored branch; no branch-set guarantee |
| N06 | FlowPINNs: physics-informed neural networks with variational inference for flow inverse problems | variational posterior over inverse parameters | Generic flow inverse method; posterior calibration and branch completeness are not automatic |
| N07 | Structure informed neural networks for boundary observation problems | structure-informed boundary-observation network | Generic PDE method; no nanofluid branch/closure certificate |
| N10 | Homotopy-based neural network framework for detecting multiplicity and stability of solutions for tetra hybrid nanofluid in channel flow | homotopy branch and stability object | Strong collision for branch-aware ML; does not formulate closure-aware partial-observation set inversion |
| N12 | Physics-informed machine learning approach for radiative MHD dusty Maxwell nanofluid flow over a stretching/shrinking surface in a non-Darcy porous medium: A case of dual solutions | anchored dual-solution surrogate | Authors' setup indicates residual alone does not select branch; it does not certify discovery/completeness |
| N15 | Interval-Based Approach for Uncertainty Propagation in Inverse Problems | interval admissible parameter set | Generic; branch/closure enumeration is outside its scope |

## Search-bounded conclusion

The closest works separately cover inverse PINNs, variational UQ, branch reconstruction or closure learning; the documented search found no exact combination of closure-indexed branch enumeration, partial-observation identifiability tests and certified robust inverse design for this BVP family. This is not a universal priority claim.
