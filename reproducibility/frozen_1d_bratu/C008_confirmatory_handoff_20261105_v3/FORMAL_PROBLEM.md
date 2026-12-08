# Formal problem

**Question.** When sparse observations cannot distinguish nonlinear BVP branches or thermophysical closures, can inverse design return a certified admissible set and robust design envelope instead of a potentially wrong point estimate?

**Obstruction.** Sparse boundary observations may be matched by multiple stable/unstable BVP branches and multiple effective-property closures. A residual-minimizing PINN or point inverse solver can select the wrong branch while reporting a small loss.

**Decision object.** A branch- and closure-indexed admissible inverse set A(y,eta), built from validated continuation, stability filtering, observation residual intervals and explicit model-form alternatives.

**Mechanism.** Enumerate isolated branches over a declared compact domain with validated continuation; reject unstable/nonphysical branches; invert observations to a set; propagate that set to robust heat/mass-transfer design constraints.

**Required outcome.** Design claims are stated as set coverage, branch recall and worst-case constraint validity; AI may propose candidates but cannot certify completeness or safety.

All domains, information sets and uncertainty sets must be fixed before final testing.
