# Formal theory dossier

## Branch- and closure-indexed inverse object

For closure \(c\in\mathcal C\), parameter/design vector \(\theta\in\Theta\), and BVP branch \(b\), let
\(F_c(u,\theta)=0\), observations \(y=Hu+\varepsilon\), and engineering outputs \(g_c(u,\theta)\). Define

\[
\mathcal A(y,\eta)=\{(c,b,\theta,u):F_c(u,\theta)=0,\;u\in b,\;
\|Hu-y\|_W\le\eta,\;\lambda_{c,b}>0,\;\text{physical bounds}\}.
\]

Here \(\lambda_{c,b}>0\) denotes the declared stability sign convention; it must be reconciled with the exact perturbation eigenproblem used in code.

## Proposition T1 — indistinguishable branches (`PROVED`)

If two admissible tuples \(q_1=(c_1,b_1,\theta_1,u_1)\ne q_2\) satisfy \(Hu_1=Hu_2\), no deterministic estimator using only \(y=Hu\) can correctly distinguish both in the noiseless case. With bounded noise whose balls overlap, no uniformly correct discriminator exists. This elementary result forces set-valued reporting whenever the observation operator is non-injective.

## Proposition T2 — local identifiability test (`PROVED`, local)

On an isolated smooth branch, let \(G_{c,b}(\theta)=Hu_{c,b,\theta}\). If \(D_\theta G\) has full column rank at \(\theta_0\), the inverse/constant-rank theorem gives local injectivity under the usual dimensional conditions; a small singular value signals practical ill-conditioning. Rank deficiency does not prove global nonidentifiability but supplies a falsifiable local gate.

## Theorem T3 — certified admissible-set coverage (`CONDITIONAL`)

Assume validated continuation/interval Newton covers every isolated solution in a declared compact domain \(D\), the observation noise obeys its stated bound with probability \(1-\alpha\), and interval residual/output enclosures are outward rounded. Then the true tuple in \(D\) belongs to the computed outer set \(\widehat{\mathcal A}\) with probability at least \(1-\alpha\). The proof follows from branch coverage plus inclusion monotonicity of interval arithmetic.

The global branch-coverage premise is not yet established for the inherited nanofluid BVP and is therefore an `OPEN_PROOF_OBLIGATION`; the manuscript cannot call the set certified until the branch coverage validator passes.

## Theorem T4 — robust design transfer (`PROVED`, conditional)

Let design \(d\) satisfy \(q_j(d,c,b,\theta,u)\le0\) for every tuple in the certified outer set \(\widehat{\mathcal A}\). If the true tuple belongs to that set, all declared design constraints hold for the true model. The robust optimum may be conservative; superiority over nominal design is an experiment-dependent claim.

## Required counterexamples

1. Construct two numerical branches with equal observed wall quantities but different Nusselt/Sherwood outputs.
2. Construct two closures whose prediction intervals overlap at sensors but reverse the design ranking.
3. Show a PINN residual minimum on the wrong branch.
4. Report domains where continuation misses a fold or the interval Newton test is inconclusive.

## Executed compact certification benchmark

For the manufactured Bratu benchmark used in the executable artifact,

\[
u''+\lambda e^u=0,\qquad u(0)=u(1)=0,
\]

the branch family

\[
u_a(x)=-2\log\!\left(\frac{\cosh(a(x-1/2))}{\cosh(a/2)}\right),\qquad
\lambda(a)=\frac{2a^2}{\cosh^2(a/2)}
\]

provides an exact catalogue on the declared compact range. The two roots of
\(\lambda(a)=\lambda\) are recorded as `low` and `high`; the independent
`solve_bvp` check agrees to at most \(5.67\times10^{-11}\) in v2. This is an
analytic manufactured certificate for the branch/closure mechanism, not a
global completeness proof for the inherited full nanofluid system.

## Prohibited claims

- No claim of global branch completeness outside the validated compact domain.
- No use of solver-grid rows as independent experimental samples.
- No claim that Bayesian credible intervals or PINN ensembles are certified frequentist coverage without calibration evidence.
