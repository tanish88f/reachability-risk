# Reachability Risk: Proof and Validation Obligations

## Purpose

`THEORY.md` closes the finite-horizon controlled-reachability theorem. It does
not close the scientific program. This ledger separates completed mathematical
claims from extensions, identification problems, numerical obligations, and
empirical kill tests. A claim may move from this ledger into the theory only
after its assumptions and proof are explicit.

---

## 1. Closed mathematical obligations

| ID | Claim | Status | Exact scope |
|---|---|---|---|
| M1 | Bellman recursion for minimum ruin probability | CLOSED | Finite horizon; finite state and actions; controlled Markov kernel |
| M2 | Optimal deterministic Markov defense exists | CLOSED | Same scope as M1 |
| M3 | Randomized/history policies cannot improve the value | CLOSED | Same scope as M1; the current state contains all Markov-relevant history |
| M4 | Ruin reachability and survival probability sum to one under their respective infimum/supremum | CLOSED | Same policy class and model |
| M5 | Almost-sure viability kernel recursion | CLOSED | Finite model |
| M6 | Recovery-before-ruin reach-avoid recursion | CLOSED | Finite model; disjoint Borel/finite target and failure sets |
| M7 | Action-set, failure-set, horizon, and Bellman-operator monotonicity | CLOSED | Components not named in the comparison remain fixed |
| M8 | Safer-state monotonicity | CLOSED | Only under the stated ordered-coupling and action-matching assumptions |
| M9 | Shadow/enforced pathwise wedge identity | CLOSED | Coupled paths satisfying the stated accounting equations, up to first failure/stopping; not post-default recovery accounting |
| M10 | Passive distance and shadow law are insufficient in general | CLOSED | Constructive one-period counterexample |
| M11 | Exact Borel Markov selector | CLOSED CONDITIONALLY | Standard Borel state; compact action; measurable compact-valued feasible correspondence; setwise action-continuous kernel |
| M12 | Robust Bellman recursion for \(\inf_\pi\sup_\nu\) ruin probability | CLOSED | Finite horizon/state/actions; nonempty finite or compact-polytope local ambiguity sets; nature observes actions; state-action rectangularity |
| M13 | Deterministic Markov robust defense and attaining nature selector | CLOSED | Same scope as M12; the nature selector attains the worst case against the Bellman-minimizing controller |
| M14 | Nominal value is bounded above by robust value | CLOSED | Nominal kernel belongs to every local ambiguity set; otherwise components unchanged |

“Closed conditionally” means the theorem is proved under its assumptions; it
does not mean a proposed empirical model satisfies them.

---

## 2. Definition locks required before implementation

These choices must be frozen for a given experiment. Changing one changes the
risk object.

### D1. Failure event

Specify separately:

- economic survival threshold;
- legal default;
- unmet margin call;
- mandate or leverage breach;
- missed redemption or liability payment;
- whether a temporary breach is absorbing; and
- event chronology within each time step.

Report sensitivity to each component. A composite failure label may not be
silently modified after results are observed.

### D2. Wealth accounting

Give a self-financing ledger that reconciles:

- marked positions;
- cash;
- collateral ownership versus encumbrance;
- borrowing and repayment;
- variation and initial margin;
- haircuts;
- execution and market-impact costs;
- collateral transformation;
- redemptions and liabilities; and
- default/recovery values.

The wealth coordinate and resource coordinates must not double count collateral
or funding. Every transition should pass a pathwise balance-sheet identity.

### D3. Action chronology and information

For each action, state exactly what is known when it is selected. A policy must
not use next-period returns, future margin changes, future redemptions, or
future liquidity unless those quantities are contractually known at decision
time. Scheduled events and perfect foresight must be distinguished.

### D4. Admissible-policy class

Freeze whether policies may:

- short or use derivatives;
- pre-fund;
- transform collateral;
- draw committed versus uncommitted lines;
- delay settlement;
- breach a soft mandate at a penalty;
- liquidate at endogenous size-dependent cost; and
- use randomized actions.

Unrealistic control authority biases minimum ruin probability downward.

### D5. Initial condition

Never report \(\mathcal R_T(w)\) without the nonportfolio initial state. At a
minimum disclose funding headroom, collateral location and eligibility,
liability schedule, liquidity state, and market regime. The same portfolio can
have different values in different resource states.

---

## 3. Continuous-state and infinite-horizon extensions

### C1. Weaker continuity assumptions

`THEORY.md` uses setwise continuity in actions because it safely handles the
indicator terminal cost. A practically useful continuous model may only have
weakly continuous kernels.

**Obligation:** establish one of the following:

1. open failure sets and lower-semicontinuous value recursion suitable for
   minimization;
2. an equivalent augmented-state formulation with a continuous terminal cost;
3. existence of universally measurable \(\varepsilon\)-optimal selectors; or
4. a counterexample showing exact selectors need not exist and an explicit
   approximation policy.

Do not cite weak continuity alone as sufficient for an exact optimal selector
with a discontinuous hitting indicator.

### C2. Discretization error

**Obligation:** for any grid implementation, provide an error statement of the
form

\[
\sup_{s\in K}|V_t^{\Delta}(s)-V_t(s)|\le \varepsilon(\Delta)
\]

on a stated compact set \(K\), or explicitly label the grid solution as an
uncontrolled approximation. Required ingredients may include kernel
approximation in total variation or Wasserstein distance, boundary regularity,
and stability of feasible correspondences.

Near a hard failure boundary, convergence can be nonuniform. That case needs a
separate bound or conservative outer approximation.

### C3. Infinite horizon

For \(T=\infty\), the undiscounted reachability Bellman equation can have
multiple fixed points.

**Obligation:** identify the reachability value as the least nonnegative fixed
point, prove convergence of finite-horizon values, and state conditions for an
optimal stationary policy. Do not import discounted-MDP contraction arguments
into an undiscounted hitting problem.

### C4. Continuous time

**Obligation:** specify controlled jump-diffusion or piecewise-deterministic
dynamics, the admissible intervention class, and the exact boundary condition.
Prove the dynamic programming principle before writing an HJB or
Hamilton-Jacobi variational inequality. Establish comparison/uniqueness for the
chosen viscosity-solution class.

---

## 4. Uncertainty, partial observation, and strategic feedback

### U1. Model uncertainty beyond the proved rectangular finite model

The robust finite-state primitive now proved in `THEORY.md` is

\[
\inf_{\pi}\sup_{\nu\in\mathfrak N}
\Pr^{\pi,\nu}(\tau_F\le T),
\]

for state-action rectangular local ambiguity sets. The following remain open:

1. construction and coverage validation of the local ambiguity sets;
2. continuous-state selector and approximation results;
3. ambiguity coupled across dates, states, or actions;
4. nature that does not observe the realized control;
5. alternative timing or information structures; and
6. any equality between \(\inf_\pi\sup_\nu\) and
   \(\sup_\nu\inf_\pi\).

**Obligation:** for nonrectangular ambiguity, either augment the state with the
remaining ambiguity budget/information needed to restore rectangularity or
derive a different time-consistent recursion. Retain the order
\(\inf_\pi\sup_\nu\) unless a minimax theorem is proved for the exact policy
spaces and information structure. An ambiguity set selected after seeing
crises is not a valid robustness test.

### U2. Partial observation

Liquidity, dealer capacity, collateral reuse, and future haircut states are not
fully observed.

**Obligation:** specify an observation kernel and derive the belief-state MDP.
Prove that the filter is well defined and that the belief is a sufficient state.
Compare full-information value, implementable belief-policy value, and a simple
observable policy. The full-information value is a lower bound on achievable
ruin probability, not an implementable result.

### U3. Endogenous market impact

A single investor's action can change execution prices, liquidity, margin, and
other agents' actions.

**Obligation:** distinguish:

- exogenous state-dependent costs;
- own-action-dependent transition kernels;
- simultaneous strategic response by other agents; and
- aggregate fire-sale feedback.

For the last two, prove existence (and address multiplicity) of the equilibrium
or mean-field fixed point used by the transition model. A reduced-form kernel
may be used, but then equilibrium language is prohibited.

The repository's reduced-form margin/flow diagnostic must be run from multiple
initializations. Multiple attracting roots, failed basins, local response
slopes, and the reporting selection convention must be disclosed. A single
iteration result is not evidence of a unique equilibrium.

### U4. Nonstationarity and policy deployment

**Obligation:** test whether use of the defense policy changes the calibrated
kernel. At institutional scale, the Lucas-critique analogue is direct: market
impact and counterparties react to the policy. Provide capacity bounds and
policy stress tests under adverse liquidity response.

---

## 5. Structural properties that must not be assumed

### S1. Convexity and coherence

Hitting probabilities with discrete constraints and nonlinear impact are not
generally convex in positions, cash, or policy mixtures. Reachability Risk has
not been shown to be a coherent monetary risk measure.

**Obligation before any such claim:** define the space on which the proposed
risk functional acts and prove monotonicity, translation behavior,
subadditivity, and positive homogeneity—or state exactly which axioms fail.

### S2. Law invariance

The framework is intentionally not determined by the shadow return law.
Therefore law invariance with respect to terminal or pathwise shadow returns is
neither expected nor desirable.

**Prohibited claim:** “Reachability is a better law-invariant tail measure.” It
is a controlled state/process functional.

### S3. Wealth monotonicity

More marked wealth need not imply lower risk unless it also preserves or
expands feasible actions and produces stochastically safer transitions.

**Obligation:** verify the ordered-coupling conditions in Proposition 6 for the
specific accounting and constraint system. In particular, wealth financed by
short-term liabilities may worsen future margin exposure.

### S4. Diversification and aggregation

No subadditivity or portfolio-aggregation theorem has been proved. Two
individually viable books can compete for the same funding or collateral and
be jointly nonviable.

**Obligation:** model shared resource constraints before claiming portfolio
diversification in Reachability Risk.

---

## 6. Numerical verification obligations

### N1. Exact finite-model solver

For a small enumerated system, implement independent exhaustive policy
enumeration and Bellman backward induction. They must agree to machine
precision on:

- every state and time;
- the optimal value;
- at least one optimal action; and
- the viability kernel.

Include tests for already-failed states. The current exact solver assumes every
safe state has a nonempty action set and rejects an empty set; a modeled
no-feasible-action cemetery transition remains an adapter obligation rather
than an implemented feature.

### N2. Pathwise accounting tests

On every simulated path verify:

\[
\widehat W_t-\widetilde W_t
=\sum_{j<t}
\left[(q_j^{+}-\bar q_j)^\top R_{j+1}-D_j\right]
\]

must include the implemented differential cash/funding carry and execution
terms exactly as specified in Proposition 7; the abbreviated display above is
valid only when the enforced and reference cash accounts/rates coincide.
Verify the full identity only through the first failure/stopping time unless a
post-default recovery ledger is implemented. Inject deliberately inconsistent cash/collateral
updates and require the ledger validator to reject them.

### N3. Counterexample regression tests

Encode both counterexamples from `THEORY.md`. Require:

\[
V_0^A=0,\qquad V_0^B=1,
\]

despite identical shadow laws and passive metrics. These are foundational unit
tests, not demonstrations of empirical relevance.

### N4. Policy leakage tests

Shift every future shock, margin call, and liquidity variable by one step. Any
performance change that reveals future information in the action must fail the
build.

### N5. Rare-event estimation

If ruin probabilities are below ordinary Monte Carlo resolution, use a stated
rare-event method and validate it against exact finite-state cases. Report
likelihood-ratio variance, effective sample size, confidence intervals, and
failure of estimator diagnostics. A point estimate of zero is not evidence of
zero risk.

### N6. Optimization verification

For approximate dynamic programming or reinforcement learning, report both:

- a lower bound on achievable ruin probability, if valid; and
- the actual out-of-sample ruin probability of the implementable policy.

Training loss is not a value-function certificate. Any claimed bound must be
proved under the deployed transition model.

### N7. Robust-recursion verification

For a small finite model with polyhedral ambiguity sets:

- solve every inner kernel maximization both by vertex enumeration and linear
  programming;
- enumerate deterministic controller policies and admissible rectangular
  nature selections independently;
- verify equality with robust backward induction;
- verify \(V^0\le\overline V\) when the nominal kernel is included; and
- enlarge ambiguity sets and verify the robust value does not decrease.

Add a deliberately nonrectangular ambiguity budget and require the rectangular
solver to reject it rather than silently paste locally incompatible kernels.

---

## 7. Identification and data obligations

### I1. Constraint data

Identify point-in-time:

- margin schedules and intraday calls;
- haircut and collateral-eligibility rules;
- committed funding terms and covenants;
- mandate constraints;
- redemption schedules;
- settlement lags; and
- emergency interventions.

Backfilling today's rules into historical crises is prohibited unless labeled
as a counterfactual stress test.

### I2. Liquidity and dissipation

Estimate execution and funding transitions conditional on state, size, and
urgency. Separate average transaction cost from tail depletion and recovery.
If XPD/TDP supplies a cost kernel, it must pass incremental tests against
spread, ADV, volatility, Amihud, OFI/VPIN, turnover, and standard nonlinear
impact models.

### I3. Policy counterfactual

Historical records show what institutions did, not what the optimal admissible
policy would have done.

**Obligation:** support counterfactual policy evaluation through a credible
structural model, randomized/simulated environment, or valid off-policy
identification. Simple backtesting of the computed action through observed
prices assumes away policy impact and selection.

### I4. Failure labels

Ruin, forced sale, bailout, mandate breach, and temporary liquidity stress are
different outcomes. Define the label before fitting and report inter-source
disagreement. Government or sponsor intervention must be modeled as a funding
action or external state transition, not silently treated as organic survival.

---

## 8. Decisive empirical comparison and kill gate

The core empirical question is not whether a sophisticated model produces
interesting scenarios. It is whether active controlled reachability adds
out-of-sample information beyond passive proximity and standard stress tools.

### Locked model ladder

Compare, with the same point-in-time inputs and splits:

1. **Passive boundary distance:** wealth/funding/collateral headroom only.
2. **Passive stochastic stress:** no active policy; same transition model.
3. **Myopic feasible defense:** minimizes one-step breach probability or cost.
4. **Full reachability:** multistep admissible policy using the Bellman value.
5. **Ablations:** no liquidity feedback, no collateral network, no funding
   feedback, linear cost only, and shuffled constraint timing.

### Primary endpoint

Use predeclared failure events and proper probabilistic scores, including
log-loss or Brier score, calibration error, and precision-recall at operational
thresholds. Also report whether recommended actions were executable and whether
the model understates realized execution/funding costs.

### Scientific kill condition

Downgrade the control thesis if, on sealed out-of-sample episodes, passive
distance or passive stochastic stress matches full reachability within a
predeclared equivalence margin on:

- failure prediction;
- calibration;
- decision loss; and
- actionable intervention quality.

If full reachability wins only because it receives richer point-in-time inputs,
repeat the comparison with identical information sets. If the win disappears,
the contribution is data, not active control.

### Mechanism-identification requirement

For the control layer to survive, at least one predeclared route-topology test
must hold: states matched on shadow law, passive distance, and information set
but differing in feasible defense routes must have materially different future
failure incidence in the direction predicted by the model. The finite
counterexample proves possibility, not occurrence in markets.

---

## 9. Product and governance obligations

Before an “Enforced-Wealth Risk Engine” can issue a recommendation, its output
must validate against the sole versioned contract in
`schemas/audit.schema.json` and the semantic validator in
`reachability_risk.audit`. The schema/validator freeze the exact failure and
hard-constraint semantics, time grid, units, policy and ambiguity classes,
probability identities or sensitivity intervals, action capacity and cost,
attribution, warnings, and refusal behavior. No prose-level JSON example is an
alternative interface.

The success probability must equal \(1-V\) only when “success” means survival
through the same horizon. If success instead means reaching a recovery target,
the canonical survival-complement field must not be reused; report the distinct
reach-avoid value \(J\) in a future versioned extension.

Every recommendation must include a no-action baseline, feasibility evidence,
capacity, estimated cost, uncertainty, and the first constraint that becomes
binding under adverse sensitivity.

---

## 10. Claims prohibited until separately established

- “All conventional risk measures observe only shadow wealth.”
- “Reachability dominates VaR/ES/stress testing.”
- “The optimal policy is executable.”
- “The state is Markov.”
- “The transition law is causal.”
- “The robust ambiguity set has valid statistical coverage.”
- “The robust Bellman value equals a nature-first game value.”
- “Rectangular and nonrectangular ambiguity are interchangeable.”
- “More wealth always lowers Reachability Risk.”
- “Reachability Risk is convex/coherent/subadditive.”
- “Substrate dissipation is the true execution-cost law.”
- “The continuous-market solver converges because the grid solver does.”
- “The framework is the first or most revolutionary concept in finance.”

The allowed theoretical claim is narrower and already meaningful:

> Given a specified enforced state process, admissible defense correspondence,
> pathwise failure set, and controlled transition kernel, minimum finite-horizon
> ruin probability is a reachability value. It has an exact Bellman recursion,
> an optimal deterministic Markov defense in the finite model, and a viability
> dual. Under finite state-action rectangular ambiguity, the corresponding
> \(\inf_\pi\sup_\nu\) value has an exact min-action/max-kernel recursion.
> Shadow-path statistics do not determine either value in general.

---

## 11. Advancement gates

| Gate | Required evidence | Failure interpretation |
|---|---|---|
| G0 — Accounting | Pathwise balance sheet and wedge identity always reconcile | Model is not economically defined |
| G1 — Solver | Exhaustive enumeration equals Bellman solution | Implementation invalid |
| G2 — Information | No look-ahead; point-in-time constraints and data | Policy value contaminated |
| G3 — Route mechanism | Matched states with different routes have predicted outcome differences | Route topology not identified |
| G4 — Control ablation | Multistep value beats myopic and passive models at equal information | Control layer is decorative |
| G5 — Cost realism | Actions survive tail execution/funding costs and capacity | Optimal policy infeasible |
| G6 — Robustness | Conclusion survives plausible kernel/constraint uncertainty | Value is model-fragile |
| G7 — External validation | Sealed institutions/episodes reproduce calibration and decision benefit | No product-grade evidence |
| G8 — Prior art | Formal comparison establishes the actual surviving contribution | Novelty claim prohibited |

No commercial or field-level claim should precede G7 and G8. Mathematical
closure at G1 is necessary, not sufficient.
