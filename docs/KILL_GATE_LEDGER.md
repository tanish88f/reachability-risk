# Kill-Gate Ledger

This ledger is part of the method. A claim remains open until its gate has evidence; elegance does not close a gate.

| ID | Claim | Required test | Pass evidence | Kill or downgrade condition | Status |
|---|---|---|---|---|---|
| K0 | The formal risk object is well-defined | Explicit state, action correspondence, kernel, failure set, policy class, horizon | Bellman recursion and existence proof under stated assumptions | Undefined actions, circular margin equations, or inaccessible failure convention | CLOSED — finite nominal and rectangular-robust models only |
| K1 | Solver is correct | Hand-solvable MDPs, exhaustive policy enumeration, probability invariants | Exact agreement within numerical tolerance | Any reproducible mismatch | CLOSED — tiny finite worlds; approximation solvers remain open |
| K2 | Shadow risk is insufficient in general | Paired-state counterexample with equal shadow process and different constraints/routes | Different controlled failure values under identical shadow law | No valid counterexample under locked definitions | CLOSED — theorem/counterexample, not prevalence |
| K3 | Active control has incremental value | World A and D versus calibrated passive metrics and fixed policies | Lower held-out decision loss and correct mechanism ablations | No improvement within equivalence margin | PARTIAL — abstract strategic MDP and separate mechanism regressions pass; integrated A/D and held-out tests are open |
| K4 | Method abstains when control is irrelevant | Worlds B and E | Enforced equals shadow; inaction/fixed optimum; no spurious gain | Artificial intervention benefit | PARTIAL — decorative-action null and no-intervention ledger equality pass; full wealth-only complete-market reduction is open |
| K5 | Results survive model error | Perturbed transition, impact, margin, and capacity parameters | Robust/conservative policy retains value and reports uncertainty | Nominal result reverses under modest perturbation | PARTIAL — adversarial vertex world passes; calibration/sensitivity open |
| K6 | Each absorbed component earns inclusion | Component ablations | Predictable deterioration when a causal component is removed | No effect from removal | PARTIAL — route, capacity, and feedback regressions pass separately; no integrated route/funding/collateral action adapter yet |
| K7 | Passive distance is not equally explanatory | Frozen historical/realistic evaluation with equivalence test | Reachability improves proper score and decision value beyond margin | Passive metric is equivalent or better | **FAILED (single-route retail)**; **PARTIAL (multi-route pension)** — see §K7 and §K12 |
| K8 | Probabilities are calibratable | Walk-forward reliability and proper scores | Stable calibration with uncertainty | Persistent miscalibration or crisis-only fit | **FAILED in both domains tested** — see §K8 and §K12 |
| K9 | Novelty claim survives prior art | Primary-source collision and claim chart | Narrow contribution not already disclosed | Core is a relabeling of stochastic reachability/stress testing | DOWNGRADED — bare primitive is prior art; joint integration remains candidate |
| K10 | Product output is decision-safe | Data contract, provenance, uncertainty, refusal modes | Every recommendation traces to constraints/actions/scenarios | False precision or untraceable advice | PARTIAL — canonical schema plus semantic refusal validator implemented; operator, security, and production validation open |
| K11 | Model-minus-market ruin gap is tradable | Walk-forward option overlay against static and passive rules, after costs | Dynamic rule beats both, Sharpe survives multiplicity | Dynamic rule does not beat both baselines | **FAILED** — see §K11 below |
| K14 | Enforced survival ranks real institutions better than supervisory scalars | AUC and nested tests on 180,697 US bank-quarters against 226 real failures | Beats the best scalar where powered, and adds to the full baseline set | Neither | **FAILED** — see §K14 below |
| K13 | The measure is axiomatically well behaved | Exhaustive search of the solved state grid for violations of monotonicity, convexity, quasi-convexity, scale invariance, and merger subadditivity | Coherence axioms hold, or the failures are economically negligible | Convexity or quasi-convexity fails materially | **SPLIT** — monotonicity and scale invariance hold exactly; convexity fails materially; see §K13 |
| K12 | Reachability beats passive distance when the boundary is multi-dimensional | Within-date and per-scheme tests on a hedged pension scheme with route-dependent defence | Incremental information beyond route-aware headroom, and lower decision loss | No margin above the single-route benchmark | **PARTIAL** — cross-sectional yes, timing no; see §K12 below |

## K7 — closed against the framework, in the retail margin domain

**Test.** 1,043 weekly decision dates, 2005-01-07 to 2024-12-31, on a
representative three-times-levered retail margin account. The candidate
regressors were the robust and passive reachability values and three
model-minus-market gap definitions. The restricted baseline contained log VIX,
the VIX term slope, the CBOE SKEW index, trailing realized volatility, and the
passive distance to the maintenance boundary. Targets were the forward 21-day
minimum return, the realized forced-liquidation indicator, and the realized
convexity payoff.

**Result: fifteen of fifteen gates failed.** Incremental in-sample `R²` never
exceeded 0.018 and no HAC t-statistic reached 1.6. Out-of-sample `R²` against
the restricted model was **negative in every single case**, from -0.005 to
-3.50, and Clark-West never rejected the nested null. Adding the reachability
value to a model that already knows implied volatility and passive
distance-to-boundary made forecasts *worse*, not better.

The decision-value comparison agrees. On an identical option overlay with
identical prices and costs, the passive distance-to-margin heuristic returned a
Sharpe ratio of 0.486 against the enforced-gap rule's 0.343, removed 8.4 points
of maximum drawdown against the gap rule's *addition* of 6.6, and on the levered
book finished at 8.32 times equity against 4.46 with fewer forced liquidations.

This is the ledger's stated kill condition — "passive metric is equivalent or
better" — met unambiguously. Evidence: `docs/ALPHA_RESULTS.md` §4, §7, §8.

**Scope of the kill.** This closes K7 negatively for *this* domain: a single
levered retail account whose only enforcement channel is a volatility-responsive
maintenance requirement and whose only defense is capacity-limited
deleveraging. In that structure the cushion is a one-dimensional sufficient
statistic, and a scalar passive distance is therefore very close to a sufficient
statistic too. It does not close K7 for institutions whose binding constraints
are multi-dimensional and route-dependent — collateral eligibility chains,
committed funding covenants, settlement latency, redemption gates — where the
K2 counterexample's mechanism has room to operate. That remains open and now has
a sharper prior against it.

## K8 — closed against the framework, in the retail margin domain

Realized forced-liquidation rate over 1,043 weekly windows: **2.30%**.

| Forecast | Mean | Brier | Brier skill vs climatology | Reliability | Resolution |
|---|---|---|---|---|---|
| Model, passive policy | 0.0689 | 0.0284 | **-0.265** | 0.0102 | 0.0042 |
| Model, robust optimal defense | 0.0495 | 0.0239 | **-0.061** | 0.0039 | 0.0029 |
| Option-implied | 0.0205 | 0.0196 | **+0.130** | 0.0011 | 0.0040 |

The model's passive ruin probability overstates the realized breach rate by
threefold and scores *worse than climatology* on a proper scoring rule. Its
reliability exceeds its resolution, which is the formal statement that the
miscalibration outweighs the discrimination. The kill condition "persistent
miscalibration" is met.

The comparison row is the uncomfortable one: the option-implied probability, a
three-moment surrogate fitted to two published index levels, is the only
forecast in the table with positive skill and is roughly an order of magnitude
better calibrated than the engine. Evidence: `docs/ALPHA_RESULTS.md` §5.

## K11 — the alpha hypothesis is not supported

Six of seven pre-registered conditions failed. The dynamic gap rule lost to both
baselines after costs (Sharpe 0.343 against 0.463 and 0.486), came nowhere near
the 1.5 target, did not survive the multiplicity charge (deflated Sharpe
probability 0.533 across 20 evaluated configurations), and its shortfall against
the static hedge was not distinguishable from chance in a paired stationary
bootstrap (p = 0.897 in its favour, i.e. decisively against it).

The one condition that *passed* is the interesting one: the volatility complex
explains only `R² = 0.373` of the gap, so 79% of its standard deviation is
genuinely orthogonal to implied volatility, realized volatility, the term
structure, skew, and passive distance. The signal is not a relabelled volatility
signal. It is new information that is worthless for this purpose — and, in the
2008 crisis, actively harmful, because it reads expensive insurance as a reason
to stop owning insurance.

**Look-ahead, survivorship, and snooping controls.** Panel rows recomputed from
data physically truncated at their own timestamp differed by at most `1.8e-15`.
All inputs are published index levels that are never restated, so there is no
survivorship filter. The trial count is declared in
`src/reachability_risk/alpha/config.py` and charged through a deflated Sharpe
ratio; post-hoc variants are reported in a separate, explicitly labelled table
and are excluded from the verdict.

## K12 — the multi-route re-run: cross-sectional yes, timing no

**The prediction under test.** The write-up of the retail study stated that the
reachability value should beat a passive distance statistic *by a margin that
grows with the number of independently binding constraints*, and that a margin
of zero in a multi-route institution would kill the joint-integration thesis
rather than narrow it.

**Test.** 1,043 weekly decision dates, 2005-2024, on ten hedged UK pension
schemes: two route topologies at five collateral buffers, 10,430 rows. The
schemes' enforcement boundary has three coordinates — posted collateral, a
settlement pipeline of cash already requested but not yet arrived, and a hedge
mandate — and their defence runs through repo, outright gilt sale, listed
equity, and a pooled fund with a notice period. At any fixed buffer the two
topologies hold **identical total liquid assets** and **identical yield
headroom**, differing only in how much of that liquidity settles next step
rather than two steps later.

**The counterexample is instantiated, not merely asserted.** Their *passive*
ruin probabilities are identical to machine precision, because the passive
policy draws on no route at all. Their *controlled* ruin probabilities differ:
0.0415 against 0.0509 nominal, 0.0761 against 0.0992 robust, averaged over the
sample. The realized outcome differs too — a 1.05% versus 1.73% breach rate
under the benchmark operational waterfall. This is `THEORY.md` §K2 measured on
real data rather than constructed.

### What passed

**Within-date: 12 of 12 gates, against 0 of 15 in the retail domain.** With
every variable demeaned by its own date — removing yield level, yield
volatility, regime, and every other common driver — the reachability value adds
information beyond a restricted baseline that *already contains* a route-aware
headroom distinguishing the two topologies. Best incremental `R²` is 0.0343
(partial `R²` 0.0385) with HAC t-statistics up to 16.7, against a retail
benchmark of 0.0182 with nothing significant. The predicted margin exists and it
is roughly twice the single-route benchmark.

### What failed

**Per-scheme time series: 1 of 120 gates.** Median out-of-sample `R²` against
the restricted model is negative for every candidate (-0.026 to -0.056). For a
*fixed* balance sheet, reachability still adds no out-of-sample information
about *when* trouble arrives. This is the retail result reproduced exactly.

**Decision loss at a 25× breach cost.** A reachability-driven de-risking policy
catches more breaches than the best passive rule (107 of 137 against 93) but
triggers on 24.1% of decisions against 14.9%, and at that price the passive rule
wins, 0.2541 against 0.3129 per decision.

**Calibration (K8) fails again, and worse.** Against a realized 1.31% breach
rate the model forecasts 5.6% to 12.7%, with Brier skill of -0.59 to -2.29. The
same failure mode as the retail study: a trailing-window kernel overstating
near-term downside.

### The number that decides it

The two decision-loss policies cross over at a **break-even breach cost of
69×** for the nominal value and 83× for the robust one. A scheme that believes a
forced unwind of its liability hedge into a dislocated gilt market costs more
than about seventy weeks of pre-emptive de-risking should prefer the
reachability signal; one that believes it costs less should not. September 2022
is the case that makes that ratio arguable rather than obviously small, and the
full loss curve across breach costs is in `docs/LDI_RESULTS.md` §5.2 so a reader
can substitute their own number.

### Status

K12 is **PARTIAL**, and the split is clean enough to state as a rule. The
enforced-wealth reachability value earns its cost as a **cross-sectional**
instrument — ranking balance sheets whose liquidity sits behind different
settlement lags, which no scalar headroom statistic can do — and does not earn
it as a **timing** instrument, in either domain tested. The joint-integration
thesis of `NOVELTY_BOUNDARY.md` survives, narrowed to that use.

## K13 — the coherence question, settled

`NOVELTY_BOUNDARY.md` §7.8 banned calling the reported probability a coherent
risk measure on the general ground that an exit probability *need not* satisfy
the axioms. `run_axiom_probe.py` replaces that prohibition with an exhaustive
search of the solved multi-route state grid, with every mixed and merged balance
sheet constructed to land exactly on a grid point so that snapping cannot
manufacture a violation.

| Axiom | Result | Worst violation |
|---|---|---|
| Monotonicity in resources | **holds exactly** | `0` over 4,050 comparisons |
| Scale invariance | **holds exactly** | `0` |
| Cash invariance | fails structurally | marginal value of collateral spans `0` to `15.45` per unit |
| Convexity in the state | **fails** | `0.0908` |
| Quasi-convexity in the state | **fails** | `0.0178` |
| Merger convexity | **fails** | `0.0107` |
| Merger quasi-convexity | fails marginally | `7.1e-05` |

**The coherence programme is closed.** Cash invariance is not available to a
quantity bounded in `[0, 1]`, and convexity fails by margins that are
economically large. Path 3 as originally framed — prove the measure satisfies
the coherence axioms — is not a research task; it is a contradiction, and the
numbers above are the proof.

**The failure is not VaR's failure.** Two questions separate cleanly. Mixing
*positions* at a fixed route topology violates quasi-convexity by 0.0178 on
probabilities of order 0.2: a balance sheet halfway between two viable ones can
be worse than either, because the two were viable for incompatible reasons — one
holds enough collateral to absorb the call outright, the other has cash arriving
in time, and halfway has neither. Pooling *whole balance sheets*, which adds
route capacity as well as collateral, violates it by only `7.1e-05` on
probabilities of order 0.002. So the measure does not systematically punish
diversification, which is the specific defect that disqualified VaR; it does
punish averaging.

**What survives is exactly what an ordering needs.** Monotonicity in resources
holds with a worst violation of exactly zero across the whole grid, and scale
invariance holds to the last bit — the measure is a pure function of
balance-sheet structure and not of institution size, which a money-denominated
measure has only by convention. The defensible positioning is therefore a
**monotone, scale-free complete preorder on balance sheets**, not a coherent risk
measure. That is a weaker claim, a true one, and precisely the use the empirical
studies found it good for.

Evidence: `docs/AXIOMS.md`, `reports/axiom_probe.json`.

## K14 — the supervisory cross-sectional claim, tested on real failures

The two earlier studies narrowed the engine to a cross-sectional instrument.
This is that claim tested where it should be strongest: every FDIC-insured
institution above 300 million dollars in assets, 2005-2024, **180,697
bank-quarters, 4,584 banks, 226 real failures**, scored by a run-survival model
with **zero fitted parameters**. Nothing was estimated on the panel, so nothing
could be overfitted to the failures being predicted.

**The mechanism is real and visible.** Silicon Valley Bank at 2022Q4 and a twin
holding the same securities book classified entirely as available-for-sale have
*identical* passive ruin probabilities — the passive policy draws on no route —
and robust ruin probabilities of 0.902
against 0.099.
Same capital, same cash, same uninsured funding, same securities-to-assets. This
is the `THEORY.md` counterexample on the most examined balance sheet of the decade.

**It is worth nothing out of sample.**

| Era | Distinct failures | Best scalar AUC | Reachability AUC |
|---|---:|---:|---:|
| credit wave 2006-2013 | 217 | 0.919 | 0.523 |
| quiet 2014-2018 | 7 | 0.990 | 0.592 |
| liquidity wave 2019-2024 | 4 | 0.980 | 0.920 |

Where the sample has power the model is close to chance, and that was predicted
in advance: the 2008-2011 wave was credit losses on commercial real estate and
this is a liquidity model. Where the mechanism applies the model reaches an AUC
of 0.920 — and the era contains
**4 distinct failures**, so it
establishes nothing in either direction. It also loses there to uninsured deposit
share, one of its own two ingredients, by
0.060 of AUC.

**The well-powered test is unambiguous.** Within-quarter nested regression on
177,469 observations against the full baseline set: incremental
`R²` of 1.99e-06, Wald p-value 0.639.
No era rejects. The score adds nothing to the scalars a supervisor already
computes.

**What this settles.** The pension study's within-date margin came from schemes
constructed to differ *only* in settlement lag, so the reachability value was the
sole carrier of that information. On real banks, whose lag structure is summarised
well enough by uninsured share, held-to-maturity share, and capital, the dynamic
program adds nothing on top. The interaction the engine captures exists — the
twin experiment proves it — but it is not worth anything beyond the linear terms.

Evidence: `docs/BANK_RESULTS.md`, `reports/bank_results.json`.

## Claim discipline

- A mathematical proof can close K0–K2 for the formal model; it cannot close K3–K10 by itself.
- Synthetic experiments can close implementation gates and identify mechanisms; they cannot establish real-world prevalence.
- Historical case studies can illustrate enforcement dynamics; only prospective or genuinely held-out evaluation can support calibrated operational claims.
- “Revolutionary” is not a testable project input. It is a possible retrospective assessment after novelty, validity, and usefulness survive.

The machine-readable proof/mechanism regressions supporting these statuses are
in `reports/constructed_world_results.json`. Its aggregate flag is deliberately
named `all_implemented_regressions_pass`; it is not a claim that all synthetic
worlds in `EMPIRICAL_PROTOCOL.md`, K7, or K8 have passed.
