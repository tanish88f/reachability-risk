# Evidence Ledger

**Frozen run:** seed 2026, 20,000 Monte Carlo paths  
**Machine-readable output:** `reports/constructed_world_results.json`  
**Artifact schema:** `constructed-worlds/1.0.0`  
**Implementation SHA-256:** `36f483cba07a811a443e8ecf75197464a9d9112ac3efc884f78eaa7d29cf5956`
**Superseded fingerprint:** `5573aae72a39855adb9bd13c944f8901d8ab36cf3e1416b79ad200e299d93106`, before `axioms.py` was added to the package root. Every field of the scientific payload is bit-identical across the two; only the package fingerprint moved, which is what a package fingerprint is for.  
**Runtime:** CPython 3.13.7, NumPy 2.2.6, macOS arm64, little-endian  
**Status:** synthetic/proof-regression evidence only

## 1. What is mathematically closed

Under the assumptions stated in `THEORY.md`:

- the finite-horizon, finite-state controlled ruin probability satisfies the exact Bellman recursion;
- an optimal deterministic Markov defense exists;
- survival viability is exactly one minus minimum ruin probability;
- recovery-before-ruin is an exact reach-avoid recursion;
- larger defensive action sets cannot worsen the modeled optimum;
- the shadow/enforced wealth wedge has an exact pathwise accounting identity;
- identical shadow law and passive boundary distance do not determine controlled reachability;
- under state-action rectangular finite/polytope ambiguity, the robust value satisfies the stated min-max Bellman recursion, with controller and nature Markov selectors;
- the nominal value is no greater than the corresponding robust value.

These are conditional mathematical statements. They do not establish model calibration, real-world action availability, novelty, or product usefulness.

## 2. Independent numerical checks

The nominal solver was checked against exhaustive enumeration of 36 deterministic Markov policies in the strategic world. The maximum discrepancy over every state and time was exactly `0.0` in the frozen run.

The robust solver is separately tested against exhaustive enumeration of controller policies and adaptive rectangular nature selectors. Singleton ambiguity reduces exactly to the nominal solver.

The test suite also covers input validation, absorbing ruin, all encoded constraint families, non-anticipation interfaces, seeded common random numbers, route capacity/deadline behavior, feedback convergence reporting, invalid probability kernels, immutable policy tables, and audit-contract refusal semantics. The frozen JSON's scientific payload is checked by exact regeneration; runtime provenance is validated separately so a different supported Python/platform label is not itself treated as a scientific mismatch. Its hashes bind the report to the source package and configuration, not to a Git commit or to empirical truth.

## 3. Constructed-world results

### A. Insufficiency counterexample

Two systems have the same initial passive boundary distance and the same deterministic shadow ruin probability of `1.0`. With a liquidation route the exact minimum ruin probability is `0.0`; without that route it is `1.0`.

**What it proves:** passive shadow information is insufficient in general.  
**What it does not prove:** that route state is material often enough in real institutions to improve a product.

### B. Strategic pre-funding world

| Policy | Failure probability |
|---|---:|
| Dynamic reachability optimum | 0.1376 |
| One-step/myopic control | 0.2725 |
| Passive hold | 0.5125 |

The dynamic optimizer pre-funds even though the myopic controller holds, because pre-funding has a higher immediate modeled failure cost but creates a safer continuation state.

**What it proves:** the abstract finite-state solver can select an intertemporal action for continuation value and beat its designed baselines in a world built for that mechanism.  
**What it does not prove:** those probabilities or effect sizes describe a real portfolio.

### C. Decorative-control world

The optimal and passive values are both `0.19`, matching the analytic two-period failure probability (1-0.9^2). The solver does not manufacture value when every action has the same transition law.

### D. Frictionless no-intervention reduction

Across 20,000 paths, enforced and shadow wealth agree exactly in a zero-cost,
zero-redemption, common-return world under the no-intervention policy. The
maximum absolute ledger gap and both sampled failure probabilities are `0.0`.

**What it proves:** the implemented accounting system reduces to its shadow
ledger in this declared null.  
**What it does not prove:** a complete-market reduction for arbitrary controls.

### E. Model-error world

The nominal model chooses `prefund` with modeled failure probability `0.05`. Under the declared adverse kernel that policy fails with probability `0.50`. Rectangular robust control chooses `delever`, whose adverse failure probability and robust value are `0.12`.

**What it proves:** nominal optimization can reverse under a constructed misspecification and the robust solver responds correctly to the declared ambiguity set.  
**What it does not prove:** the ambiguity set is calibrated or that robust control will dominate under unknown real misspecification.

### F. Route topology

With identical gilt inventory and cash demand, the open route delivers all `7.0` units at cost `0.07`; the constrained route delivers `3.0` and leaves `4.0` unmet by the deadline. This is an executable capacity/delay distinction inside the standalone one-for-one route model, not an integrated portfolio action adapter.

### G. Margin-liquidity response map

The no-feedback cure requires a modeled pro-rata liquidation fraction of approximately `0.4242953`. Under the declared depth-depletion/margin response map, the selected self-consistent fraction is approximately `0.7594384`; the cure is capacity-feasible, the fixed-point residual is `0.0`, and the ledger gap is approximately `8.28e-09`. A separate multiplicity probe finds two attracting equilibria (`0.0` and approximately `0.4245035`) and emits an explicit warning that selection is convention-dependent.

This is a standalone reduced-form diagnostic, not a proved market equilibrium or an integrated transition in the finite-state solver. The parameterization is intentionally a stress construction and must not be presented as calibrated.

### H. Seeded Monte Carlo accounting world

Across 20,000 paired paths, passive modeled failure is `0.4970` with a 95% Wilson interval of approximately `[0.4901, 0.5039]`; the predefined half-liquidation defense has zero sampled failures with upper Wilson bound approximately `0.000192`. The shadow failure path is identical under both policies, confirming common exogenous scenarios.

This world is designed so half-liquidation immunizes the threshold. It validates mechanics and pairing, not performance.

The top-level flag is deliberately named
`all_implemented_regressions_pass`. It means only that the eight constructed
checks encoded in this package passed. It is not an empirical validation flag
and does not close the open gates below.

## 4. Novelty evidence

The primary-source collision in `PRIOR_ART.md` kills the claim that controlled exit probability, viability, dynamic programming, or portfolio reachability is new. A 2009 paper already applied stochastic reachability to portfolio construction.

The surviving candidate contribution is the combined system:

\[
\text{endogenous enforcement state}
+\text{route-feasible controls}
+\text{liquidity feedback}
+\text{robust survival value}
+\text{constraint attribution}.
\]

This combination is a research hypothesis, not a proven priority claim. A systematic review and empirical comparison may narrow it further.

## 5. Empirical evidence: the retail convexity study

**Artifacts:** `reports/alpha_signal_panel.csv`, `reports/alpha_results.json`,
`reports/alpha_audit_ledger.jsonl`, `docs/ALPHA_RESULTS.md`
**Data manifest SHA-256:** `90eec0a5dfdb17b143a8b864a1dfe1095a4c4604df5ce310a887ecca265bd8fd`
**Configuration SHA-256:** `e7add7c2f0f76cb152db8d5bf6eee8759c22b228edd9628dd8d96cc0cd604f98`
**Panel digest:** `3e622e744262addeeafee18f1e67acad6197d9689ae6f07725e38cdfd0d0ba2a`
**Audit ledger head:** `c9fc696dbec281b55774e24291178caf8948b5bed960bd62797c9fd982a6ce88` (239 records)
**Status:** held-out historical evaluation on published index data

This is the first evidence in this repository that is not synthetic. It closes
K7 and K8 negatively for the retail margin domain and adds K11 as failed.

### What it establishes

- On 1,043 weekly decision dates from 2005 to 2024, the enforced-wealth
  reachability value added **no** out-of-sample information beyond a passive
  distance-to-boundary statistic together with the implied-volatility complex.
  Out-of-sample `R²` against that restricted baseline was negative in all
  fifteen nested tests.
- The engine's forced-liquidation probabilities are **miscalibrated**: a mean
  forecast of 6.89% against a realized rate of 2.30%, Brier skill of `-0.265`,
  reliability exceeding resolution.
- The option-implied comparator was better calibrated than the engine
  (Brier skill `+0.130`).
- The model-minus-market gap is **not tradable**: Sharpe 0.343 against 0.463 for
  a static hedge and 0.486 for the passive heuristic, after realistic costs.
- The gap is nevertheless **not a relabelled volatility signal**: the volatility
  complex explains only `R² = 0.373` of it.
- The margin-escalation channel is measurable and material: it explains about
  **35%** of modelled ruin in weeks with VIX above 40. This is the engine's
  surviving diagnostic value.

### What it does not establish

- It does not falsify the K2 theorem, which is an existence result and remains
  proved.
- It does not close K7 or K8 for institutions whose enforcement boundary is
  multi-dimensional and route-dependent. The retail account's survival state
  collapses to a single cushion coordinate, which is the most favourable
  possible case for a scalar passive baseline.
- It does not establish that the option-implied probability is well calibrated
  in general; it establishes that it beat this engine on this event over this
  sample.

### Controls that were applied

Panel rows recomputed from data physically truncated at their own timestamp
agree to `1.8e-15`. All inputs are published index levels that are never
restated, so no survivorship filter exists to get wrong. The option-pricing
layer was validated against the published CBOE PPUT index before any downstream
number was believed (correlation 0.987, annualized tracking error 2.1%, mean
difference `-0.90%` per year in the conservative direction). Twenty evaluated
configurations are declared and charged through a deflated Sharpe ratio.
Post-hoc variants are reported in a separately labelled table and are excluded
from the verdict.

Every one of the 239 emitted decisions is a canonical audit document under the
**unmodified** v1.0.0 contract, hash-chained and independently re-validated by
`reachability_risk.audit.validate_audit_contract`.

## 6. Empirical evidence: the multi-route pension study

**Artifacts:** `reports/ldi_panel.csv`, `reports/ldi_results.json`,
`reports/ldi_gates.csv`, `docs/LDI_RESULTS.md`
**Data manifest SHA-256:** `fd6abb6d02807ae3a2298503ec2b0ec53564a6727a6ead3f03283a6d5fa6268e`
**Configuration SHA-256:** `20da53014a5518992db6c49ce805d180d941caf34c39604f35dc1444c5db6ab2`
**Panel digest:** `3ed871f6f14535e3aaf0eca5416dbf41188f449fce8e98a329f0a39b32b9ce82`
**Sample:** 10,430 rows, 1,043 weekly dates, ten schemes, 2005-2024
**Status:** held-out historical evaluation on published Bank of England data

This is the falsifiable follow-up the retail study named, and the first place
the repository's route topology defines the solver's action correspondence
rather than being audited standalone.

### What it establishes

- The insufficiency counterexample is **instantiated on real data**. Two schemes
  with identical total liquid assets, identical posted collateral, and identical
  passive ruin probabilities have different controlled ruin probabilities
  (0.0415 against 0.0509 nominal) and different realized breach rates (1.05%
  against 1.73%).
- **Cross-sectionally the reachability value adds information**: 12 of 12
  within-date gates pass against 0 of 15 in the retail domain, with incremental
  `R²` up to 0.0343 and HAC t-statistics up to 16.7, over a baseline that
  already contains a route-aware headroom.
- **In the time series it does not**: 1 of 120 per-scheme gates passes, with
  negative median out-of-sample `R²` for every candidate.
- **K8 fails again and harder**: forecasts of 5.6% to 12.7% against a realized
  1.31% breach rate, Brier skill -0.59 to -2.29.
- The decision value is conditional on a stated price: the break-even breach
  cost is about 69 times one unnecessary pre-emptive de-risking.

### What it does not establish

- It does not close K7 positively. Cross-sectional information is not decision
  value at every price, and the timing test failed.
- It does not generalize past a hedged pension scheme. Banks, prime brokers, and
  CCPs have different boundaries, powers, and liabilities.
- The route capacities, haircut responses, and notice periods are a declared
  stress construction, not calibrated to any real scheme's contracts.

## 7. Gates still open

- historical/prospective calibration of failure probabilities **for
  institutions other than the levered retail account measured in §5**; that
  calibration failed in the one domain now tested;
- point-in-time institution constraint and action data;
- held-out equivalence test against the strongest passive stress score in the
  **time-series** direction; the cross-sectional direction now has evidence in
  the multi-route domain (§6) and the single-route domain went to the passive
  score outright (§5);
- credible counterfactual evaluation of actions;
- nonrectangular ambiguity and partial observation;
- continuous-state approximation error;
- endogenous multi-agent/equilibrium feedback;
- capacity and operational latency at institutional scale;
- product operator testing, auditability, and regulatory interpretation.

Until these gates close, the honest output is a rigorous research kernel and support-audit prototype—not a completed universal theory of financial risk.
