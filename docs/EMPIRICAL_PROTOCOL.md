# Empirical and Constructed-World Protocol

## 1. Identification target

The target is not whether enforcement can make a simulated loss larger; that can be manufactured by assumption. The target is the incremental decision value of modeling **state-dependent feasible defense**.

The core comparison is fixed before outcomes are inspected:

\[
\text{active controlled reachability}
\quad\text{versus}\quad
\text{passive distance/stress metrics and simple policies}.
\]

For every forecast origin, all methods receive the same information set, horizon, scenarios, transaction-cost inputs, and constraint definitions. Only the representation and policy class differ.

## 2. Estimands

For state \(x_t\), horizon \(H\), and failure time \(\tau_F\):

- controlled failure probability: \(R_H(x_t)=\inf_\pi P^\pi(\tau_F\le H\mid x_t)\);
- passive failure probability under a frozen policy \(\pi_0\);
- defense value: \(\Delta_H(x_t)=R_H^{\pi_0}(x_t)-R_H(x_t)\);
- robust reachability under an ambiguity set of transition kernels;
- realized failure, shortfall, intervention cost, turnover, and policy regret.

Probability accuracy is measured by log loss, Brier score, calibration slope/intercept, and reliability bins. Ranking is measured by ROC-AUC and precision-recall AUC where failure is rare. Decisions are measured by expected cost under a loss matrix frozen before evaluation.

## 3. Constructed worlds

Implementation status is part of the protocol:

| World | Current coverage | Remaining obligation |
|---|---|---|
| A | Abstract action-set counterexample, abstract strategic MDP, and standalone route-capacity test | One integrated balance-sheet/action model linking collateral eligibility, route capacity, margin shock, and controlled value |
| B | No-intervention frictionless ledger equality only | General wealth-state reduction with a frozen admissible control class |
| C | Finite nominal-versus-rectangular-adverse MDP | Calibrated perturbation families and held-out model error |
| D | Standalone nonlinear margin/depth response map with multi-root audit | Controlled pre-funding/deconcentration experiment and component ablation in the same transition model |
| E | Exact decorative-action finite MDP | No material constructed-world gap |

The repository aggregate therefore reports implemented regression status, not
completion of this entire table.

### World A — active routing should win

Two institutions have equal shadow wealth, volatility, leverage, and passive distance to the nominal survival boundary. They differ only in eligible collateral and route capacity. A shock raises margin before a forced sale. One institution can transform collateral or pre-liquidate through a deep venue; the other cannot. The controlled value functions must differ. A scalar shadow-risk metric must tie them.

### World B — passive distance should be sufficient

Frictionless complete market, no binding funding/collateral/mandate constraints, costless instantaneous trading, and state dynamics whose failure law depends only on wealth. The enforced and shadow processes coincide. Reachability must reduce to the passive wealth-state recursion. Intervention should not manufacture an improvement.

### World C — model error should hurt

The planning model overstates depth or understates haircut feedback. A nominally optimal policy is evaluated under the perturbed kernel. Robust reachability and conservative fixed rules are explicit competitors. If nominal optimization appears invulnerable, the experiment is invalid.

### World D — nonlinear constraint/liquidity feedback

Margin requirements rise with volatility and concentration; forced liquidation consumes depth; depth loss increases impact and margin. Pre-funding or early deconcentration may interrupt the loop. The experiment must also include a no-feedback ablation.

### World E — control is decorative

Actions are allowed but none changes the failure distribution after costs. The exact solver should select inaction and match passive risk. This guards against crediting the method merely for having a larger action space.

## 4. Baseline war

At minimum compare:

1. shadow VaR and expected shortfall;
2. minimum slack/distance to the nearest constraint boundary;
3. deterministic multi-shock stress loss;
4. passive Monte Carlo with forced-liquidation rules;
5. liquidity-adjusted VaR or stressed liquidation cost;
6. fixed cash-buffer rule;
7. fixed pro-rata deleveraging;
8. threshold-based pre-funding;
9. nominal optimal reachability;
10. robust or ambiguity-aware reachability;
11. oracle policy and oracle transition kernel in constructed worlds.

All scalar baselines may use monotone calibration learned on training data. The test is not won by comparing an optimized probability to an uncalibrated raw ratio.

## 5. Ablation tribunal

- remove the control channel;
- freeze liquidity and impact;
- remove collateral eligibility/topology;
- remove margin feedback;
- remove redemption dynamics;
- replace nonlinear dissipation with linear cost;
- collapse state to wealth only;
- randomize route capacities while preserving marginals;
- use nominal instead of robust transitions;
- give all methods the same simple fixed policy.

Each ablation answers a component-level question. If the full system wins but no removal changes results, the mechanism has not been identified.

## 6. Historical evaluation rules

Historical use requires point-in-time positions, liabilities, legal eligibility, margin schedules, haircuts, funding terms, and executable liquidity—not only asset returns. Missing enforcement-state data must be labeled, imputed only from training information, and subjected to sensitivity analysis.

- walk forward in chronological order;
- freeze scenario generation, thresholds, loss matrix, and policy class before the final period;
- treat 2008, March 2020, the 2022 gilt/LDI episode, and other famous crises as test observations if they informed no design choice, otherwise as development cases only;
- report performance outside crises and in false-alarm periods;
- use clustered/bootstrap uncertainty at the episode or institution-date level;
- report model and policy sensitivity, not a single calibrated probability;
- never equate simulated enforcement probabilities with regulatory capital without validation.

## 7. Pass, downgrade, and kill rules

**Mechanism pass:** active reachability improves held-out proper scoring and decision loss over the best passive/control-rule baseline, and the advantage degrades in the expected ablations.

**Scientific downgrade:** it improves scenario description but not prediction or decisions. Call it a stress-testing architecture, not a new risk primitive.

**Control-layer kill:** passive distance/stress plus simple fixed controls is statistically and economically indistinguishable on held-out data, using confidence intervals and a prespecified equivalence margin.

**Model kill:** results require oracle transitions, disappear under modest liquidity/haircut perturbations, or concentrate in a small number of hand-selected crises.
