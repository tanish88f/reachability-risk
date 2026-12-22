# Novelty Boundary: Constraint-Coupled Enforced-Wealth Reachability

**Status:** claim lock after hostile prior-art review  
**Rule:** no “first,” “foundational revolution,” or universal superiority claim is permitted unless a separately documented systematic review and the relevant theorem or empirical gate supports it.

## 1. Minimal surviving contribution

The strongest defensible thesis is:

> **An institutional portfolio’s survival risk depends on the reachability of a safe set under actions that are actually available after margin, funding, collateral, redemption, mandate, operational, and market-liquidity constraints are enforced. We operationalize this as a constraint-coupled stochastic reach-avoid problem and estimate the incremental value of active, route-feasible defense over passive boundary and stress-test baselines.**

The mathematical objective alone is not novel. Controlled exit probability and maximally safe policies are standard stochastic reachability objects ([Abate et al., 2008](https://doi.org/10.1016/j.automatica.2008.03.027)); portfolio reachability was published in 2009 ([Pola and Pola](https://arxiv.org/abs/0907.3301)); and minimizing controlled financial ruin or drawdown is established ([Young, 2004](https://doi.org/10.1080/10920277.2004.10596174); [Angoshtari, Bayraktar, and Young, 2016](https://doi.org/10.1080/17442508.2016.1155590)).

The candidate novelty is the **joint financial implementation**:

\[
\boxed{
\text{endogenous enforcement state}
+
\text{route-feasible controls}
+
\text{liquidity feedback}
+
\text{robust survival value}
+
\text{constraint attribution}
}
\]

No component should be sold as new in isolation.

## 2. Definition lock

### 2.1 Terminology

Use the following terms consistently:

- **Frictionless counterfactual wealth**, \(W_t^0\): marked portfolio value on the same exogenous market path if implementation constraints, forced actions, and trading impact are disabled.
- **Enforced liquidation wealth**, \(W_t^\pi\): cash-equivalent value after contractual cash flows, collateral encumbrance, margin, funding, admissible actions, transaction costs, and modeled price impact under policy \(\pi\).
- **Survival event**: remaining inside an institution-specific safe set through horizon \(T\). It is not automatically legal bankruptcy, economic insolvency, regulatory non-viability, or mandate breach; the chosen boundary must state which event it represents.
- **Defense policy**: a non-anticipative, filtration-adapted rule. It cannot use future shocks, future market depth, or funding that was not available at the decision time.

Avoid unqualified **shadow wealth**. “Shadow prices” have an established technical meaning in portfolio choice with transaction costs ([Czichowsky and Schachermayer, 2016](https://doi.org/10.1214/15-AAP1136)), so the proposed term would create needless collision.

### 2.2 State

The smallest credible Markov state is not wealth alone. For an institution \(i\), define

\[
X_t=
\big(
W_t^0,
W_t^\pi,
q_t,
c_t,
e_t,
m_t,
f_t,
r_t,
\ell_t,
o_t,
g_t,
z_t
\big),
\]

where:

- \(q_t\): positions and contractual cash-flow exposures;
- \(c_t\): cash by currency and settlement location;
- \(e_t\): collateral inventory, eligibility, haircuts, encumbrance, concentration, and transformation routes;
- \(m_t\): variation/initial margin and default-fund obligations, including call timing;
- \(f_t\): committed and uncommitted funding capacity, covenants, haircuts, and rollover state;
- \(r_t\): redemptions, capital calls, benefit payments, or liability cash flows and their notice/settlement lags;
- \(\ell_t\): executable liquidity state—depth, spread, impact, resilience, and dealer/intermediary capacity;
- \(o_t\): operational state—approval times, custodial mobility, settlement queues, systems, and human governance latency;
- \(g_t\): legal, regulatory, mandate, counterparty, and waterfall state;
- \(z_t\): exogenous and latent market state used by the transition model.

A reduced implementation may omit a component only by documenting why it is immaterial for the institution and horizon in scope.

### 2.3 Controls and endogenous feasibility

Let the action be

\[
a_t=
\big(
u_t^{\mathrm{trade}},
u_t^{\mathrm{hedge}},
u_t^{\mathrm{fund}},
u_t^{\mathrm{coll}},
u_t^{\mathrm{call}},
u_t^{\mathrm{closeout}},
u_t^{\mathrm{default}}
\big).
\]

The essential object is the state-dependent action correspondence

\[
a_t\in A_t(X_t).
\]

It must encode, rather than merely penalize:

- market capacity and order-size/rate limits;
- eligible collateral and transformation chains;
- encumbrance and settlement timing;
- committed funding amounts, maturities, covenants, and draw conditions;
- mandate and regulatory limits;
- counterparty discretion and wrong-way risk;
- notice, approval, and operational latency;
- CCP rulebook priority and default-management powers when a CCP is modeled.

This is the main novelty candidate. If \(A_t\) is a fixed box constraint or an unconstrained action set with quadratic costs, the model collapses toward standard constrained control or optimal liquidation.

### 2.4 Enforced dynamics

The transition law must distinguish exogenous shocks from policy effects:

\[
X_{t+1}
=
F_t\!\left(
X_t,
a_t,
\varepsilon_{t+1},
\mathcal I_t(a_t,A_t^{-i})
\right),
\]

where \(\mathcal I_t\) represents temporary and permanent impact, liquidity depletion and replenishment, and—only when modeled—aggregate actions by other institutions \(A_t^{-i}\).

The liquidity cost kernel can use Substrate/XPD/TDP ideas, but execution cost and supply recovery already belong to optimal-liquidation theory ([Almgren and Chriss, 2001](https://doi.org/10.21314/JOR.2001.041); [Obizhaeva and Wang, 2013](https://www.nber.org/papers/w11444)). The research contribution must come from its interaction with action feasibility and survival, not from renaming market impact.

### 2.5 Safe set and exit time

Define a closed safe set \(\mathcal K_t\) through explicit institution-specific conditions, for example:

\[
\mathcal K_t
=
\left\{
x:
\begin{array}{l}
W^{\mathrm{liq}}(x)>W_{\min,t},\\
\mathrm{cash}_{k}(x)\ge \mathrm{due}_{k,t}\ \forall k,\\
\mathrm{capital}(x)\ge C_{\min,t},\\
\mathrm{liquidity\ buffer}(x)\ge L_{\min,t},\\
\mathrm{mandate\ and\ legal\ conditions\ hold}
\end{array}
\right\}.
\]

Let

\[
\tau_{\mathcal K}^{\pi}
=
\inf\{t\ge0:X_t^\pi\notin\mathcal K_t\}.
\]

Every boundary component must specify whether breach is absorbing, curable within a grace period, or triggers a new forced-action regime. Treating all breaches as permanent ruin is generally wrong.

### 2.6 Nominal and robust value

The nominal risk is

\[
\mathcal R_T(x)
=
\inf_{\pi\in\Pi(x)}
P_x\!\left(\tau_{\mathcal K}^{\pi}\le T\right).
\]

Because tail exit probabilities are model-sensitive, the production candidate is the robust value

\[
\mathcal R_T^{\mathrm{rob}}(x)
=
\inf_{\pi\in\Pi(x)}
\sup_{Q\in\mathcal Q(x,\pi)}
Q_x\!\left(\tau_{\mathcal K}^{\pi}\le T\right).
\]

The order of \(\inf\) and \(\sup\) is part of the economic game and must not be changed casually. If Bellman recursion is claimed, the ambiguity family needs a time-consistent construction such as rectangularity; this is an established robust-DP condition, not a new theorem ([Iyengar, 2005](https://doi.org/10.1287/moor.1040.0129)).

### 2.7 Viability and attribution outputs

For a tolerated ruin probability \(\alpha\), define the defense-feasible region

\[
\mathcal V_{T,\alpha}
=
\{x:\mathcal R_T^{\mathrm{rob}}(x)\le\alpha\}.
\]

This is a probability-qualified viability kernel, not a newly invented geometry.

For constraint family \(j\), define a transparent counterfactual contribution by relaxing only that family:

\[
\Delta_j(x)
=
\mathcal R_T^{\mathrm{rob}}(x)
-
\mathcal R_{T,(-j)}^{\mathrm{rob}}(x)
\ge 0
\]

when relaxation weakly enlarges the feasible set. Interactions require Shapley-style or ordered counterfactual attribution; single-factor deltas are not additive in nonlinear systems.

Define the **enforcement gap** only as a comparison, not a new axiom:

\[
G_T(x)
=
\mathcal R_{T,\mathrm{enforced}}^{\mathrm{rob}}(x)
-
\mathcal R_{T,\mathrm{counterfactual}}^{\mathrm{rob}}(x).
\]

## 3. Contribution boundary by layer

| Layer | What is standard | What can still contribute |
|---|---|---|
| Mathematical primitive | Exit probability, reach-avoid, viability kernel, Bellman recursion | A theorem for the project’s specific hybrid constraint-flow dynamics, if genuinely outside existing assumptions |
| Finance objective | Controlled ruin, drawdown, shortfall, stochastic target | Institution-specific safe-set semantics and coupled breach regimes |
| Portfolio mechanics | Convex constraints, transaction costs, stochastic margin, solvency cones | Endogenous multi-route action feasibility with collateral, funding, mandate, and operational latency |
| Liquidity mechanics | Impact, optimal execution, depth recovery, funding-liquidity spirals | Joint identification of action feasibility and survival under stress |
| Systemic mechanics | Clearing networks, fire sales, portfolio overlap, contagion | Coupling optimal defense to an equilibrium/aggregate-flow model; not available from a single-agent model |
| Robustness | Robust control, rectangular robust MDPs, dynamic risk mappings | Calibrated ambiguity sets and non-vacuous robust survival estimates |
| Stress testing | Reverse stress, recovery actions, liquidity waterfalls | Optimized non-anticipative defense and out-of-sample decision value over those baselines |
| Product | Risk dashboards and regulatory stress systems | Reproducible route attribution and an action-feasibility audit across the selected institution class |

## 4. Claims allowed now

The project may say:

- “We formulate institutional survival as a constraint-coupled stochastic reach-avoid problem.”
- “We distinguish frictionless counterfactual wealth from enforced liquidation wealth.”
- “We make defense feasibility state-dependent and auditable.”
- “We specify an integration target for margin, funding, collateral,
  operational latency, and executable liquidity; the current compact kernel
  and standalone route/feedback modules do not yet constitute that full
  state/action adapter.”
- “We treat Substrate dissipation as a defense cost inside, not above, the reachability problem.”
- “We test whether optimal route-feasible defense adds information beyond passive boundary metrics and stress testing.”
- “The framework is a candidate risk-governance architecture; its value is conditional on theorem, calibration, and empirical gates.”

These are descriptions of the program, not priority or superiority claims.

## 5. Claims allowed only after proof

A mathematics paper may state the following only after proving them under enumerated assumptions:

- existence of the controlled enforced-wealth process;
- non-emptiness and measurable selection of admissible controls;
- a dynamic-programming principle;
- sufficiency of Markov controls;
- characterization by Bellman equation, HJB, or HJB quasi-variational inequality;
- existence and uniqueness of the relevant viscosity or weak solution;
- existence of an optimal policy, rather than only \(\varepsilon\)-optimal policies;
- convergence and error control for the numerical scheme;
- time consistency of the robust formulation;
- monotonicity of risk when funding, collateral mobility, market depth, or operational speed improves;
- reduction to known reachability, ruin, solvency-cone, or liquidation models in limiting cases.

The theorem must be phrased “under assumptions A1–An.” It cannot prove that real institutions are safe or that the model is empirically correct.

## 6. Claims allowed only after empirical gates

An empirical paper or product may say “improves,” “predicts,” or “adds value” only after sealed, out-of-sample tests show all of the following:

1. active reachability beats static distance-to-boundary and passive no-control simulation on proper scoring rules and event discrimination;
2. it beats conventional reverse stress tests and fixed contingency waterfalls on decision loss;
3. it beats optimal-liquidation and robust-MDP baselines given identical data and ambiguity budgets;
4. recommended actions are feasible under timestamped collateral, funding, legal, and operational data;
5. attribution is stable to reasonable model, scenario, and ambiguity-set perturbations;
6. performance survives realistic impact, capacity, settlement, and governance delays;
7. results are not concentrated in one crisis, institution type, or manually curated scenario;
8. calibration is checked against actual margin calls, asset sales, funding draws, collateral movements, and breaches—not only prices.

## 7. Claims prohibited

The following claims are banned unless the novelty boundary is formally reopened with new evidence:

1. **“First reachability theory of finance/portfolio construction.”** Directly contradicted by prior art.
2. **“First minimum-ruin probability under optimal defense.”** Controlled ruin and drawdown precede it.
3. **“Finance currently measures the wrong process.”** Too broad and contradicted by frictional control, liquidity, stress-test, and contagion literatures.
4. **“VaR, ES, drawdown, and factor exposure are all law-invariant.”** Drawdown is path-dependent; factor exposure is not a monetary risk measure.
5. **“Constraints, margin, or forced liquidation are absent from portfolio theory.”** False.
6. **“Margin-liquidity spirals or collateral feedback are our discovery.”** False; see [Brunnermeier and Pedersen](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1408432) and the [Bank of England’s LDI analysis](https://www.bankofengland.co.uk/financial-stability-report/2022/december-2022).
7. **“Substrate Risk becomes new because it is inside reachability.”** Integration may be useful, but execution cost and liquidity recovery remain prior art.
8. **“The risk number is coherent.”** Exit probability generally need not satisfy cash invariance, convexity, subadditivity, or positive homogeneity. This is now settled for the project's own models rather than merely asserted: `run_axiom_probe.py` finds cash invariance structurally unavailable, convexity violated by `0.0908` and quasi-convexity by `0.0178` in the state, while monotonicity in resources and scale invariance hold exactly. The permitted positioning is a monotone, scale-free preorder on balance sheets. See `docs/AXIOMS.md` and `KILL_GATE_LEDGER.md` §K13.
9. **“The policy is optimal in reality.”** It is optimal only relative to the encoded model, information, actions, objective, and ambiguity set.
10. **“One universal model covers pensions, hedge funds, CCPs, prime brokers, and regulators.”** Their safe sets, legal powers, liabilities, and action sets differ materially.
11. **“A single-institution controller measures systemic risk.”** Systemic claims require endogenous reactions or equilibrium/network clearing.
12. **“Complete mathematical proof establishes product value.”** Empirical identification and decision value are separate gates.
13. **“A lower modeled ruin probability means the recommended action is causally safe.”** Model intervention effects must be identified or stress-bounded.
14. **“The reported probability is objective truth.”** It is conditional on a probability model or ambiguity set.

## 8. Complete proof burden

A serious theorem package must contain all of the following.

### A. Probability space and information

Freeze the filtered probability space, observation process, decision times, intervention times, and what is known when each action is selected. Partial observation requires a filter or belief-state formulation.

### B. Hybrid controlled dynamics

Specify continuous market evolution, jumps in margin/funding/collateral states, impulse or singular trading controls, settlement delays, forced actions, and breach/reset regimes. Prove existence (and the required form of uniqueness) of the controlled process.

### C. Admissible-policy existence

Prove the action correspondence is measurable, nonempty on the claimed domain, and closed/compact or otherwise sufficient for selection. If no action is available, define the transition and breach event rather than silently dropping the path.

### D. Dynamic programming

Prove a DPP for the discontinuous exit payoff. State whether deterministic Markov, randomized Markov, history-dependent, or relaxed controls are required. Do not assume Markov sufficiency merely because the implementation uses a neural policy.

### E. Bellman/HJB-QVI characterization

Derive the correct equation and boundary conditions for state constraints, impulses, forced regimes, and time-varying safe sets. Prove comparison/uniqueness or explicitly state that the PDE characterization is non-unique.

### F. Robust time consistency

Define \(\mathcal Q\), its statistical meaning, and its update rule. Prove the stability/rectangularity needed for recursion or concede precommitment/time inconsistency.

### G. Numerical validity

Prove monotonicity, stability, consistency, convergence, and finite-sample/error bounds appropriate to the chosen solver. Report approximation error in the tail probability and policy value, not only training loss.

### H. Reduction and sanity theorems

Show exact reductions when:

- constraints and costs vanish (frictionless controlled ruin/reachability);
- the action set is fixed (standard stochastic safety);
- impact is linear-quadratic (optimal-execution/control limit);
- defense is disabled (passive stress loss);
- ambiguity collapses to a singleton (nominal risk);
- network effects are disabled (single-agent partial equilibrium).

If the model does not reduce correctly, it has not earned the broader interpretation.

## 9. Novelty kill gates

The project loses its strong novelty status if any one of these is established:

1. An existing paper or production framework already contains the same joint state, state-dependent action feasibility, endogenous impact, robust exit objective, and attribution.
2. A static buffer, yield-to-bust, or distance-to-boundary statistic matches active reachability out of sample.
3. A fixed contingency waterfall matches the optimized policy once realistic latency and cost are imposed.
4. The apparent gain comes solely from generic market-impact modeling or volatility forecasting.
5. The robust ambiguity set makes every stressed state certain ruin or is tuned after observing failures.
6. Collateral/funding/action data are too sparse to identify feasible routes; recommendations then become model fiction.
7. Attribution changes qualitatively under small perturbations of impact, haircuts, margin rules, or operational delay.
8. Systemic conclusions disappear when other agents’ responses or market clearing are modeled.
9. The optimal policy exploits actions unavailable under the institution’s contracts, governance, or regulation.
10. The full controller does not beat the no-control, exogenous-action-set, or passive-distance ablations.

## 10. Product boundary

The product may be called an **Enforced-Wealth Reachability Engine** only if
each output is conditional and traceable. The sole canonical output surface is
the versioned `schemas/audit.schema.json`, with cross-field rules enforced by
`reachability_risk.audit`. It freezes the failure event and hard constraints,
calendar horizon and decision-step count, units/currency, policy class,
ambiguity convention, uncertainty, action capacity/cost, warnings, and refusal
reasons. Competing JSON examples in prose are noncanonical and must not be
implemented.

Do not label the frictionless comparison “shadow VaR,” and do not report a point
probability without the mandatory schema semantics. The canonical
`robust_defense_success_probability` is \(1-\mathcal R_T^{\rm rob}\) only for
the precisely same event, horizon, policy class, and ambiguity convention.

## 11. Institution-specific forks

One formal core can support separate implementations, but the action and safe-set layers must fork:

- **Pension/LDI:** benefit cash flows, sponsor calls, pooled-fund notice lags, derivative margin, repo, yield buffers, mandate limits.
- **Hedge fund:** prime-broker terms, NAV triggers, investor gates/redemptions, financing concentration, cross-margin, closeout rights.
- **Bank/prime broker:** capital and liquidity ratios, deposits, secured/unsecured funding, central-bank eligibility, counterparty limits, resolution/recovery actions.
- **CCP:** service-specific margin, default-fund waterfall, assessment powers, auctions, liquidity facilities, segregation, recovery and wind-down rules under [PFMI](https://www.bis.org/cpmi/publ/d101.htm).
- **Regulator/system:** multiple agents, common holdings, clearing obligations, fire-sale impact, policy intervention, and equilibrium/network effects.

Cross-sector claims require evidence in each fork. Results from an LDI model do not validate a CCP engine.

## 12. Defensible title and one-sentence abstract

**Working title**

> **Constraint-Coupled Reachability of Institutional Portfolios: Survival under Margin, Funding, Collateral, and Liquidity Enforcement**

**Defensible abstract sentence**

> We formulate and test a stochastic reach-avoid model in which an institution’s survival boundary, defense actions, and transition dynamics are jointly determined by contractual constraints, collateral and funding availability, operational latency, and state-dependent execution, and we measure whether route-feasible active defense improves decisions beyond passive buffer and stress-test baselines.

This language is strong enough to be serious and narrow enough to survive the prior art.
