# Definition Lock and Claim Corrections

These definitions are frozen before experiments. They prevent the research program from winning by changing meanings after results are known.

## 1. Central object

For initial enforced state \(x_0\), horizon \(T\), failure set \(F\), transition law \(P\), and admissible non-anticipative policy class \(\Pi\), define

\[
\mathcal R_T(x_0;F,P,\Pi)
=
\inf_{\pi\in\Pi}
\Pr_{x_0}^{P,\pi}(\tau_F\le T),
\qquad
\tau_F=\inf\{t\ge 0:X_t\in F\}.
\]

The notation \(\mathcal R_T(w)\) is shorthand only when the rest of the initial state and model are fixed by a declared mapping from portfolio \(w\). In general, positions alone do not determine reachability risk.

The infimum is called a minimum only under assumptions that guarantee an optimizer exists. The finite-state model proves existence; general continuous models require additional compactness, measurability, and continuity conditions.

## 2. Failure set

The narrow wealth version is

\[
F_W=\{x:\widehat W(x)\le W_{\rm survival}\}.
\]

Operational use normally needs the generalized set

\[
F=F_W\cup F_{\rm payment}\cup F_{\rm margin}
\cup F_{\rm mandate}\cup F_{\rm legal},
\]

because an institution can default on a due payment or violate a hard legal constraint while accounting net worth remains positive. Results must identify which definition is used.

## 3. Shadow and enforced wealth

The **shadow process** \(\widetilde W_t\) marks a frozen reference portfolio
through a policy-invariant reference tape of returns, cash/funding rates, and
external drains while suppressing forced actions, their execution or
transformation costs, and constraint-triggered default mechanics. It retains
the declared cash/funding carry of the frozen reference book. It is a
counterfactual comparator, not an observable alternative balance sheet.

The **enforced process** \(\widehat W_t\) evolves positions, cash, collateral, obligations, and paid costs under the selected admissible policy and enforcement rules.

Both processes must use coupled exogenous scenarios. In an action-responsive
environment, the enforced return, rate, context, or drain may depend on the
selected policy, but the reference fields must be supplied separately and
remain invariant across policy comparisons. A difference computed from
unrelated or policy-contaminated reference paths has no enforcement
interpretation.

## 4. Corrections to the motivating rhetoric

- One-period VaR and ES are law-invariant functionals of a specified loss distribution. Drawdown is path-dependent, and factor exposure depends on a chosen factor representation; neither should be described as simply law-invariant on terminal wealth.
- Existing finance and regulation already include transaction costs, margin, liquidity stress, default waterfalls, dynamic controls, and network contagion. The defensible claim is not that all standard risk observes only shadow wealth.
- Stochastic reachability, viability, ruin control, constrained portfolio control, optimal liquidation, and stress testing are established fields. Merely applying an infimum over policies to a ruin event is not by itself a new theorem.
- Substrate/XPD cost may be used as a transition-cost model, but its empirical validity and novelty are separate hypotheses.
- A lower modeled failure probability is not proof of a safer real portfolio. Calibration, model uncertainty, action executability, and policy regret are required.

## 5. Strongest defensible thesis

> For institutions whose feasible responses depend materially on funding, collateral eligibility, legal mandates, redemption timing, and finite liquidity, a controlled failure probability on the enforced balance-sheet state can distinguish situations that are identical under a shadow-return distribution or scalar boundary distance. Whether that distinction improves real decisions is an empirical question tested against strong passive stress and rule-based controls.

This thesis has a mathematical half and an empirical half:

- mathematics can prove the dynamic program, comparison properties, and insufficiency counterexamples;
- data can test prevalence, calibration, decision value, and incremental usefulness.

## 6. Nonclaims

The project does not claim:

- guaranteed survival or alpha;
- a universal calibrated probability independent of institution/model;
- that VaR/ES are useless;
- that active control always beats a fixed rule;
- that the optimal nominal policy is robust to misspecification;
- that every constraint should be relaxed or every margin call anticipated;
- that the framework is already novel, patentable, regulator-approved, or commercially revolutionary.

## 7. Frozen primary falsifier

Let \(S(x)\) be the strongest precommitted passive score, allowed to use the same current information and calibrated on training data, and let \(V(x)\) be controlled reachability. On held-out institution-date observations, compare proper probability score and prespecified decision loss with an equivalence margin.

If \(S\) is equivalent or superior and component ablations show no identified control mechanism, the control layer is classified as decorative stress testing for that domain. The theory-level counterexample can remain true while the product thesis fails.
