# Reachability Risk and Enforced Wealth

## A rigorous finite-horizon core

### Status and claim boundary

This document gives a complete dynamic-programming treatment of a finite-horizon,
finite-state model of enforced wealth. Within that model it proves:

1. a Bellman recursion for minimum ruin probability;
2. existence of an optimal deterministic Markov defense policy;
3. the exact duality between ruin reachability and stochastic viability;
4. a reach-avoid formulation for recovery before ruin;
5. monotonicity and comparison results;
6. a pre-failure pathwise separation of shadow and enforced wealth; and
7. a counterexample showing that passive distance to a boundary, even together
   with passive ruin probability, does not determine controlled reachability.
8. a robust Bellman recursion under finite state-action rectangular ambiguity,
   with an optimal deterministic Markov defense and an attaining local nature
   selector.

It does **not** prove empirical superiority, novelty, market completeness, correct
calibration, or that any particular institution's constraints are adequately
represented. Those are separate obligations listed in
`docs/PROOF_OBLIGATIONS.md`.

The mathematically correct primitive is a function of the full state and model,
not of portfolio weights alone. The notation \(\mathcal R_T(w)\) is therefore
only shorthand for \(\mathcal R_{0:T}^{M,\Pi}(I(w,x_0))\), where \(M\) is a
specified controlled transition model, \(\Pi\) is a specified policy class,
\(x_0\) contains the nonportfolio initial conditions, and \(I\) maps those
inputs into an initial state.

---

## 1. Controlled enforced-wealth model

### 1.1 Time, state, and failure

Fix a finite horizon \(T\in\mathbb N\) and decision dates
\(t=0,1,\ldots,T\). For the core theorem, each time-dependent state space
\(\mathsf S_t\) is finite. A state may be written as

\[
S_t=(\widehat W_t,q_t,b_t,c_t,m_t,z_t),
\]

where:

- \(\widehat W_t\) is enforced net wealth;
- \(q_t\) is the vector of positions;
- \(b_t\) is cash and immediately available funding;
- \(c_t\) is eligible collateral by class and location;
- \(m_t\) records margin, redemption, leverage, and mandate obligations; and
- \(z_t\) is the market, funding, and liquidity state.

This coordinate list is not restrictive: any variable needed to make the
controlled process Markov must be included in \(S_t\). In the finite model all
coordinates are discretized.

Let \(F_t\subseteq\mathsf S_t\) be the failure set. A minimal specification is

\[
F_t=\{s:w(s)\le W_{\mathrm{survival},t}\}\cup \mathsf D_t,
\]

where \(\mathsf D_t\) contains hard failures such as an unmet variation-margin call,
funding default, regulatory breach, or legally mandatory liquidation that
cannot be executed. The pathwise ruin time is

\[
\tau_F:=\inf\{t\in\{0,\ldots,T\}:S_t\in F_t\},
\qquad \inf\varnothing:=+\infty.
\]

Ruin is a hitting event: later recovery does not erase an earlier breach.

### 1.2 Defense actions and admissibility

At a nonfailed state \(s\in\mathsf S_t\setminus F_t\), a defense action is
denoted

\[
a_t=(u_t,f_t,\gamma_t),
\]

where \(u_t\) changes positions, \(f_t\) raises or repays funding, and
\(\gamma_t\) moves or transforms collateral. The nonempty finite action set
\(A_t(s)\) encodes all enforceable restrictions, including:

- post-trade initial and variation margin;
- leverage and gross-notional caps;
- collateral eligibility, haircuts, and settlement timing;
- finite credit lines and refinancing capacity;
- redemption and liability payments;
- portfolio mandates and concentration limits; and
- executable trade-size and market-access limits.

If no compliant defense exists, the model adds a single `default` action that
transitions with probability one to an absorbing cemetery state
\(\dagger\in F_{t+1}\). This convention keeps \(A_t(s)\) nonempty while
representing infeasibility exactly.

### 1.3 Shocks and dynamics

Let \(\Xi_{t+1}\) be a finite shock space and
\(\mu_t(\xi\mid s,a)\) its conditional probability. Dependence on \(a\) permits
the model to represent market impact and action-dependent funding responses.
The state update is

\[
S_{t+1}=f_t(S_t,a_t,\xi_{t+1}).
\]

One explicit enforced-wealth coordinate is

\[
\widehat W_{t+1}
=\widehat W_t
+(q_t+u_t)^\top R_{t+1}
-D_t^{\mathrm{exec}}(S_t,a_t,\xi_{t+1})
-D_t^{\mathrm{fund}}(S_t,a_t,\xi_{t+1})
-L_{t+1}(S_t,a_t,\xi_{t+1}),
\]

with the remaining coordinates updated by

\[
(q_{t+1},b_{t+1},c_{t+1},m_{t+1},z_{t+1})
=g_t(S_t,a_t,\xi_{t+1}).
\]

Here \(R_{t+1}\) is the asset-return shock; the nonnegative \(D^{\mathrm{exec}}\)
and \(D^{\mathrm{fund}}\) terms include impact, spread, liquidation,
collateral-transformation, and funding dissipation; and \(L_{t+1}\) is a net
external drain such as a redemption or liability payment. A Substrate-Risk
XPD/TDP model can enter through the \(D\) terms or through the action-dependent
transition law. Nothing in the proofs assumes a particular functional form for
those quantities.

The induced controlled kernel is

\[
P_t(s'\mid s,a)
=\sum_{\xi:\,f_t(s,a,\xi)=s'}\mu_t(\xi\mid s,a).
\]

The chronology is: observe \(S_t\); declare ruin if \(S_t\in F_t\); otherwise
choose an admissible defense action; then realize \(\xi_{t+1}\) and update the
state. If a margin rule is checked after the shock, its breach belongs to
\(F_{t+1}\).

### 1.4 Policies

A history at time \(t\) is

\[
H_t=(S_0,a_0,S_1,a_1,\ldots,S_t).
\]

An admissible randomized history-dependent policy
\(\pi=(\pi_0,\ldots,\pi_{T-1})\) assigns a distribution
\(\pi_t(\cdot\mid H_t)\) supported on \(A_t(S_t)\). Let \(\Pi\) be the class of
all such policies. A deterministic Markov policy has the form
\(a_t=\mu_t(S_t)\).

For a restart at time \(t\) in state \(s\), define the Reachability Risk value

\[
V_t(s)
:=\inf_{\pi\in\Pi_{t:T-1}}
\Pr_{t,s}^{\pi}(\tau_F\le T).
\]

This is the minimum model-implied probability of ruin under the best admissible
active defense. It is an *optimistic control value conditional on the model*;
it is not a worst-case guarantee against model misspecification.

---

## 2. Bellman theorem and optimal active defense

### Theorem 1 (finite-state reachability recursion)

For the finite model above, let

\[
V_T(s)=\mathbf 1_{F_T}(s),
\]

and, for \(t=T-1,\ldots,0\), let

\[
V_t(s)=
\begin{cases}
1, & s\in F_t,\\[4pt]
\displaystyle
\min_{a\in A_t(s)}
\sum_{s'\in\mathsf S_{t+1}}
P_t(s'\mid s,a)V_{t+1}(s'),
&s\notin F_t.
\end{cases}
\tag{B}
\]

Then equation (B) equals

\[
\inf_{\pi\in\Pi_{t:T-1}}
\Pr_{t,s}^{\pi}(\tau_F\le T)
\]

for every \((t,s)\). Moreover, there is an optimal deterministic Markov policy
\(\mu^*=(\mu_0^*,\ldots,\mu_{T-1}^*)\), obtained by choosing any minimizer in
(B). Randomization and dependence on pre-\(t\) history cannot improve the
value.

#### Proof

At \(T\), ruin by time \(T\) has occurred on a restart at \(S_T=s\) exactly
when \(s\in F_T\), so the terminal condition is correct.

Assume the claim holds at \(t+1\). If \(s\in F_t\), the hitting event has
already occurred and every policy has ruin probability one. Let
\(s\notin F_t\). Conditional on choosing action \(a\) and on the next state
\(S_{t+1}=s'\), the induction hypothesis says that the smallest continuation
ruin probability is \(V_{t+1}(s')\). Hence the smallest value attainable after
choosing \(a\) is

\[
Q_t(s,a):=\sum_{s'}P_t(s'\mid s,a)V_{t+1}(s').
\]

Any randomized first action produces a convex combination of the finitely many
numbers \(Q_t(s,a)\), which cannot be smaller than their minimum. Conversely,
choose a minimizing action and, after observing \(s'\), follow the deterministic
Markov continuation supplied by the induction hypothesis. This attains the
minimum. Backward induction establishes both the recursion and an optimal
deterministic Markov selector at every date. Because the kernel and feasible
action set depend on the past only through the current state, additional
history cannot lower the conditional continuation value. \(\square\)

### Interpretation

The policy is genuinely strategic: an action can incur a current cost in order
to alter future positions, collateral, funding capacity, and transition laws.
The recursion chooses actions by their full continuation effect, not by a
myopic distance to the current boundary.

The theorem also makes the model-dependence explicit. If the feasible action
set grants unrealistic funding or liquidity, \(V_t\) will be mechanically too
small. The optimization cannot repair a misspecified action set or kernel.

---

## 3. Viability and reach-avoid duality

Define the optimal survival probability

\[
U_t(s):=\sup_{\pi\in\Pi_{t:T-1}}
\Pr_{t,s}^{\pi}(\tau_F>T).
\]

### Theorem 2 (exact survival dual and viability kernel)

For every \((t,s)\),

\[
U_t(s)=1-V_t(s).
\tag{D}
\]

Equivalently,

\[
U_T(s)=\mathbf 1_{\mathsf S_T\setminus F_T}(s)
\]

and

\[
U_t(s)=
\begin{cases}
0,&s\in F_t,\\[4pt]
\displaystyle
\max_{a\in A_t(s)}\sum_{s'}P_t(s'\mid s,a)U_{t+1}(s'),
&s\notin F_t.
\end{cases}
\]

Let the almost-sure viability sets be defined backward by

\[
\mathcal K_T:=\mathsf S_T\setminus F_T,
\]

\[
\mathcal K_t:=
\left\{
s\in\mathsf S_t\setminus F_t:
\exists a\in A_t(s)
\text{ such that }
P_t(\mathcal K_{t+1}\mid s,a)=1
\right\}.
\tag{VK}
\]

Then

\[
s\in\mathcal K_t
\quad\Longleftrightarrow\quad
U_t(s)=1
\quad\Longleftrightarrow\quad
V_t(s)=0.
\]

#### Proof

For each policy, the events \(\{\tau_F\le T\}\) and \(\{\tau_F>T\}\) are
complements. Therefore

\[
\sup_\pi\Pr^\pi(\tau_F>T)
=\sup_\pi\left[1-\Pr^\pi(\tau_F\le T)\right]
=1-\inf_\pi\Pr^\pi(\tau_F\le T),
\]

which proves (D). Substitution into Theorem 1 gives the survival recursion.
At \(T\), \(U_T(s)=1\) exactly on \(\mathcal K_T\). If the equivalence holds
at \(t+1\), then at a safe state \(s\), \(U_t(s)=1\) exactly when some action
places probability one on next states having \(U_{t+1}=1\), which is exactly
(VK). Backward induction completes the proof. \(\square\)

### Reach a recovery set while avoiding ruin

Let \(G_t\subseteq\mathsf S_t\setminus F_t\) be a recovery region, such as a
state with restored collateral and liquidity runway. Define

\[
J_t(s)=\sup_\pi
\Pr_{t,s}^{\pi}
\left(
\exists k\in\{t,\ldots,T\}:S_k\in G_k,
\quad S_j\notin F_j\text{ for }j=t,\ldots,k
\right).
\]

The same induction gives

\[
J_t(s)=
\begin{cases}
1,&s\in G_t,\\
0,&s\in F_t,\\
\displaystyle\max_{a\in A_t(s)}\sum_{s'}P_t(s'\mid s,a)J_{t+1}(s'),
&s\notin F_t\cup G_t,
\end{cases}
\]

with \(J_T=\mathbf 1_{G_T}\) on safe states. Taking \(G_t=\varnothing\) for
\(t<T\) and \(G_T=\mathsf S_T\setminus F_T\) reduces reach-avoid to terminal
survival. Thus ruin reachability, stochastic viability, and recovery
reach-avoid are different views of the same controlled hitting structure.

---

## 4. Exact measurable-state extension under strong assumptions

The finite theorem is the canonical proved core. The following extension is
also exact, but its assumptions must be checked rather than presumed.

### Theorem 3 (Borel model with an exact Markov selector)

Suppose, for each \(t<T\):

1. \(\mathsf S_t\) is a standard Borel space and the common action space
   \(\mathsf A_t\) is a compact metric space;
2. \(F_t\) is Borel;
3. \(A_t(s)\subseteq\mathsf A_t\) is nonempty and compact, and
   \(s\mapsto A_t(s)\) is a measurable compact-valued correspondence;
4. \(P_t(\cdot\mid s,a)\) is a Borel stochastic kernel; and
5. for every fixed \(s\) and Borel set \(B\subseteq\mathsf S_{t+1}\), the map
   \(a\mapsto P_t(B\mid s,a)\) is continuous on \(A_t(s)\) (setwise
   continuity in the action).

Then the Bellman values are bounded Borel functions, every minimum in (B) is
attained, and there is a Borel measurable optimal deterministic Markov policy.

#### Proof sketch with the exact dependency

The terminal indicator is bounded and Borel. If \(V_{t+1}\) is bounded Borel,
then

\[
Q_t(s,a)=\int V_{t+1}(s')P_t(ds'\mid s,a)
\]

is jointly Borel. Setwise continuity implies continuity in \(a\) for the
integral of every bounded measurable function (first for simple functions,
then by uniform approximation). The measurable minimum theorem applied to the
measurable compact-valued correspondence \(A_t\) makes
\(s\mapsto\min_{a\in A_t(s)}Q_t(s,a)\) Borel and supplies a Borel minimizing
selector. Backward induction and the same conditioning argument as in Theorem
1 finish the result.

Setwise continuity is deliberately strong. Under weak continuity alone, the
indicator terminal cost may not have the semicontinuity needed for exact
attainment. We make no broader continuous-state existence claim here.

---

## 5. Robust reachability under rectangular ambiguity

The nominal kernel may be too precisely specified. This section gives an exact
finite-model robustification. Its information structure and order of
optimization are part of the definition.

### 5.1 State-action rectangular ambiguity

For every safe state-action pair \((t,s,a)\), let

\[
\mathcal P_t(s,a)\subseteq\Delta(\mathsf S_{t+1})
\]

be a nonempty finite set or a nonempty compact polytope of transition
probability vectors. A nature strategy \(\nu\) observes the realized history
and the controller's realized action, then selects

\[
p_t=\nu_t(H_t,a_t)\in\mathcal P_t(S_t,a_t).
\]

The ambiguity family is **state-action rectangular**: every collection of such
local selections, across dates, states, actions, and histories, is admissible.
Equivalently, nature's choice at one node imposes no hidden budget or coupling
constraint on its choice at another node. This pasting property is what permits
dynamic programming.

Let \(\mathfrak N_{t:T-1}\) be the class of these adaptive nature strategies.
The robust Reachability Risk is

\[
\overline V_t(s)
:=\inf_{\pi\in\Pi_{t:T-1}}
\sup_{\nu\in\mathfrak N_{t:T-1}}
\Pr_{t,s}^{\pi,\nu}(\tau_F\le T).
\tag{RR}
\]

Thus the controller selects an admissible policy and is evaluated against the
worst adaptive rectangular kernel selection. At each decision node, nature is
allowed to observe the action actually taken. If nature must commit before the
controller, cannot observe actions, or faces a cross-time ambiguity budget,
(RR) is a different problem.

### Theorem 4 (finite robust Bellman recursion and selectors)

In the finite-state, finite-action model, suppose every
\(\mathcal P_t(s,a)\) is a nonempty finite set or nonempty compact polytope.
Define

\[
\overline V_T(s)=\mathbf 1_{F_T}(s)
\]

and, backward for \(t<T\),

\[
\overline V_t(s)=
\begin{cases}
1,&s\in F_t,\\[4pt]
\displaystyle
\min_{a\in A_t(s)}
\max_{p\in\mathcal P_t(s,a)}
\sum_{s'\in\mathsf S_{t+1}}p(s')\overline V_{t+1}(s'),
&s\notin F_t.
\end{cases}
\tag{RB}
\]

Then (RB) equals (RR). In particular:

1. an optimal robust defense exists and can be chosen deterministic and
   Markov;
2. every inner maximum is attained by a deterministic Markov nature selector
   \(p_t^*(\cdot\mid s,a)\); for a polytope it may be chosen at an extreme
   point; and
3. when the controller uses a Bellman-minimizing policy, the Markov nature
   selector formed from the inner maximizers attains that policy's worst-case
   ruin probability.

#### Proof

The terminal identity is immediate. Assume the theorem holds from date
\(t+1\) onward, and fix a safe state \(s\). Write

\[
Q_t(s,a,p)
:=\sum_{s'}p(s')\overline V_{t+1}(s').
\]

For each \((s,a)\), \(Q_t\) is linear and continuous in \(p\). A maximum
therefore exists on every finite or compact-polytope ambiguity set. A linear
functional on a compact polytope has an extreme-point maximizer. The outer
minimum exists because \(A_t(s)\) is nonempty and finite.

Let \(a^*\) minimize the right-hand side of (RB), and after every possible next
state let the controller follow the induction-hypothesis robust-optimal Markov
continuation. Against any current nature choice \(p\) and any subsequent
nature strategy, conditional continuation ruin probability is at most
\(\overline V_{t+1}(s')\) in next state \(s'\). Hence this controller guarantees

\[
\sup_{\nu}\Pr_{t,s}^{\mu^*,\nu}(\tau_F\le T)
\le
\max_{p\in\mathcal P_t(s,a^*)}Q_t(s,a^*,p),
\]

which is the Bellman right-hand side.

Conversely, take any admissible controller policy, including a randomized and
history-dependent one. At the current history it induces a distribution
\(\alpha\) over \(A_t(s)\). Nature observes the realized action \(a\), so it
may select a maximizing \(p_a\in\mathcal P_t(s,a)\) separately for each action.
After the next state, rectangularity permits nature to paste in an
\(\varepsilon\)-worst continuation for the controller's actual continuation
policy, independently at every possible next state. By the induction
hypothesis, the resulting conditional probability is at least
\(\overline V_{t+1}(s')-\varepsilon\). (In this finite-horizon finite-state
model, exact worst-case continuation strategies also exist because the finite
product of the local compact choice sets is compact and the path probability
is continuous.) Letting \(\varepsilon\downarrow0\), the current controller's
worst-case ruin probability is at least

\[
\sum_a\alpha(a)
\max_{p\in\mathcal P_t(s,a)}Q_t(s,a,p)
\ge
\min_a\max_{p\in\mathcal P_t(s,a)}Q_t(s,a,p).
\]

The first construction attains the lower bound, proving (RB) and showing that
controller randomization or additional history cannot improve the robust
value. Choosing one minimizing action at each state gives a deterministic
Markov controller. Choosing one inner maximizer for every state-action pair
gives a deterministic Markov nature selector; along the minimizing controller,
backward induction makes all preceding inequalities equalities, so this
selector attains its worst case. \(\square\)

The proof uses “deterministic” for nature to mean selection of one transition
vector rather than randomization over vectors. The selected transition vector
itself generally produces a stochastic next state.

### Corollary 4.1 (nominal and ambiguity-set comparison)

Suppose a nominal kernel satisfies

\[
P_t^0(\cdot\mid s,a)\in\mathcal P_t(s,a)
\]

for every local state-action pair. With the same failure sets, action sets, and
policy class,

\[
V_t^{0}(s)\le\overline V_t(s).
\]

More generally, if
\(\mathcal P_t(s,a)\subseteq\mathcal P'_t(s,a)\) everywhere, then

\[
\overline V_t(s;\mathcal P)
\le
\overline V_t(s;\mathcal P').
\]

#### Proof

For every fixed controller policy, the nominal law is one admissible
rectangular nature selection, so its nominal ruin probability is no larger
than the supremum over nature. Taking the infimum over controller policies
gives the first inequality. The second follows either by the same policy-class
argument or directly from (RB), because every inner maximization is over a
superset. \(\square\)

### What Theorem 4 does not assert

The value in (RR) is explicitly

\[
\inf_{\text{controller policy}}
\sup_{\text{adaptive rectangular nature}}
\Pr(\text{ruin}).
\]

No interchange with \(\sup_\nu\inf_\pi\) is used or claimed. We do not claim a
game value for a nature-first information structure, a saddle point under a
different timing convention, or a Bellman recursion for nonrectangular
ambiguity. The local nature selector is proved to attain the worst case against
the Bellman-minimizing controller; it is not advertised as a solution to every
alternative zero-sum game formulation.

### Optional local lexicographic tie-break

Let \(c_t(s,a)\in\mathbb R\) be any fixed finite secondary action score, such
as immediately executable defense cost. Define the robust-optimal action set

\[
A_t^*(s):=
\operatorname*{arg\,min}_{a\in A_t(s)}
\max_{p\in\mathcal P_t(s,a)}
\sum_{s'}p(s')\overline V_{t+1}(s').
\]

Because \(A_t(s)\) is finite, one may choose

\[
\mu_t^{\mathrm{lex}}(s)
\in\operatorname*{arg\,min}_{a\in A_t^*(s)}c_t(s,a).
\]

This preserves the minimum robust ruin probability exactly and minimizes the
stated **one-step score among robust-Bellman-optimal actions at that state**.
It does not, without an additional augmented recursion, prove minimum lifetime
cost, conditional expected shortfall, or any other global secondary optimum.

---

## 6. Monotonicity and comparison

### Proposition 5 (elementary comparisons)

Holding all other model components fixed:

1. **More defensive actions cannot increase risk.** If
   \(A_t(s)\subseteq A'_t(s)\) for every safe \((t,s)\), and shared actions
   have the same transition kernels, then \(V'_t(s)\le V_t(s)\).
2. **A larger failure set cannot reduce risk.** If
   \(F_t\subseteq F'_t\) for all \(t\), with the same policies and dynamics,
   then \(V_t(s;F)\le V_t(s;F')\).
3. **A longer horizon cannot reduce risk.** For a consistently extended model,
   \(V_{0:T}(s)\le V_{0:T+1}(s)\).
4. **Bellman operators preserve order.** If \(v\le u\) pointwise, then
   \(B_tv\le B_tu\), where \(B_t\) is the right-hand side of (B).

#### Proof

The first claim follows because every old policy remains feasible in the
expanded policy class; equivalently, it follows from minimizing over a superset
at every Bellman step. The second follows from inclusion of the pathwise hitting
events for every fixed policy and then taking infima. For the third, restrict
any \((T+1)\)-horizon policy to its first \(T\) dates: its probability of ruin
by \(T\) is no greater than its probability of ruin by \(T+1\); now take the
appropriate infima. The fourth follows from positivity of transition
probabilities, summation, and minimization. \(\square\)

### Proposition 6 (safer-state comparison by coupling)

Let \(\preceq\) be a preorder on each \(\mathsf S_t\), where
\(s\preceq s'\) means that \(s'\) is at least as safe as \(s\). Assume:

1. the failure indicator is order-reversing:
   \(s\preceq s'\Rightarrow
   \mathbf 1_{F_t}(s)\ge\mathbf 1_{F_t}(s')\); and
2. for every safe ordered pair \(s\preceq s'\) and every
   \(a\in A_t(s)\), there is \(a'\in A_t(s')\) and a coupling \((Y,Y')\) of
   \(P_t(\cdot\mid s,a)\) and \(P_t(\cdot\mid s',a')\) such that
   \(Y\preceq Y'\) almost surely.

Then

\[
s\preceq s'\quad\Longrightarrow\quad V_t(s)\ge V_t(s')
\]

for all \(t\).

#### Proof

The terminal claim is assumption 1. Suppose \(V_{t+1}\) is order-reversing.
For any action \(a\) at \(s\), assumption 2 supplies an action \(a'\) at
\(s'\) and an ordered coupling. Hence

\[
\mathbb E[V_{t+1}(Y')]
\le \mathbb E[V_{t+1}(Y)].
\]

Use at \(s'\) the matching action for a minimizing action at \(s\), and then
minimize. This gives \(V_t(s')\le V_t(s)\). Failed states satisfy the same
inequality directly. Backward induction proves the result. \(\square\)

This proposition formalizes statements such as “more wealth, more collateral,
and weakly better liquidity reduce risk” only when action feasibility and
transition dominance actually satisfy the coupling conditions. Without those
conditions, wealth monotonicity is not automatic: a larger position financed by
more apparent wealth can carry tighter nonlinear obligations.

---

## 7. Shadow wealth and enforced wealth are different objects

Fix a coupling on the same return shocks \(R_{j+1}\) and external drains
\(L_{j+1}\). Let \((\bar q_j,\bar b_j)\) be a reference risky-position and
cash-account path that ignores enforcement and forced trading. Let
\(r_j^0\) be the net cash-account rate applied to \(\bar b_j\). Define shadow
wealth by

\[
\widetilde W_{j+1}
=\widetilde W_j
+\bar q_j^\top R_{j+1}
+\bar b_jr_j^0
-L_{j+1}.
\tag{SW}
\]

For an admissible defense policy \(\pi\), let \(q_j^{\pi,+}\) be its exposure
and \(b_j^{\pi,+}\) its cash balance after the decision and after paying the
nonnegative execution/transformation cost \(C_j^\pi\). Let \(r_j^\pi\) be the
net cash/funding rate applied to that balance. The cash-rate function may differ
between positive and negative balances; no sign is imposed on the resulting
carry term.

Its enforced wealth is

\[
\widehat W_{j+1}^{\pi}
=\widehat W_j^\pi
+(q_j^{\pi,+})^\top R_{j+1}
+b_j^{\pi,+}r_j^\pi
-L_{j+1}-C_j^\pi.
\tag{EW}
\]

### Proposition 7 (pathwise enforcement wedge)

If \(\widetilde W_0=\widehat W_0^\pi\), then on every shock path and for every
\(t\le \tau_F^\pi\) for which both ledgers follow (SW) and (EW),

\[
\widehat W_t^\pi-\widetilde W_t
=\sum_{j=0}^{t-1}
\left[
(q_j^{\pi,+}-\bar q_j)^\top R_{j+1}
+b_j^{\pi,+}r_j^\pi-\bar b_jr_j^0-C_j^\pi
\right].
\tag{W}
\]

Consequently:

1. if post-decision risky exposure, cash balance, and cash rate equal their
   reference counterparts, enforced wealth is no greater than shadow wealth
   pathwise because only \(-C_j^\pi\) remains;
2. when defense changes exposures, there is no universal pathwise or
   probabilistic ordering between shadow and enforced ruin; and
3. the law of \(\widetilde W\) alone does not identify Reachability Risk.

#### Proof

Subtract (SW) from (EW) and sum the one-period differences from \(0\) to
\(t-1\), which proves (W). Claim 1 follows by setting the risky and cash
exposures and rates equal to their reference counterparts. For claim 2,
changed risky exposure and differential cash/funding carry can each have
either sign, while execution/transformation cost is nonpositive in (W). The
explicit examples below exhibit both directions. Claim 3 follows because the
right-hand side depends on feasible controls, controlled exposures, cash and
funding state, and execution cost, none of which is determined by the shadow
law. \(\square\)

The time restriction matters for an absorbing implementation. After first
failure, the code freezes the enforced balance sheet in a cemetery convention
while continuing the shadow tape for diagnostics; (EW), and therefore (W), is
not asserted for that post-failure frozen ledger. Equivalently, (W) is an
identity for the pre-failure process stopped at \(\tau_F^\pi\), not a recovery
accounting theorem.

This is the precise version of the “wrong process” thesis. Variance, VaR, and
ES are distributional functionals of whichever loss variable is supplied;
drawdown is a path functional; factor exposure is model-dependent. They are not
all law-invariant objects of the same kind. The common vulnerability is more
specific: when they are computed on a no-enforcement shadow process, they omit
the controlled constraint, funding, collateral, and liquidity channel in (W).

---

## 8. Passive distance is not controlled reachability

### Counterexample 1 (same boundary distance and passive risk, different value)

Let \(T=1\), \(W_{\mathrm{survival}}=0\), and initial wealth be \(W_0=1\).
There is one risky asset with dollar exposure two and cash \(-1\). Its
deterministic simple return is \(R_1=-0.75\), which lies in the implemented
return domain \((-1,\infty)\). The reference shadow portfolio holds that
levered book, so

\[
\widetilde W_1=2(1-0.75)-1=-0.5
\]

in both systems. Thus both systems have:

- the same initial passive distance \(W_0-W_{\mathrm{survival}}=1\);
- the same complete shadow-wealth law;
- the same passive/no-action ruin probability, equal to one; and
- the same shadow VaR, ES, and drawdown at every level for which they are
  defined.

In system A, the initial action set is

\[
A_0^A=\{\text{hold},\text{liquidate}\}.
\]

Liquidation sells the two-dollar risky exposure, repays the negative cash
balance, and costs \(0.1\), giving

\[
\widehat W_1^{\mathrm{liquidate}}=1-0.1=0.9>0.
\]

Hence \(V_0^A=0\). In system B, a market-access or mandate restriction leaves

\[
A_0^B=\{\text{hold}\},
\]

so \(\widehat W_1=-0.5\) and \(V_0^B=1\).

Therefore no statistic determined only by passive distance and the passive
shadow path can equal the controlled reachability value in general. What
matters is whether a feasible route exists and what that route does to future
states.

### Counterexample 2 (enforcement can make a safe shadow path fail)

Again let \(T=1\), \(W_0=1\), and the threshold be zero, but take
\(R_1=0\). Shadow wealth stays at one and never fails. Suppose a binding
collateral rule permits only a mandatory transformation action with cost two.
Then enforced wealth is \(-1\), so shadow ruin probability is zero while
enforced ruin probability is one.

Together, the two counterexamples prove there is no universal inequality in
either direction between a shadow-path risk statistic and optimal enforced
reachability. Additional assumptions can create an ordering, but the ordering
is not part of the primitive itself.

---

## 9. What the proved object is—and is not

### Proved here

- Reachability Risk is a controlled hitting probability on an explicitly
  enforced state process.
- Finite-state, finite-horizon values are computable by backward induction.
- An optimal deterministic Markov defense exists in that model.
- Ruin reachability and survival viability are exact complements.
- Almost-sure survival has the viability-kernel recursion (VK).
- Recovery-before-ruin is a standard reach-avoid problem with an exact Bellman
  recursion.
- Under finite state-action rectangular ambiguity, robust reachability has the
  exact min-action/max-kernel recursion (RB), with a deterministic Markov
  defense and an attaining local nature selector.
- A nominal reachability value is no greater than the robust value whenever the
  nominal kernel belongs to every local ambiguity set.
- More admissible defensive routes weakly reduce modeled ruin probability;
  larger failure sets and longer horizons weakly increase it.
- Safer states reduce risk under the stated action-and-transition coupling
  conditions.
- Before first failure/stopping, shadow and enforced wealth differ by the exact
  exposure, carry, and dissipation wedge (W).
- Passive boundary distance and the entire passive shadow law can be identical
  while optimal reachability differs maximally.

### Not proved here

- that observed financial crises are predominantly caused by constraint
  enforcement;
- that Reachability Risk forecasts realized failures better than VaR, ES,
  stress tests, liquidity-adjusted VaR, or passive distance-to-default;
- that a calibrated defense policy is executable at modeled prices and sizes;
- that XPD/TDP is the correct dissipation kernel;
- that the state is observable or Markov at the selected frequency;
- that transition probabilities are stable under strategic use of the model;
- that a calibrated ambiguity set has correct coverage or that ambiguity is
  state-action rectangular;
- that \(\inf_\pi\sup_\nu\) equals \(\sup_\nu\inf_\pi\) under a different
  information structure;
- that the value is convex, coherent, law-invariant, or elicitable as a scalar
  risk measure;
- that finite-state discretization preserves the continuous-market value within
  any stated error;
- that a multi-agent equilibrium or market-wide fixed point exists; or
- that the framework is novel.

The theoretical result is therefore strong but bounded: once the enforced
state, feasible controls, failure event, and transition kernel are specified,
the best-defense ruin probability and policy are mathematically well defined
and exactly solvable in the finite model. Whether that object is an important
financial discovery is an empirical and prior-art question, not a consequence
of the Bellman proof. The same boundary applies to the robust theorem:
rectangular ambiguity makes the stated worst-case control problem solvable; it
does not establish that the ambiguity sets are empirically correct.
