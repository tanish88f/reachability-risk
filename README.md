# Can it defend itself? Ruin risk when actions are constrained

Two institutions can be equally far from a margin call, hold the same assets and face the same shocks. One
survives because it can act in time and the other cannot. This project computes the smallest probability of
ruin an institution can reach with the actions its constraints allow, and tests whether that number is worth
having.

![Three panels. a: in the model, Silicon Valley Bank at the end of 2022 has a 96% chance of ruin if it does nothing and 90% if it defends itself. With the same bonds available for sale it is 96% and 10%. b: for pension schemes, control adds nothing when they cannot act and 0.69 points of R-squared when they can. c: ranking of failed banks, where the controlled ruin measure is near chance in 2006–2013 and simple ratios do far better.](figures/summary.png)

**The mechanism is real. As a forecasting tool the measure is not supported.** It failed the retail and bank
tests. The pension test met three of its five conditions: the measure ranks stylized schemes on a given day, but
it does not time them.

The paper is [paper/main.pdf](paper/main.pdf). It is a working paper and has not been peer reviewed.

## The idea

Put every constraint into the set of available actions `A(s)`: margin, settlement time, collateral rules,
market depth. Then solve

```
V(s) = smallest probability, over all allowed policies, of hitting the failure set before time T
```

by dynamic programming. The passive version uses the policy that never acts. The gap between the two is what
the ability to respond is worth. The recursion is standard; the paper cites where it comes from.

## What is proved

| | Result |
|---|---|
| Theorem 1 | The recursion gives the smallest ruin probability, and a simple policy attains it. |
| Theorem 2 | The same with an adversarial model, when the uncertainty is separate for each state and action. |
| Proposition 2 | No statistic of the undefended wealth path determines the answer: it can be anything from zero up to the undefended ruin probability. |

A search of one solved model shows that the measure is monotone there and does not depend on size, but the midpoint of two
balance sheets can be riskier than either. It orders balance sheets. It is not a coherent risk measure.

## What the data show

| Setting | Result |
|---|---|
| Levered retail account, 1,043 weeks | 0 of 15 tests passed. An option overlay built on it lost to simpler rules in backtest. |
| Ten stylized pension schemes on UK gilt yields | It ranks schemes within a date. Much of that comes from the passive model. As a timing signal it fails 119 of 120 tests. |
| 4,584 U.S. banks, 226 failures | It adds nothing detectable to standard ratios (p = 0.64). In 2019–2024 it ranks failures well, but there are only four. |

Panel b of the figure separates control from the rest of the model. Control adds information only for
the outcome in which the schemes act. That outcome is simulated, so this checks that the model measures what
it claims to. It is not evidence about real schemes. I ran this check after seeing the other results.

## Run it

```bash
pip install -e ".[dev,alpha]"
python -m pytest                      # under a minute
python plots.py                       # the figures
python run_within_date_check.py       # control against the passive model, a few seconds
python -m reachability_risk.cli crucible --seed 2026 --paths 20000 --output crucible.json
```

The three studies download their data and take much longer:

```bash
python run_alpha_backtest.py          # retail account: CBOE, FRED and S&P 500 data
python run_ldi_kill_test.py           # pension schemes: Bank of England yields
python run_bank_fragility.py          # banks: FDIC reports, about 90 MB
python run_axiom_probe.py             # the axiom search
```

I have not rerun these three studies from fresh downloads for this release. The saved outputs in `reports/`
are from the original runs, and the pension regressions were rebuilt from the derived panel in `data/`.

## Where the numbers come from

| Result | Script | Saved output |
|---|---|---|
| Synthetic checks | `reachability_risk.cli crucible` | `reports/constructed_world_results.json` |
| Axioms | `run_axiom_probe.py` | `reports/axiom_probe.json` |
| Retail account | `run_alpha_backtest.py` | `reports/alpha_results.json` |
| Pension schemes | `run_ldi_kill_test.py` | `reports/ldi_results.json`, `reports/ldi_gates.csv` |
| Control against passive | `run_within_date_check.py` | `reports/within_date_check.json` |
| Banks | `run_bank_fragility.py` | `reports/bank_results.json` |

## Limits

- The models are small and discretized, with no bound on the discretization error.
- The model's probabilities are two to ten times too high where they were compared with frequencies.
- The retail account and pension schemes are constructed. Only the prices behind them are real.
- The pass conditions were written before the results, but not registered with anyone else.

This is research on a risk measure. It is not investment advice or a trading strategy, and nothing here
describes the current condition of any bank.

## What's here

```
paper/                    the paper and its LaTeX source
src/reachability_risk/    the solver, constraint models and the three applications
run_*.py                  one script per study
reports/                  saved results (no raw market data)
data/                     derived pension panel (no yields)
tests/                    solver checks against brute force, accounting checks, software tests
docs/                     theory, protocols, results and the record of failed tests
```

To cite the paper: Singh, T. (2026). *Controlled Ruin Under Binding Constraints: What Passive Distance Misses, and When It Matters*. Preprint.
https://github.com/tanish88f/reachability-risk

DOIs are reserved for the paper (10.6084/m9.figshare.35469004) and the code (10.6084/m9.figshare.35469007). They are not active yet,
so please cite this repository for now. See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper and its
figures are © Tanish Singh, available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
