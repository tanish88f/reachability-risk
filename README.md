# Controlled ruin under binding constraints

Two institutions can hold the same assets and face the same shocks, yet one survives because it can act in time.
The paper studies the smallest ruin probability the allowed actions can reach, `V`, proves what the untouched
wealth path can and cannot say about it, and tests whether knowing it helps to forecast.

![Left: wealth starts at 1 and may be lifted by at most kappa; the smallest ruin probability can be anywhere between two curves. Right: collateral and cash of an institution facing a margin call; two safe balance sheets average to one that fails when the only credit line is all-or-nothing.](figures/principle.png)

## What is proved

| | Result |
|---|---|
| Theorems 1 and 2 | A recursion gives `V`, and the same with an adversarial model (standard results, stated with their assumptions). |
| Theorem 3 | If acting can lift the lowest wealth by at most `kappa`, then `P(M0 <= -kappa) <= V <= P(M0 <= 0)`, where `M0` is the lowest untouched wealth. Every value in between occurs, so no number computed from the distribution of the untouched path and `kappa` can promise better than the midpoint. |
| Theorem 4 | With one all-or-nothing credit line, two balance sheets that can never fail average to one that always fails (when the margin call is certain). A divisible line removes this. |

## What the data show

| Setting | Result |
|---|---|
| Levered retail account, 1,043 weeks | 0 of 15 predictive tests passed. An option overlay built on the value lost to simpler rules in backtest. |
| Ten stylized pension schemes on UK gilt yields | The value ranks schemes on a given date, but a model that never acts does much of the same. As a timing signal it fails 119 of 120 tests. |
| 4,584 U.S. banks, 226 failures | It adds nothing detectable to standard ratios (p = 0.64). |

As a forecasting tool the measure is not supported. What remains is a planning tool: for a named institution it
says which funding route survival depends on.

## Run it

```bash
pip install -r requirements.txt
python reproduce.py            # about a minute: recomputes what needs no download, checks the paper's numbers
python reproduce.py --slow     # reruns the three studies from public downloads (the bank reports are about 90 MB)
python -m pytest -q tests
cd lean && lake exe cache get && lake build
```

The market series and bank call reports are downloaded from their publishers and are not redistributed, so
`reproduce.py` checks the three studies against the saved reports in `reports/`, which came from the original
runs.

## Files

| Path | What it is |
|---|---|
| `paper/` | the paper and its LaTeX source |
| `reproduce.py` | recomputes and checks the paper's numbers |
| `analysis/` | figure script, two-step example, property search, within-date check, the three studies |
| `src/reachability_risk/` | recursions, funding routes, and the pension, bank and retail models |
| `reports/` | saved results (no raw market data) |
| `data/` | derived pension panel (no yields) |
| `tests/` | the four theorems on small exactly solved worlds, and the saved results |
| `lean/` | Lean 4 proofs of the core statements |
| `registration/` | pass conditions written before the results, and the outcomes |

The paper is [paper/main.pdf](paper/main.pdf), a working paper that has not been peer reviewed. This is research
on a risk measure, not investment advice, and nothing here describes the current condition of any bank.

## Citation

Singh, T. (2026). *Controlled Ruin Under Binding Constraints: What Passive Distance Misses, and When It
Matters*. Working paper, version 1.0. https://github.com/tanish88f/reachability-risk

DOIs are reserved for the paper (10.6084/m9.figshare.35469004) and the code (10.6084/m9.figshare.35469007). They
are not active yet, so please cite this repository for now. See also [CITATION.cff](CITATION.cff).

## Licence

Code: [MIT](LICENSE). The paper and its figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

© 2026 Tanish Singh, Iowa State University.
