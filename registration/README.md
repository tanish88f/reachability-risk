# Pass conditions and their outcomes

The records of the three tests in the paper, kept as written, except that the ledger's closing notes on how to word
claims are left out. They were planning notes and record no test.

| File | What it holds |
|---|---|
| `KILL_GATE_LEDGER.md` | Each claim, the test that could end it, and the outcome. |
| `EMPIRICAL_PROTOCOL.md` | The constructed worlds and the rules for passing or dropping a claim. |
| `ALPHA_RESULTS.md` | The retail account. |
| `LDI_RESULTS.md` | The pension schemes. |
| `BANK_RESULTS.md` | U.S. banks. |

The pass conditions were written before the results and were not registered with an outside party; "pre-registered"
in these files means no more than that. File names inside them follow an earlier layout of this repository:
`run_alpha_backtest.py`, `run_ldi_kill_test.py`, `run_bank_fragility.py` and `run_axiom_probe.py` are now
`analysis/retail_study.py`, `analysis/pension_study.py`, `analysis/bank_study.py` and `analysis/axiom_probe.py`,
and the theory notes they cite are replaced by the paper. The synthetic check the paper quotes is recomputed by
`analysis/two_step.py`. Where a record and the paper differ, the paper is current.
