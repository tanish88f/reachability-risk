# Lean proofs

Lean 4 (toolchain in `lean-toolchain`) with Mathlib. No `sorry` and no added axioms; `Axioms.lean` prints what
each theorem depends on.

```bash
lake exe cache get
lake build
```

| Lean theorem (`ControlledRuin.`) | Statement of the paper | What is and is not formalized |
|---|---|---|
| `value_le_ruin`, `exists_optimal` | Theorem 1, the recursion | No randomized Markov policy does better than the recursion, and a deterministic Markov policy attains it. History-dependent policies are not formalized, and neither is the viability kernel. |
| `band` | Theorem 3(a) | For any finite measure and finite `κ`, with the lowest wealth of each policy given as a function and the never-acting policy among them. |
| `band_attained`, `band_midpoint` | Theorem 3(b), (c) | The arithmetic only: the choice of the granting probability and the two midpoint bounds. The institution constructed in (b) is not formalized. |
| `ruinLine_eq`, `average_fails`, `line_not_quasiconvex` | Theorem 4(b) | With the call certain (`q = 1`); in the paper `q` multiplies the indicator. |
| `passive_quasiconvex` | Theorem 4(a) | With the call certain. |
| `divisible_survival`, `divisible_quasiconvex` | Theorem 4(c) | With the call certain. |

Theorem 2 (the robust recursion) and Proposition 2 are not formalized.
