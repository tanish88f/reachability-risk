"""Does control add information once the passive version of the same model is included?

Rebuilds the within-date pension regressions from the derived panel in data/, then adds the controlled ruin
probability to a baseline that already holds the passive one, and the other way round. Standard errors sum the
scores by date and use a Bartlett kernel with 8 weekly lags. Writes reports/within_date_check.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ["yield_headroom_bp", "fast_liquidity_headroom_bp", "total_liquidity_headroom_bp", "headroom_over_vol",
        "fast_headroom_over_vol", "total_headroom_over_vol"]
MODELS = {"passive": "ldi_passive_ruin", "controlled, nominal": "ldi_nominal_ruin",
          "controlled, robust": "ldi_robust_ruin"}
OUTCOMES = {"breach, no defense": "forward_passive_breach", "breach, fixed waterfall": "forward_waterfall_breach"}
LAGS = 8


def fit(d, y, cols, dates):
    """R-squared, and the t statistic of the last column."""
    x, y = d[cols].to_numpy(), d[y].to_numpy()
    b, *_ = np.linalg.lstsq(x, y, rcond=None)
    e = y - x @ b
    s = pd.DataFrame(x * e[:, None]).groupby(dates).sum().to_numpy()
    meat = s.T @ s
    for lag in range(1, LAGS + 1):
        g = s[lag:].T @ s[:-lag]
        meat += (1 - lag / (LAGS + 1)) * (g + g.T)
    bread = np.linalg.pinv(x.T @ x)
    v = bread @ meat @ bread
    return 1 - e @ e / (y @ y), b[-1] / np.sqrt(v[-1, -1])


def main():
    p = pd.read_csv(ROOT / "data" / "pension_panel_derived.csv")
    cols = BASE + list(MODELS.values()) + list(OUTCOMES.values())
    d = p[cols] - p.groupby("date")[cols].transform("mean")
    dates = p["date"].to_numpy()
    out = {}
    for label, y in OUTCOMES.items():
        r0, _ = fit(d, y, BASE, dates)
        res = {"baseline_r2": r0}
        for name, c in MODELS.items():
            r, t = fit(d, y, BASE + [c], dates)
            res[f"add {name}"] = {"delta_r2": r - r0, "t": t}
        rp, _ = fit(d, y, BASE + [MODELS["passive"]], dates)
        for name in ("controlled, nominal", "controlled, robust"):
            r, t = fit(d, y, BASE + [MODELS["passive"], MODELS[name]], dates)
            res[f"add {name}, given passive"] = {"delta_r2": r - rp, "t": t}
            rc, _ = fit(d, y, BASE + [MODELS[name]], dates)
            r, t = fit(d, y, BASE + [MODELS[name], MODELS["passive"]], dates)
            res[f"add passive, given {name}"] = {"delta_r2": r - rc, "t": t}
        out[label] = json.loads(json.dumps(res), parse_float=lambda v: round(float(v), 6))
    text = json.dumps(out, indent=2) + "\n"
    (ROOT / "reports" / "within_date_check.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
