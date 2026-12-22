"""Draw the README figure from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, MUTED, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#b9b9b9"


def load(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [1, 1.15]})
    twin = load("bank_results.json")["twin_experiment"]
    svb = next(v for k, v in twin.items() if k.startswith("Silicon"))
    alt = next(v for k, v in twin.items() if k.startswith("Twin"))
    y = [2.2, 1.0]
    for off, key, c in ((0.18, "passive_ruin", GREY), (-0.18, "robust_ruin", BLUE)):
        vals = [svb[key], alt[key]]
        a.barh([v + off for v in y], vals, height=0.32, color=c)
        for yi, v in zip(y, vals):
            a.text(v + 0.015, yi + off, f"{v:.0%}", va="center", fontsize=9.5)
    a.set_yticks(y, ["Silicon Valley Bank\nend of 2022", "Same bank, all bonds\navailable for sale"])
    a.text(0.02, 2.38, "if it does nothing", va="center", fontsize=9, color=INK)
    a.text(0.02, 2.02, "if it defends itself", va="center", fontsize=9, color="white")
    a.set_xlim(0, 1.1)
    a.set_ylim(0.5, 2.75)
    a.set_xticks([])
    a.set_title("Model probability of ruin", loc="left", fontsize=11, pad=10)

    d = load("within_date_check.json")
    ys = [2.2, 1.0]
    labels = ["Schemes cannot\ndefend themselves", "Schemes follow a\nfixed defense"]
    for yi, k in zip(ys, ("breach, no defense", "breach, fixed waterfall")):
        p = d[k]["add passive"]["delta_r2"] * 100
        q = d[k]["add controlled, nominal, given passive"]
        b.barh(yi, p, height=0.4, color=GREY)
        b.barh(yi, q["delta_r2"] * 100, left=p + 0.02, height=0.4, color=ORANGE)
        b.text(p + q["delta_r2"] * 100 + 0.1, yi, f"control adds {q['delta_r2']*100:.2f}  (t = {q['t']:.1f})",
               va="center", fontsize=9.5)
        b.text(0.06, yi + 0.29, "passive model", fontsize=9, color=MUTED, va="center")
    b.set_yticks(ys, labels)
    b.set_xlim(0, 6)
    b.set_ylim(0.5, 2.75)
    b.set_title("R\u00b2 added to simple ratios (points)", loc="left", fontsize=11, pad=10)
    b.grid(axis="x", color=GRID, lw=0.8)
    for ax in (a, b):
        ax.set_axisbelow(True)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
        ax.tick_params(axis="y", colors=INK)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(ROOT / "figures" / "summary.png", dpi=170, facecolor="white")
    print("wrote figures/summary.png")


if __name__ == "__main__":
    main()
