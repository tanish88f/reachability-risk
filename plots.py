"""Draw the paper's figures and the README figure from the saved results. Run: python plots.py

The second figure solves one small model, which takes about two seconds.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from figstyle import BLUE, BLUES, COL, FULL, GREY, INK, LIGHT, ORANGE, clean, dot, panel, plt, save  # noqa: E402
from figstyle import rows as names  # noqa: E402

FIG = ROOT / "paper" / "figs"


def load(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def summary():
    fig = plt.figure(figsize=(FULL, 2.4))
    a, b, c = (fig.add_axes([left, .2, width, .64]) for left, width in ((.135, .2), (.47, .19), (.80, .19)))

    twin, mix = load("bank_results.json")["twin_experiment"], load("ldi_results.json")["counterexample"]
    pairs = [(twin["Silicon Valley Bank, as reported"], "passive_ruin", "robust_ruin"),
             (twin["Twin: same book, all available-for-sale"], "passive_ruin", "robust_ruin"),
             (mix["pooled_rich"], "ldi_passive_ruin", "ldi_robust_ruin"), (mix["gilt_rich"], "ldi_passive_ruin", "ldi_robust_ruin")]
    y = [3.3, 2.3, 1, 0]
    passive, best = ([100 * r[k] for r, *ks in pairs for k in (ks[i],)] for i in (0, 1))
    a.hlines(y, best, passive, color=LIGHT, lw=2.8)
    dot(a, passive, y, GREY, label="does nothing")
    dot(a, best, y, BLUE, label="defends itself")
    for yi, v, w in zip(y, best, passive):
        a.text(v, yi - .2, f"{v:.0f}", ha="center", va="top", fontsize=7)
        a.text(w + 4, yi, f"{w:.0f}", va="center", fontsize=7)
    names(a, ["Silicon Valley\nBank, 2022", "same bank, all\nbonds for sale", "pension scheme,\nslow assets", "pension scheme,\nfast assets"], y)
    a.set_xlim(-4, 114)
    a.set_ylim(-.75, 4.55)
    a.set_xticks([0, 50, 100])
    a.set_xlabel("probability of ruin (%)")
    a.legend(loc="upper left", bbox_to_anchor=(-.72, 1.07), ncol=2, handletextpad=.1, columnspacing=.9)
    clean(a, "x")
    panel(a, "a", "Same distance, different fate", x=-.66)

    d = load("within_date_check.json")
    y, ticks = [3.35, 2.45, 1, .1], []
    for (hi, lo), key in zip(((y[0], y[1]), (y[2], y[3])), ("breach, no defense", "breach, fixed waterfall")):
        for yi, step, color, label in ((hi, "add passive", GREY, "passive model"), (lo, "add controlled, nominal, given passive", BLUE, "control")):
            v = 100 * d[key][step]["delta_r2"]
            b.hlines(yi, 0, v, color=color, lw=6.5)
            b.text(v + .12, yi, f"{v:.2f}", va="center", fontsize=7)
            ticks.append(label)
    names(b, ticks, y)
    b.text(0, 3.75, "schemes cannot act", fontsize=7, va="bottom", ha="left", style="italic")
    b.text(0, 1.4, "schemes act", fontsize=7, va="bottom", ha="left", style="italic")
    b.set_xlim(0, 5)
    b.set_ylim(-.75, 4.55)
    b.set_xlabel("$R^2$ added (points)")
    clean(b, "x")
    panel(b, "b", "What control adds", x=-.52)

    auc = load("bank_results.json")["discrimination"]
    rows = [("nonperforming_ratio", "bad loans"), ("leverage_ratio", "leverage"), ("uninsured_share", "uninsured\ndeposits"), ("bank_robust_ruin", "controlled\nruin")]
    y = [3.6, 2.6, 1.6, .4]
    late, early = ([auc[k][w] for k, _ in rows] for w in ("liquidity-wave", "credit-wave"))
    c.plot([.5, .5], [-.35, 4.1], color=INK, lw=.8, zorder=1)
    c.hlines(y, early, late, color=LIGHT, lw=2.8)
    dot(c, early, [v + .1 for v in y], BLUE, label="2006–13, 217 failures")
    dot(c, late, [v - .1 for v in y], ORANGE, hollow=True, label="2019–24, 4 failures")
    names(c, [n for _, n in rows], y)
    c.set_xlim(.27, 1.03)
    c.set_ylim(-.35, 5.45)
    c.set_xticks([.5, 1], ["0.5", "1"])
    c.set_xlabel("ranking of failed banks (AUC)")
    c.legend(loc="upper left", bbox_to_anchor=(-.1, 1.07), ncol=1, handletextpad=.1, labelspacing=.2)
    clean(c, "x")
    panel(c, "c", "Bank failures", x=-.52)
    save(fig, "summary", FIG, ROOT / "figures/summary.png")


def midpoint():
    """Ruin against collateral for three amounts of cash in transit, and three balance sheets on one line."""
    import run_axiom_probe as probe

    config, model = probe.LDIConfig(), probe.reference_model()
    fund = probe.LDIFundSpec(name="gilt_rich", initial_buffer=0.05, routes=probe._routes(True))
    engine = probe.LDIReachabilityEngine(config, fund)
    value = engine.value_tables(model=model, ambiguity_budget=config.ambiguity_budget)["robust"]
    ruin = lambda i, q: 100 * value[(i, q, q, 0, model.current_regime)]  # noqa: E731
    grid, points = [100 * g for g in engine.buffer_grid[:9]], [(2, 2), (3, 1), (4, 0)]
    fig = plt.figure(figsize=(COL, 1.95))
    ax = fig.add_axes([.115, .19, .87, .78])
    for q, color, label, at in ((0, BLUES[0], "none", (3.1, 43)), (1, BLUES[1], "some", (.95, 47)), (2, BLUES[3], "most", (.1, 35))):
        ax.plot(grid, [ruin(i, q) for i in range(9)], color=color, label=label)
    x, v = [grid[i] for i, _ in points], [ruin(*p) for p in points]
    ax.plot(x, v, color=ORANGE, lw=1, ls=(0, (2, 2)))
    dot(ax, x[::2], v[::2], INK)
    dot(ax, x[1], v[1], ORANGE)
    ax.text(x[0] - .15, v[0] - 1.5, f"A  {v[0]:.1f}", ha="right", va="top", fontsize=7)
    ax.text(x[2] + .25, v[2] + .5, f"B  {v[2]:.1f}", va="bottom", fontsize=7)
    ax.annotate(f"halfway  {v[1]:.1f}", (x[1], v[1]), (x[1] + .5, v[1] + 13), fontsize=7, arrowprops=dict(arrowstyle="-", color=INK, lw=.6, shrinkB=3))
    ax.set_xlim(0, grid[-1])
    ax.set_ylim(0, 70)
    ax.set_xlabel("collateral held today (% of assets)")
    ax.set_ylabel("probability of ruin (%)")
    ax.legend(title="cash in transit", title_fontsize=7, loc="upper right")
    clean(ax)
    save(fig, "midpoint", FIG)


if __name__ == "__main__":
    summary()
    midpoint()
    print("wrote paper/figs/*.pdf and figures/summary.png")
