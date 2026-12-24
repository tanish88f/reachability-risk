"""Draw the paper's figures and the README figure from the saved results. Run: python plots.py

The second figure solves one small model, which takes about two seconds.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from figstyle import (BLUE, BLUES, COL, DASH, FAINT, FULL, GREY, INK, LIGHT, MUTED, ORANGE, RUSTS, SEQ_BLUE, SEQ_RUST,  # noqa: E402
                      clean, dot, label, panel, plt, rows as names, save)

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
        a.text(v, yi - .2, f"{v:.0f}", ha="center", va="top", fontsize=7, color=BLUE)
        a.text(w + 4, yi, f"{w:.0f}", va="center", fontsize=7)
    names(a, ["Silicon Valley\nBank, 2022", "same bank, all\nbonds for sale", "pension scheme,\nslow assets", "pension scheme,\nfast assets"], y)
    a.set_xlim(-4, 114)
    a.set_ylim(-.75, 4.55)
    a.set_xticks([0, 50, 100])
    a.set_xlabel("probability of ruin (%)")
    a.legend(loc="upper left", bbox_to_anchor=(-.72, 1.07), ncol=2, handletextpad=.1, columnspacing=.9)
    clean(a, "x")
    panel(a, "a", "Same distance, different fate", dx=-.66)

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
    panel(b, "b", "What control adds", dx=-.52)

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
    panel(c, "c", "Bank failures", dx=-.52)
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
    ax.annotate(f"H (halfway)  {v[1]:.1f}", (x[1], v[1]), (x[1] + .5, v[1] + 13), fontsize=7, arrowprops=dict(arrowstyle="-", color=INK, lw=.6, shrinkB=3))
    ax.set_xlim(0, grid[-1])
    ax.set_ylim(0, 70)
    ax.set_xlabel("collateral held today (% of assets)")
    ax.set_ylabel("probability of ruin (%)")
    ax.legend(title="cash in transit", title_fontsize=7, loc="upper right")
    clean(ax)
    save(fig, "midpoint", FIG)


def mechanism(ax):
    """One step of the solved pension model, drawn: the call is paid before requested cash lands."""
    from matplotlib.patches import FancyBboxPatch
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, face, edge, color=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.22", fc=face, ec=edge, lw=.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=color, linespacing=1.05)

    def arrow(p, q, color=INK, **kw):
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=color, lw=.8, mutation_scale=7, shrinkA=0, shrinkB=0, **kw))

    box(.1, 7.5, 3.3, 1.7, "yields jump:\nmargin call", "#f6e0d4", ORANGE)
    box(6.5, 7.5, 3.4, 1.7, "collateral\nposted today", "#dbe6f3", BLUE)
    arrow((3.45, 8.35), (6.45, 8.35), ORANGE)
    ax.text(4.95, 8.55, "1. paid first", ha="center", va="bottom", fontsize=6.6, color=ORANGE)
    box(.1, .5, 3.9, 1.7, "call larger than\ncollateral: ruin", "#ffffff", RUSTS[3], RUSTS[3])
    arrow((2.05, 7.45), (2.05, 2.25), RUSTS[3], linestyle=(0, (3, 2)))
    box(5.9, 4.3, 4, 1.5, "cash due\nnext step", "#ffffff", BLUE)
    box(5.9, 2.2, 4, 1.5, "cash due\nin two steps", "#ffffff", BLUE)
    arrow((7.9, 5.85), (7.9, 7.45), BLUE)
    ax.text(7.7, 6.65, "2. then lands", ha="right", va="center", fontsize=6.6, color=BLUE)
    arrow((7.9, 3.75), (7.9, 4.25), BLUE)
    box(5.9, .1, 4, 1.4, "3. ask for more:\nrepo, sale, sponsor", "#eef1f4", MUTED)
    arrow((7.9, 1.55), (7.9, 2.15), MUTED)


def state_map():
    """Ruin at every state of the solved model, with and without defence."""
    import run_axiom_probe as probe

    config, model = probe.LDIConfig(), probe.reference_model()
    fund = probe.LDIFundSpec(name="gilt_rich", initial_buffer=0.05, routes=probe._routes(True))
    engine = probe.LDIReachabilityEngine(config, fund)
    tables = engine.value_tables(model=model, ambiguity_budget=config.ambiguity_budget)
    n = 9
    grid = [100 * g for g in engine.buffer_grid[:n]]
    queues = sorted(((i, j) for i in range(3) for j in range(3)), key=lambda q: (q[0] + q[1], q[0]))
    values = {k: np.array([[100 * tables[k][(b, q1, q2, 0, model.current_regime)] for b in range(n)] for q1, q2 in queues])
              for k in ("passive", "nominal", "robust")}
    gain = values["passive"] - values["nominal"]      # same model, so acting can only help
    assert gain.min() > -1e-9
    cash = [100 * g for g in engine.pipeline_grid]

    fig = plt.figure(figsize=(FULL, 2.6))
    m = fig.add_axes([.004, .03, .245, .87])
    mechanism(m)
    m.set_title("(a)  One step of the model", loc="left", pad=5)
    b = fig.add_axes([.37, .165, .265, .735])
    c = fig.add_axes([.67, .165, .265, .735])
    edges = np.arange(n + 1) - .5
    for ax, data, cmap, top, letter, title in ((b, values["robust"], SEQ_RUST, 75, "b", "Ruin with the best defence (%)"),
                                               (c, gain, SEQ_BLUE, float(np.ceil(gain.max())), "c", "Ruin removed by acting, no adversary (points)")):
        ax.pcolormesh(edges, np.arange(len(queues) + 1) - .5, data, cmap=cmap, vmin=0, vmax=top, edgecolors="white", linewidth=.6)
        for r in range(len(queues)):
            for k in range(n):
                v = data[r, k]
                ax.text(k, r, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if v > .6 * top else INK)
        ax.set_xticks(range(0, n, 2), [f"{grid[k]:.1f}" for k in range(0, n, 2)])
        ax.set_yticks(range(len(queues)), [f"{cash[q1]:.1f} + {cash[q2]:.1f}" for q1, q2 in queues] if ax is b else [])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("collateral held today (% of assets)")
        panel(ax, letter, title)
    b.set_ylabel("cash due next step + in two (%)", labelpad=2)
    from matplotlib.patches import Rectangle
    row = {q: r for r, q in enumerate(queues)}
    for name, (k, q) in (("A", (2, 2)), ("H", (3, 1)), ("B", (4, 0))):
        b.add_patch(Rectangle((k - .5, row[(q, q)] - .5), 1, 1, fill=False, ec=BLUES[4], lw=1.5))
        b.text(k + .46, row[(q, q)] + .46, name, ha="right", va="top", fontsize=6.6, color=BLUES[4], fontweight="bold")
    save(fig, "state_map", FIG, ROOT / "figures/state_map.png")


if __name__ == "__main__":
    summary()
    midpoint()
    state_map()
    print("wrote paper/figs/*.pdf and figures/*.png")
