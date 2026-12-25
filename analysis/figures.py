"""The three figures of the paper. reproduce.py calls them; they use the saved results and the solved model."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "src")]

from figstyle import (BAND_BLUE, BLUE, BLUES, COL, DASH, FAINT, FULL, GREY, INK, LIGHT, MUTED, ORANGE, RUSTS,  # noqa: E402
                      SEQ_BLUE, SEQ_RUST, clean, dot, label, panel, plt, rows as names, save)

FIG = ROOT / "paper" / "figs"


def load(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def normal_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def lowest_wealth_cdf(x, start=1.0, sigma=1.0):
    """P(lowest wealth <= x) for driftless Brownian wealth over one period (reflection principle)."""
    return 2 * normal_cdf((x - start) / sigma) if x < start else 1.0


def principle(png=None):
    """(a) the interval of Theorem 3; (b) the averaging failure of Theorem 4."""
    from matplotlib.patches import Polygon
    fig = plt.figure(figsize=(FULL, 2.45))
    a = fig.add_axes([.07, .165, .40, .74])
    b = fig.add_axes([.60, .165, .39, .74])

    kappa = np.linspace(0.0, 2.5, 251)
    p = lowest_wealth_cdf(0.0)
    low = np.array([lowest_wealth_cdf(-k) for k in kappa])
    a.fill_between(kappa, 100 * low, 100 * p, color=BAND_BLUE, lw=0)
    a.axhline(100 * p, color=GREY, lw=1.6)
    a.plot(kappa, 100 * low, color=BLUE, lw=1.6)
    a.plot(kappa, 100 * (low + p) / 2, color=INK, lw=.8, ls=DASH)
    label(a, 2.48, 100 * p + 1.0, "ruin if nobody acts, $p$", color=MUTED, ha="right", va="bottom")
    label(a, 2.48, 2.2, r"$\mathsf{P}(M^0\leq-\kappa)$", color=BLUE, ha="right", va="bottom")
    label(a, 2.48, 17.4, "best single report", color=INK, ha="right", va="bottom")
    a.annotate("", (1.25, 100 * p - .4), (1.25, 100 * lowest_wealth_cdf(-1.25) + .4),
               arrowprops=dict(arrowstyle="<->", color=BLUE, lw=.8, shrinkA=0, shrinkB=0))
    label(a, 1.3, 25.5, "$V$ can be anywhere\nin here", color=BLUE, ha="left", va="center")
    a.set_xlim(0, 2.5)
    a.set_ylim(0, 37)
    a.set_xlabel(r"largest lift $\kappa$ that acting can give (starting wealth 1)")
    a.set_ylabel("probability of ruin (%)", labelpad=2)
    clean(a)
    panel(a, "a", "What the untouched path leaves open", dx=-.02)

    k, m = 0.5, 1.0
    b.add_patch(Polygon([(0, 0), (k, 0), (k, m - k), (0, m)], closed=True, fc=BAND_BLUE, ec=BLUE, lw=1.0))
    b.add_patch(Polygon([(0, 0), (k, 0), (0, m)], closed=True, fc=BLUES[0], ec="none"))
    b.plot([0, m], [m, 0], color=GREY, lw=1.0, ls=DASH)
    b.plot([0, k], [m, 0], color=INK, lw=.9)
    b.axvline(k, color=FAINT, lw=.8, ls=(0, (1, 1.6)))
    for (x, y), color, text, dx, dy, ha in (((k, 0), INK, "$A$: safe", .025, .035, "left"),
                                            ((0, m), INK, "$B$: safe", .03, .02, "left"),
                                            ((k / 2, m / 2), ORANGE, "$H$: fails", .03, .035, "left")):
        dot(b, x, y, color, size=5.4, clip_on=False, zorder=5)
        label(b, x + dx, y + dy, text, color=color, ha=ha, va="bottom", zorder=6)
    label(b, .15, .17, "fails either way", color=INK, ha="center", va="center")
    label(b, .62, .84, "fails only with the\nall-or-nothing line", color=BLUE, ha="left", va="center")
    b.annotate("", (.41, .48), (.61, .81), arrowprops=dict(arrowstyle="-", color=BLUE, lw=.6, shrinkB=0))
    label(b, .80, .46, "above the dashed\nline: safe without\nany action", color=MUTED, ha="left", va="center")
    label(b, k + .02, 1.11, "pledge $K$", color=MUTED, ha="left", va="center")
    b.set_xlim(0, 1.15)
    b.set_ylim(0, 1.18)
    b.set_xticks([0, k / 2, k, m], ["0", "$K/2$", "$K$", "$M$"])
    b.set_yticks([0, m / 2, m], ["0", "$M/2$", "$M$"])
    b.set_xlabel("collateral posted today, $c$")
    b.set_ylabel("cash on its way, $m$", labelpad=1)
    clean(b)
    panel(b, "b", "Two safe balance sheets, one failed average", dx=-.02)
    save(fig, "principle", FIG, png)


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
    panel(a, "a", "Same distance, different model risk", dx=-.66)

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
    dot(c, early, [v + .1 for v in y], INK, label="2006–13, 217 failures")
    dot(c, late, [v - .1 for v in y], INK, hollow=True, label="2019–24, 4 failures")
    names(c, [n for _, n in rows], y)
    c.set_xlim(.27, 1.03)
    c.set_ylim(-.35, 5.45)
    c.set_xticks([.5, 1], ["0.5", "1"])
    c.set_xlabel("ranking of failed banks (AUC)")
    c.legend(loc="upper left", bbox_to_anchor=(-.1, 1.07), ncol=1, handletextpad=.1, labelspacing=.2)
    clean(c, "x")
    panel(c, "c", "Bank failures", dx=-.52)
    for ax in (a, b, c):
        ax.spines["left"].set_visible(False)
    save(fig, "summary", FIG)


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
    """Ruin at every state of the solved model, with and without defense."""
    import axiom_probe as probe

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
    for ax, data, cmap, top, letter, title in ((b, values["robust"], SEQ_RUST, 75, "b", "Ruin with the best defense (%)"),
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
    save(fig, "state_map", FIG)


if __name__ == "__main__":
    principle(ROOT / "figures" / "principle.png")
    summary()
    state_map()
    print("wrote paper/figs/*.pdf and figures/principle.png")
