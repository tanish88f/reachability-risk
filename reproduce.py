"""Recompute what needs no download, draw the figures, and check the numbers quoted in the paper.

    python reproduce.py          # about a minute
    python reproduce.py --slow   # also reruns the three studies from downloads and checks them the same way

Lines marked "computed" are recomputed here. Lines marked "saved" read the reports in reports/, which came from
public market series and bank call reports that are not redistributed. With --slow the studies write to
reports/rerun/, so the saved files are kept; publishers revise their series, which can move a last digit.
Exit code 1 if any check fails.
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "src")]

FAILED = []
REPORTS = [ROOT / "reports"]  # the directory the "saved" checks read


def check(kind, name, got, want, digits=None):
    """Compare a value with the paper's, rounded to `digits` decimals (exact when None)."""
    ok = got == want if digits is None else abs(got - want) <= 0.5 * 10.0 ** -digits + 1e-12
    if not ok:
        FAILED.append(name)
    shown = f"{got:.6g}" if isinstance(got, float) else got
    print(f"{'PASS' if ok else 'FAIL'}  [{kind}] {name}: {shown} (paper: {want})")


def report(name):
    return json.loads((REPORTS[0] / name).read_text(encoding="utf-8"))


def two_step():
    import two_step as world

    r = world.solve()
    check("computed", "two-step world, optimal defense", r["optimal"], 0.1376, 4)
    check("computed", "two-step world, one-step rule", r["one_step"], 0.2725, 4)
    check("computed", "two-step world, no action", r["passive"], 0.5125, 4)
    check("computed", "deterministic policies enumerated", r["policies"], 36)
    check("computed", "recursion minus best enumerated policy", r["enumeration_error"], 0.0, 12)


def properties():
    import axiom_probe

    saved = {f["axiom"]: f for f in report("axiom_probe.json")["findings"]}
    found = {f.axiom: f.as_dict() for f in axiom_probe.run_probe("robust")}
    same = found.keys() == saved.keys() and all(
        found[k]["holds"] == saved[k]["holds"] and found[k]["comparisons"] == saved[k]["comparisons"]
        and abs(found[k]["worst_violation"] - saved[k]["worst_violation"]) < 1e-9 for k in saved)
    check("computed", "solved model reproduces the saved property search", same, True)
    table = [("More resources never raise ruin", "monotonicity", True, 0.0, 4, 918),
             ("Scale invariance", "scale", True, 0.0, 4, 1),
             ("Convexity in the state", "convexity", False, 0.0908, 4, 4035),
             ("Quasi-convexity in the state", "quasi", False, 0.0178, 4, 4035),
             ("Convexity under merger", "merger convexity", False, 0.0107, 4, 18),
             ("Quasi-convexity under merger", "merger quasi", False, 0.00007, 5, 18)]
    for label, key, holds, worst, digits, comparisons in table:
        f = pick(found, key)
        check("computed", f"Table 2, {label}: holds", f["holds"], holds)
        check("computed", f"Table 2, {label}: largest violation", float(f["worst_violation"]), worst, digits)
        check("computed", f"Table 2, {label}: comparisons", f["comparisons"], comparisons)


def pick(found, key):
    """The finding whose name matches the short key used in Table 2."""
    names = {k.lower(): k for k in found}
    merger = [n for n in names if "merg" in n or "subadd" in n]
    if key.startswith("merger"):
        chosen = [n for n in merger if ("quasi" in n) == ("quasi" in key)]
    elif key == "monotonicity":
        chosen = [n for n in names if "monoton" in n]
    elif key == "scale":
        chosen = [n for n in names if "scale" in n or "homogen" in n]
    else:
        chosen = [n for n in names if "convex" in n and n not in merger and ("quasi" in n) == (key == "quasi")]
    assert len(chosen) == 1, (key, list(names))
    return found[names[chosen[0]]]


def within_date():
    import within_date_check

    got, saved = within_date_check.compute(), report("within_date_check.json")
    far = max(abs(got[o][m][k] - saved[o][m][k]) for o in saved for m in saved[o] if m != "baseline_r2"
              for k in ("delta_r2", "t"))
    check("computed", "within-date regressions reproduce the saved file (largest gap)", far, 0.0, 5)
    free, fall = got["breach, no defense"], got["breach, fixed waterfall"]
    check("computed", "Table 3, baseline, no defense", free["baseline_r2"], 0.1111, 4)
    check("computed", "Table 3, baseline, waterfall", fall["baseline_r2"], 0.0432, 4)
    for label, key, a, b, ta, tb in (
            ("controlled nominal given passive", "add controlled, nominal, given passive", 0.0003, 0.0069, 0.7, 3.5),
            ("controlled robust given passive", "add controlled, robust, given passive", 0.0000, 0.0046, -0.3, 3.5),
            ("passive given controlled nominal", "add passive, given controlled, nominal", 0.0043, 0.0017, 2.9, -2.3)):
        check("computed", f"Table 3, {label}, no defense", free[key]["delta_r2"], a, 4)
        check("computed", f"Table 3, {label}, waterfall", fall[key]["delta_r2"], b, 4)
        check("computed", f"Table 3, {label}, t statistics", (round(free[key]["t"], 1), round(fall[key]["t"], 1)), (ta, tb))


def figures():
    import figures as fig

    fig.principle(ROOT / "figures" / "principle.png")
    fig.summary()
    fig.state_map()
    for name in ("principle", "summary", "state_map"):
        check("computed", f"figure {name} written", (ROOT / "paper" / "figs" / f"{name}.pdf").exists(), True)


def retail():
    a = report("alpha_results.json")
    gates = a["kill_gates"]
    check("saved", "retail: predictive tests", len(gates), 15)
    check("saved", "retail: tests passed", sum(g["passed"] for g in gates), 0)
    check("saved", "retail: largest incremental R2", max(g["delta_r2"] for g in gates), 0.018, 3)
    check("saved", "retail: every out-of-sample R2 is negative", max(g["oos_r2"] for g in gates) < 0, True)
    for key, want in (("enforced_gap", 0.34), ("static_convexity", 0.46), ("passive_distance", 0.49),
                      ("spx_buy_and_hold", 0.58)):
        check("saved", f"retail: Sharpe ratio, {key}", a["summary"][key]["sharpe"], want, 2)
    forecasts = {c["forecast"]: c for c in a["calibration"]}
    robust, passive = forecasts["model_robust_ruin"], forecasts["model_passive_ruin"]
    check("saved", "retail: share of weeks with forced liquidation", robust["base_rate"], 0.023, 3)
    check("saved", "retail: mean forecast with the best defense", robust["mean_forecast"], 0.050, 3)
    check("saved", "retail: mean forecast with no action", passive["mean_forecast"], 0.069, 3)
    check("saved", "retail: Brier score worse than the base rate", robust["brier"] > robust["climatology_brier"], True)


def pension():
    from reachability_risk.ldi.fund import profile_summary, scheme_profiles

    mix = {f.name.rsplit("_", 1)[0]: profile_summary(f) for f in scheme_profiles()}
    fast, slow_mix = mix["gilt_rich"], mix["pooled_rich"]
    check("computed", "two mixes raise the same amount in normal conditions",
          abs(fast["total_liquidity"] - slow_mix["total_liquidity"]) < 1e-12, True)
    check("computed", "stressed liquidity, faster mix", fast["total_liquidity_stressed"], 0.050, 3)
    check("computed", "stressed liquidity, slower mix", slow_mix["total_liquidity_stressed"], 0.059, 3)
    ldi = report("ldi_results.json")
    with open(REPORTS[0] / "ldi_gates.csv", newline="") as handle:
        gates = list(csv.DictReader(handle))
    within = {(g["target"], g["candidate"]): g for g in gates if g["design"] == "within_date"}
    free, fall, low = "forward_passive_breach", "forward_waterfall_breach", "forward_waterfall_worst_buffer"
    check("saved", "pension: observations", int(within[free, "ldi_robust_ruin"]["n"]), 10430)
    check("saved", "Table 3, baseline, no defense", float(within[free, "ldi_robust_ruin"]["restricted_r2"]), 0.1111, 4)
    check("saved", "Table 3, baseline, waterfall", float(within[fall, "ldi_robust_ruin"]["restricted_r2"]), 0.0432, 4)
    for label, key, a, b in (("controlled robust", "ldi_robust_ruin", 0.0338, 0.0100),
                             ("controlled nominal", "ldi_nominal_ruin", 0.0343, 0.0121),
                             ("passive", "ldi_passive_ruin", 0.0383, 0.0069),
                             ("settlement lag alone", "attrib_settlement_lag", 0.0044, 0.0054)):
        check("saved", f"Table 3, {label}, no defense", float(within[free, key]["delta_r2"]), a, 4)
        check("saved", f"Table 3, {label}, waterfall", float(within[fall, key]["delta_r2"]), b, 4)
    lows = [g for (target, _), g in within.items() if target == low]
    check("saved", "lowest collateral level: explained by the baseline", float(lows[0]["restricted_r2"]), 0.98, 2)
    check("saved", "lowest collateral level: no model adds more than 0.0003",
          max(float(g["delta_r2"]) for g in lows) < 0.00035, True)
    mixes = ldi["counterexample"]
    fast, slow = mixes["gilt_rich"], mixes["pooled_rich"]
    check("saved", "5% buffer: passive ruin, faster mix", fast["ldi_passive_ruin"], 0.140, 3)
    check("saved", "5% buffer: passive ruin, slower mix", slow["ldi_passive_ruin"], 0.140, 3)
    check("saved", "5% buffer: robust ruin, faster mix", fast["ldi_robust_ruin"], 0.076, 3)
    check("saved", "5% buffer: robust ruin, slower mix", slow["ldi_robust_ruin"], 0.099, 3)
    series = [g for g in gates if g["design"].startswith("time_series")]
    check("saved", "fixed-scheme tests", len(series), 120)
    check("saved", "fixed-scheme tests passed", sum(g["passed"] == "True" for g in series), 1)
    check("saved", "fixed-scheme median out-of-sample gain is negative",
          statistics.median(float(g["oos_r2"]) for g in series if g["oos_r2"]) < 0, True)
    loss = ldi["decision_loss"]
    for key, want in (("ldi_nominal_ruin", 107), ("danger_headroom_over_vol", 93), ("ldi_passive_ruin", 102)):
        check("saved", f"breaches prevented by {key}", loss[key]["breaches_prevented"], want)
    check("saved", "breaches in total", loss["always_derisk"]["breaches_prevented"], 137)
    check("saved", "more false alarms than the headroom rule",
          loss["ldi_nominal_ruin"]["unnecessary_derisks"] > loss["danger_headroom_over_vol"]["unnecessary_derisks"], True)
    check("saved", "break-even cost of a breach, in de-riskings", ldi["break_even_breach_cost"]["ldi_nominal_ruin"],
          69.0, 0)
    check("saved", "pension pass conditions met", sum(c["met"] for c in ldi["verdict"]["conditions"]), 3)
    check("saved", "pension pass conditions set", len(ldi["verdict"]["conditions"]), 5)
    forecasts = {c["forecast"]: c for c in ldi["calibration"]}
    ratios = [forecasts[k]["mean_forecast"] / forecasts[k]["base_rate"]
              for k in ("ldi_passive_ruin", "ldi_nominal_ruin", "ldi_robust_ruin")]
    check("saved", "pension: mean forecast over breach frequency, lowest of the three", min(ratios), 4.3, 1)
    check("saved", "pension: mean forecast over breach frequency, highest of the three", max(ratios), 9.6, 1)


def banks():
    b = report("bank_results.json")
    panel = report("bank_panel.provenance.json")
    check("saved", "banks: bank-quarters", panel["row_count"], 180697)
    check("saved", "banks: banks", panel["bank_count"], 4584)
    check("saved", "banks: failures", b["provenance"]["distinct_failures"], 226)
    for period, want in (("credit-wave", 217), ("quiet", 7), ("liquidity-wave", 4)):
        check("saved", f"banks: failures, {period}", b["coverage"][period]["distinct_failures"], want)
    twin = b["twin_experiment"]
    real, other = twin["Silicon Valley Bank, as reported"], twin["Twin: same book, all available-for-sale"]
    check("saved", "Silicon Valley Bank: robust ruin", real["robust_ruin"], 0.90, 2)
    check("saved", "its twin: robust ruin", other["robust_ruin"], 0.10, 2)
    check("saved", "Silicon Valley Bank: passive ruin", real["passive_ruin"], 0.96, 2)
    check("saved", "its twin: passive ruin", other["passive_ruin"], 0.96, 2)
    columns = ("pooled", "credit-wave", "quiet", "liquidity-wave")
    for label, key, want in (("controlled robust", "bank_robust_ruin", (0.550, 0.523, 0.592, 0.920)),
                             ("passive", "bank_passive_ruin", (0.350, 0.330, 0.290, 0.845)),
                             ("leverage ratio", "leverage_ratio", (0.902, 0.903, 0.990, 0.903)),
                             ("non-performing loans", "nonperforming_ratio", (0.908, 0.919, 0.986, 0.420)),
                             ("uninsured share", "uninsured_share", (0.350, 0.341, 0.203, 0.980))):
        for column, value in zip(columns, want):
            check("saved", f"Table 4, {label}, {column}", b["discrimination"][key][column], value, 3)
    nested = b["nested"]["pooled"]
    check("saved", "banks: observations in the regression", nested["n"], 177469)
    check("saved", "banks: R2 added (millionths)", 1e6 * nested["delta_r2"], 2.0, 0)
    check("saved", "banks: p value", nested["wald_p"], 0.64, 2)


def slow():
    rerun = ROOT / "reports" / "rerun"
    for script, checks in (("retail_study.py", retail), ("pension_study.py", pension), ("bank_study.py", banks)):
        print(f"--- running analysis/{script}")
        code = subprocess.run([sys.executable, str(ROOT / "analysis" / script), "--reports", str(rerun),
                               "--docs", str(rerun)], cwd=ROOT).returncode
        check("computed", f"analysis/{script} completed", code, 0)
        if code == 0:
            REPORTS[0] = rerun
            checks()
            REPORTS[0] = ROOT / "reports"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slow", action="store_true", help="also rerun the three studies (needs downloads)")
    arguments = parser.parse_args()
    for part in (two_step, properties, within_date, figures, retail, pension, banks):
        part()
    if arguments.slow:
        slow()
    print("all checks passed" if not FAILED else f"{len(FAILED)} checks failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
