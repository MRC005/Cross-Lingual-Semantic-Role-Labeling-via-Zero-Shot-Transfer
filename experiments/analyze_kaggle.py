"""
analyze_kaggle.py — Tables from the Kaggle GPU runs (kaggle/k1–k3).

Copies the per-case QA predictions from experiments/results/kaggle/*/results/
into experiments/results/ and prints:
  * argument F1 on English EWT and on UP 2.0 Hindi / Tamil / Chinese
  * QA results for the control model, the predicate-marker seeds and the baselines
  * McNemar tests of the control against v2 and v3, per language

Usage:
    python kaggle/launch.py fetch
    python experiments/analyze_kaggle.py > experiments/results/summary_kaggle.txt
"""

import glob
import json
import os
import shutil
import statistics

from analyze import LANGS, bootstrap_ci, mcnemar, mean

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
KAG = os.path.join(RES, "kaggle")


def collect():
    for path in glob.glob(os.path.join(KAG, "*", "results", "*.json")):
        shutil.copy(path, RES)


def load(name):
    path = os.path.join(RES, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def f1_row(d, keys):
    return " ".join(f"{d[k]['without_V']['f1']:.3f}/{d[k]['with_V']['f1']:.3f}" if k in d else "  —  "
                    for k in keys)


def main():
    collect()

    ewt = load("ewt_released") or {}
    keys = ["single_predicate", "first_predicate", "up2_hi_single", "up2_hi_first",
            "up2_ta_single", "up2_ta_first", "up2_zh_single", "up2_zh_first"]
    print("== Argument F1 without V / with V (models without predicate marker) ==")
    print(f"{'model':10}", " ".join(f"{k:>13}" for k in keys))
    for name, d in ewt.items():
        print(f"{name:10}", f1_row(d, keys))
    for name, d in ewt.items():
        print(f"  n per set ({name}):", {k: d[k]["n"] for k in keys if k in d})
        break

    pm = load("pm_summary") or {}
    if pm:
        pkeys = ["ewt_all_predicates", "up2_hi_all", "up2_ta_all", "up2_zh_all",
                 "up2_hi_single", "up2_ta_single", "up2_zh_single"]
        print("\n== Predicate-marker models: argument F1 without V (mean ± sd over seeds) ==")
        for k in pkeys:
            vals = [pm[s][k]["without_V"]["f1"] for s in pm if k in pm[s]]
            withv = [pm[s][k]["with_V"]["f1"] for s in pm if k in pm[s]]
            if vals:
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                print(f"  {k:20} {statistics.mean(vals):.3f} ± {sd:.3f}   (with V {statistics.mean(withv):.3f})"
                      f"   n={pm[next(iter(pm))][k]['n']}  seeds={len(vals)}")
        print("  predicate found by v2 in QA sentences:",
              {s: pm[s].get("predicate_found_rate") for s in pm})

    print("\n== QA (lenient / EM / F1) ==")
    names = ["baseline_rules_only", "v2model_offsets", "v3model_offsets",
             "control_offsets", "control_offsets_norules",
             "baseline_translate_test", "baseline_llm"]
    names += sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(RES, "pm_seed*.json")))
    for n in names:
        rows = load(n)
        if not rows:
            continue
        lo, hi = bootstrap_ci(rows, "lenient")
        print(f"  {n:28} {mean(rows, 'lenient'):.3f} [{lo:.3f},{hi:.3f}] / {mean(rows, 'em'):.3f} / "
              f"{mean(rows, 'f1'):.3f}   " + " ".join(
                  f"{l}:{mean([r for r in rows if r['lang'] == l], 'lenient'):.3f}/"
                  f"{mean([r for r in rows if r['lang'] == l], 'em'):.3f}" for l in LANGS))

    for agg in ("offsets", "offsets_norules"):
        seeds = [load(os.path.basename(p)[:-5])
                 for p in sorted(glob.glob(os.path.join(RES, f"pm_seed*_{agg}.json")))]
        seeds = [s for s in seeds if s]
        if len(seeds) > 1:
            vals = [mean(s, "lenient") for s in seeds]
            print(f"  pm mean over {len(seeds)} seeds ({agg}): lenient {statistics.mean(vals):.3f} ± "
                  f"{statistics.stdev(vals):.3f}, EM {statistics.mean(mean(s, 'em') for s in seeds):.3f}")
            for l in LANGS:
                lv = [mean([r for r in s if r["lang"] == l], "lenient") for s in seeds]
                print(f"      {l}: {statistics.mean(lv):.3f} ± {statistics.stdev(lv):.3f}")

    print("\n== McNemar: control vs released models (lenient) ==")
    ctrl = load("control_offsets")
    for ref in ("v2model_offsets", "v3model_offsets"):
        base = load(ref)
        if ctrl and base:
            n01, n10, p = mcnemar(base, ctrl, "lenient")
            print(f"  {ref} -> control: +{n01}/-{n10} p={p:.2e}")
            for l in LANGS:
                a = [r for r in base if r["lang"] == l]
                b = [r for r in ctrl if r["lang"] == l]
                n01, n10, p = mcnemar(a, b, "lenient")
                print(f"     {l}: +{n01}/-{n10} p={p:.2e}")


if __name__ == "__main__":
    main()
