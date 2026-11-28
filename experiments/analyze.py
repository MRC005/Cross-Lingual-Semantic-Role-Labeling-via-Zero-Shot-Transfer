"""
analyze.py — Tables, bootstrap confidence intervals and McNemar tests from
experiments/results/*.json (produced by run_eval.py).

Usage:
    python experiments/analyze.py > experiments/results/summary.txt
"""

import json
import os
import random
from math import comb

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LANGS = ["EN", "HI", "TA", "AS", "ZH"]
ROLES = ["ARG0", "ARG1", "ARG2", "ARGM-LOC", "ARGM-TMP", "ARGM-MNR", "ARGM-CAU", "ARGM-PRP"]
CONFIGS = ["baseline_whole_sentence", "baseline_rules_only",
           "v2model_v2pipe", "v2model_v2pipe_norules", "v2model_v3pipe",
           "v3model_v2pipe", "v3model_v3pipe_norules", "v3model_v3pipe",
           "v2model_v3pipe_norules", "v2model_offsets_norules", "v2model_offsets",
           "v3model_offsets_norules", "v3model_offsets"]
B = 2000


def load(name):
    with open(os.path.join(OUT, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def mean(rows, key):
    return sum(float(r[key]) for r in rows) / len(rows) if rows else float("nan")


def bootstrap_ci(rows, key, seed=13):
    rng = random.Random(seed)
    vals = [float(r[key]) for r in rows]
    n = len(vals)
    stats = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return stats[int(0.025 * B)], stats[int(0.975 * B) - 1]


def mcnemar(a, b, key):
    """Exact two-sided McNemar test on paired binary outcomes."""
    n01 = sum(1 for x, y in zip(a, b) if not x[key] and y[key])
    n10 = sum(1 for x, y in zip(a, b) if x[key] and not y[key])
    n = n01 + n10
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p


def main():
    res = {c: load(c) for c in CONFIGS if os.path.exists(os.path.join(OUT, f"{c}.json"))}

    print("== Overall (95% bootstrap CI) ==")
    print(f"{'config':26} {'lenient':>22} {'EM':>22} {'tokenF1':>22}")
    for c, rows in res.items():
        cells = []
        for k in ("lenient", "em", "f1"):
            lo, hi = bootstrap_ci(rows, k)
            cells.append(f"{mean(rows, k):.3f} [{lo:.3f},{hi:.3f}]")
        print(f"{c:26} " + " ".join(f"{x:>22}" for x in cells))

    for key in ("lenient", "em", "f1"):
        print(f"\n== By language: {key} ==")
        print(f"{'config':26} " + " ".join(f"{l:>6}" for l in LANGS))
        for c, rows in res.items():
            print(f"{c:26} " + " ".join(
                f"{mean([r for r in rows if r['lang'] == l], key):6.3f}" for l in LANGS))

    for c in ("v2model_v2pipe", "v3model_v3pipe", "v2model_offsets", "v3model_offsets"):
        if c not in res:
            continue
        for key in ("lenient", "em"):
            print(f"\n== Language x role: {c} / {key} ==")
            print(f"{'role':9} " + " ".join(f"{l:>6}" for l in LANGS) + "    all")
            for role in ROLES:
                rr = [r for r in res[c] if r["role"] == role]
                print(f"{role:9} " + " ".join(
                    f"{mean([r for r in rr if r['lang'] == l], key):6.3f}" for l in LANGS)
                    + f"  {mean(rr, key):.3f}")

    print("\n== Answer source (model / rule / none) by language ==")
    for c in ("v2model_v2pipe", "v3model_v3pipe", "v2model_offsets", "v3model_offsets"):
        if c not in res:
            continue
        for l in LANGS:
            rr = [r for r in res[c] if r["lang"] == l]
            m = sum(r["source"] == "model" for r in rr)
            print(f"{c:18} {l}: model={m:3} rule={sum(r['source'] == 'rule' for r in rr):3}"
                  f"  acc_model={mean([r for r in rr if r['source'] == 'model'], 'lenient'):.3f}"
                  f"  acc_rule={mean([r for r in rr if r['source'] == 'rule'], 'lenient'):.3f}")
        rr = res[c]
        print(f"{c:18} ALL: model={sum(r['source'] == 'model' for r in rr):3}"
              f" rule={sum(r['source'] == 'rule' for r in rr):3}"
              f"  acc_model={mean([r for r in rr if r['source'] == 'model'], 'lenient'):.3f}"
              f"  acc_rule={mean([r for r in rr if r['source'] == 'rule'], 'lenient'):.3f}")

    print("\n== McNemar (exact), paired on 1000 cases ==")
    pairs = [("v2model_v2pipe", "v3model_v3pipe"),
             ("v2model_v2pipe", "v3model_v2pipe"),
             ("v2model_v3pipe", "v3model_v3pipe"),
             ("v2model_v2pipe", "v2model_v3pipe"),
             ("baseline_rules_only", "v2model_v2pipe"),
             ("baseline_rules_only", "v3model_v3pipe"),
             ("v3model_v3pipe_norules", "v3model_v3pipe"),
             ("v2model_v3pipe", "v2model_offsets"),
             ("baseline_rules_only", "v2model_v3pipe"),
             ("v3model_v3pipe", "v3model_offsets"),
             ("baseline_rules_only", "v2model_offsets"),
             ("v2model_offsets", "v3model_offsets"),
             ("v2model_offsets_norules", "v3model_offsets_norules")]
    for a, b in pairs:
        if a in res and b in res:
            for key in ("lenient", "em"):
                n01, n10, p = mcnemar(res[a], res[b], key)
                print(f"{a:24} -> {b:24} [{key:7}] only-b-right={n01:3} "
                      f"only-a-right={n10:3} p={p:.2e}")
            for l in LANGS:
                ra = [r for r in res[a] if r["lang"] == l]
                rb = [r for r in res[b] if r["lang"] == l]
                n01, n10, p = mcnemar(ra, rb, "lenient")
                print(f"    {l}: +{n01} / -{n10}  p={p:.2e}")


if __name__ == "__main__":
    main()
