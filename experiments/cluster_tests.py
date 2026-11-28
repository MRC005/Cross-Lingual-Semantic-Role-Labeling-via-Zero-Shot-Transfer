"""Passage-clustered significance tests for the QA comparisons.

Several QA cases share a passage (223 cases reuse a sentence with a different question), so
per-case tests treat dependent observations as independent. This script repeats the main paired
comparisons with the passage as the resampling unit:

  * paired cluster bootstrap (2,000 resamples of passages): 95% CI of the difference and a
    two-sided bootstrap p-value;
  * paired cluster permutation test (10,000 permutations): the two systems' outcomes are swapped
    for all cases of a passage at once.

Run from the repository root:  python experiments/cluster_tests.py
Writes experiments/results/cluster_tests.json.
"""
import ast
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")


def test_cases():
    src = open(os.path.join(ROOT, "src", "inference", "Eval.py"), encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "TEST_CASES":
            return ast.literal_eval(node.value)
    raise RuntimeError("TEST_CASES not found")


def load(name):
    rows = json.load(open(os.path.join(RES, name + ".json"), encoding="utf-8"))
    return {r["id"]: r for r in rows}


def score(r, key):
    v = r[key]
    return float(v) if not isinstance(v, bool) else (1.0 if v else 0.0)


def compare(a, b, key, passages, ids, B=2000, P=10000, seed=13):
    clusters = {}
    for i in ids:
        clusters.setdefault(passages[i], []).append(i)
    keys = list(clusters)
    da = {k: sum(score(a[i], key) for i in clusters[k]) for k in keys}
    db = {k: sum(score(b[i], key) for i in clusters[k]) for k in keys}
    n = {k: len(clusters[k]) for k in keys}
    N = sum(n.values())
    diff = (sum(da.values()) - sum(db.values())) / N
    rng = random.Random(seed)
    boots = []
    for _ in range(B):
        s = [rng.choice(keys) for _ in keys]
        boots.append((sum(da[k] for k in s) - sum(db[k] for k in s)) / sum(n[k] for k in s))
    boots.sort()
    p_boot = min(1.0, 2 * min(sum(x <= 0 for x in boots), sum(x >= 0 for x in boots)) / B)
    obs = abs(diff)
    d = {k: da[k] - db[k] for k in keys}
    hits = 0
    for _ in range(P):
        if abs(sum(d[k] if rng.random() < 0.5 else -d[k] for k in keys)) / N >= obs - 1e-12:
            hits += 1
    return {"a": sum(da.values()) / N, "b": sum(db.values()) / N, "diff": diff,
            "ci": [boots[int(0.025 * B)], boots[int(0.975 * B) - 1]],
            "p_boot": p_boot, "p_perm": (hits + 1) / (P + 1),
            "n_cases": N, "n_passages": len(keys)}


def main():
    tc = test_cases()
    passages = {i: (c[3], c[0].strip()) for i, c in enumerate(tc)}
    S = {k: load(f) for k, f in {
        "rules": "baseline_rules_only", "zs_merger": "v2model_v3pipe", "zs": "v2model_offsets",
        "fs_merger": "v3model_v3pipe", "fs": "v3model_offsets", "control": "control_offsets",
        "llm": "baseline_llm", "tt": "baseline_translate_test", "pm": "pm_seed42_offsets",
        "joint": "fewshot_joint_offsets"}.items()}
    all_ids = sorted(S["fs"])
    by_lang = {}
    for i in all_ids:
        by_lang.setdefault(S["fs"][i]["lang"], []).append(i)
    jobs = [
        ("ZS (offset) vs rules only", "zs", "rules", all_ids),
        ("ZS offset vs ZS rule-based merger", "zs", "zs_merger", all_ids),
        ("FS vs ZS", "fs", "zs", all_ids),
        ("FS vs control", "fs", "control", all_ids),
        ("FS vs LLM", "fs", "llm", all_ids),
        ("FS vs translate-test", "fs", "tt", all_ids),
        ("FS vs PM zero-shot", "fs", "pm", all_ids),
        ("FS vs Joint", "fs", "joint", all_ids),
    ] + [(f"FS vs ZS ({l})", "fs", "zs", ids) for l, ids in sorted(by_lang.items())]
    out = {}
    for name, a, b, ids in jobs:
        for key in ("lenient", "em", "f1"):
            r = compare(S[a], S[b], key, passages, ids)
            out[f"{name} [{key}]"] = r
            print(f"{name:38s} {key:7s} {r['a']:.3f} vs {r['b']:.3f}  diff {r['diff']:+.3f} "
                  f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  p_boot {r['p_boot']:.4f}  "
                  f"p_perm {r['p_perm']:.4f}  ({r['n_passages']} passages)")
    json.dump(out, open(os.path.join(RES, "cluster_tests.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
