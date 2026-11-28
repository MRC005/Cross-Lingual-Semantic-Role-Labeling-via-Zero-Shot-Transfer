"""
check_manuscript.py — Print every result value used in the manuscript's tables, recomputed
from experiments/results/*.json, so the .docx can be checked against them.
"""
import json
import os

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
L = ["EN", "HI", "TA", "AS", "ZH"]
ROLES = ["ARG0", "ARG1", "ARG2", "ARGM-LOC", "ARGM-TMP", "ARGM-MNR", "ARGM-CAU", "ARGM-PRP"]


def load(c):
    return json.load(open(os.path.join(RES, c + ".json"), encoding="utf-8"))


def m(rows, k):
    return sum(float(r[k]) for r in rows) / len(rows)


def trio(rows):
    return " / ".join(f"{m(rows, k):.3f}" for k in ("lenient", "em", "f1"))


T4 = ["baseline_whole_sentence", "baseline_rules_only", "v2model_v3pipe", "v2model_offsets",
      "v3model_v3pipe", "v3model_offsets"]
print("Table 4 (lenient / em / f1)")
for c in T4:
    print(f"  {c:26} {trio(load(c))}")
print("Table 5")
for lang in L:
    print(f"  {lang}", " | ".join(trio([r for r in load(c) if r["lang"] == lang])
                                    for c in ("baseline_rules_only", "v2model_offsets", "v3model_offsets")))
print("Table 6 (lenient v2 -> v3)")
a, b = load("v2model_offsets"), load("v3model_offsets")
for role in ROLES:
    cells = [f"{m([r for r in a if r['role'] == role and r['lang'] == l], 'lenient'):.2f}->"
             f"{m([r for r in b if r['role'] == role and r['lang'] == l], 'lenient'):.2f}" for l in L]
    print(f"  {role:9}", " ".join(cells),
          f"{m([r for r in a if r['role'] == role], 'lenient'):.3f}->{m([r for r in b if r['role'] == role], 'lenient'):.3f}")
print("Table 7 (lenient / em)")
for c in ("v2model_v3pipe_norules", "v2model_v3pipe", "v2model_offsets_norules", "v2model_offsets",
          "v3model_v3pipe_norules", "v3model_v3pipe", "v3model_offsets_norules", "v3model_offsets"):
    rows = load(c)
    mod = [r for r in rows if r["source"] == "model"]
    rule = [r for r in rows if r["source"] == "rule"]
    extra = ""
    if rule:
        extra = (f"  model n={len(mod)} acc={m(mod, 'lenient'):.3f}  rule n={len(rule)} acc={m(rule, 'lenient'):.3f}  "
                 + " ".join(f"{l}:{m([r for r in mod if r['lang'] == l], 'lenient'):.3f}/"
                            f"{m([r for r in rule if r['lang'] == l], 'lenient'):.3f}" for l in L))
    print(f"  {c:24} {m(rows, 'lenient'):.3f} / {m(rows, 'em'):.3f}{extra}")
print("Table 8 (core roles, model only)")
for c in ("v1model_offsets_norules", "v2model_offsets_norules", "v3model_offsets_norules"):
    core = [r for r in load(c) if r["role"] in ("ARG0", "ARG1", "ARG2")]
    print(f"  {c:24}", " ".join(f"{m([r for r in core if r['lang'] == l], 'lenient'):.3f}" for l in L),
          f"all={m(core, 'lenient'):.3f} em={m(core, 'em'):.3f}")
