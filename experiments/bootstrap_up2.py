"""
bootstrap_up2.py — Paired bootstrap confidence intervals for the natural-text comparisons.

Reads the per-instance predictions written by kaggle/k7_predictions.py and resamples UP 2.0
test *sentences* (all predicate instances of a sentence move together), recomputing argument
F1 (head words, without V) for both systems on every resample.

    python experiments/bootstrap_up2.py [path/to/predictions.json]
"""

import json
import os
import random
import sys

from seqeval.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "results", "kaggle", "srl-k7-predictions", "results",
                       "predictions.json")
B = 2000
drop_v = lambda seqs: [["O" if l == "B-V" else l for l in s] for s in seqs]


def counts(gold, pred):
    """Per-instance (tp, fp, fn) over argument labels (V dropped). Every label is a one-word
    B- chunk, so these counts reproduce seqeval's micro F1 exactly."""
    out = []
    for g, p in zip(drop_v(gold), drop_v(pred)):
        tp = sum(a == b != "O" for a, b in zip(g, p))
        out.append((tp, sum(b != "O" for b in p) - tp, sum(a != "O" for a in g) - tp))
    return out


def f1_from(c, idx):
    tp = sum(c[i][0] for i in idx)
    fp = sum(c[i][1] for i in idx)
    fn = sum(c[i][2] for i in idx)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def paired(gold, a, b, groups, seed=13):
    """F1 of a and b, their difference, and a 95% CI of the difference (cluster bootstrap)."""
    ca, cb = counts(gold, a), counts(gold, b)
    allidx = list(range(len(gold)))
    fa, fb = f1_from(ca, allidx), f1_from(cb, allidx)
    assert abs(fa - f1_score(drop_v(gold), drop_v(a))) < 1e-9
    clusters = {}
    for i, g in enumerate(groups):
        clusters.setdefault(g, []).append(i)
    keys = list(clusters)
    rng = random.Random(seed)
    diffs = []
    for _ in range(B):
        idx = [i for k in (rng.choice(keys) for _ in keys) for i in clusters[k]]
        diffs.append(f1_from(ca, idx) - f1_from(cb, idx))
    diffs.sort()
    lo, hi = diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]
    p = 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / B
    return {"a": fa, "b": fb, "diff": fa - fb, "ci": [lo, hi], "p": min(p, 1.0)}


def main():
    P = json.load(open(sys.argv[1] if len(sys.argv) > 1 else DEFAULT, encoding="utf-8"))
    out = {}
    for lang in ("hi", "ta", "zh"):
        gold, sid = P["gold"][lang], P["sid"][lang]
        single = [i for i, n in enumerate(P["n_preds"][lang]) if n == 1]
        sub = lambda xs: [xs[i] for i in single]
        out[f"{lang}: PM vs ZS (single-predicate)"] = paired(
            sub(gold), sub(P["pm"][lang]), sub(P["zs_single"][lang]), sub(sid))
        out[f"{lang}: k=100 vs PM zero-shot"] = paired(gold, P["k100"][lang], P["pm"][lang], sid)
        out[f"{lang}: Joint vs PM zero-shot"] = paired(gold, P["joint"][lang], P["pm"][lang], sid)
        out[f"{lang}: Joint+EN vs Joint"] = paired(gold, P["joint_en"][lang], P["joint"][lang], sid)
    ta = P["gold"]["ta"]
    out["ta: Joint vs Tamil-only (all 351)"] = paired(ta, P["joint"]["ta"], P["ta_all"], P["sid"]["ta"])
    eg = P["ewt_gold"]
    out["en: Joint+EN vs Joint (EWT)"] = paired(eg, P["joint_en_ewt"], P["joint_ewt"],
                                                list(range(len(eg))))
    for k, v in out.items():
        print(f"{k:38} {v['a']:.3f} vs {v['b']:.3f}  diff {v['diff']:+.3f} "
              f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  p={v['p']:.3f}")
    with open(os.path.join(HERE, "results", "bootstrap_up2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
