"""
run_eval.py — Reproducible evaluation for the paper (1000-case cross-lingual QA proxy).

Runs every (pipeline, model) combination plus rule-only and model-only ablations,
records where each answer came from, and scores with three metrics:

  lenient : original Eval.py rule (expected ⊆ predicted or predicted ⊆ expected),
            but an empty prediction is counted as WRONG (Eval.py counted it correct)
  em      : exact match after normalisation
  f1      : bag-of-tokens F1 (characters for Chinese, whitespace words otherwise)

Usage:
    python experiments/run_eval.py            # writes experiments/results/*.json
"""

import ast
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INF = os.path.join(ROOT, "src", "inference")
OUT = os.path.join(ROOT, "experiments", "results")

V2_PIPE = os.path.join(INF, "demo_v2_roberta.py")
V3_PIPE = os.path.join(INF, "demo_few_shot.py")
sys.path.insert(0, INF)
from span_utils import offset_merge  # noqa: E402

V1_MODEL = "MRC005/cross-lingual-srl"
V2_MODEL = "cheralathan-m/cross-lingual-srl-v2"
V3_MODEL = "cheralathan-m/cross-lingual-srl-v3"


# ── Test set ──────────────────────────────────────────────────────────────────

def load_test_cases():
    """Read TEST_CASES from Eval.py without importing it (import loads a model)."""
    src = open(os.path.join(INF, "Eval.py"), encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "TEST_CASES":
            return ast.literal_eval(node.value)
    raise RuntimeError("TEST_CASES not found")


# ── Pipeline loading ──────────────────────────────────────────────────────────

def load_pipeline(path, model_name, use_model=True, use_rules=True, offsets=False,
                  pipe_wrapper=None):
    """Exec a demo module with its model swapped; instrument the answer source."""
    src = open(path, encoding="utf-8").read()
    src = re.sub(r'^model_name\s*=\s*".*?"', f'model_name = "{model_name}"', src,
                 count=1, flags=re.M)
    src = src.split('if __name__ == "__main__":')[0]
    ns = {"__name__": "pipe_" + os.path.basename(path)[:-3], "__file__": path}
    exec(compile(src, path, "exec"), ns)
    ns["print"] = lambda *a, **k: None
    ns["USE_OFFSETS"] = False  # legacy merger unless offsets=True (set below)
    if pipe_wrapper is not None:
        ns["pipe"] = pipe_wrapper(ns["pipe"])

    source = {"last": None}
    orig_heur = ns["extract_answer_heuristic"]
    orig_srl = ns["run_srl"]
    if offsets:
        orig_srl = lambda sentence: offset_merge(ns["pipe"], sentence)

    def heur(sentence, target):
        source["last"] = "rule"
        return orig_heur(sentence, target) if use_rules else ""

    def srl(sentence):
        return orig_srl(sentence) if use_model else []

    ns["extract_answer_heuristic"] = heur
    ns["run_srl"] = srl

    def answer(paragraph, question):
        source["last"] = "model"
        try:
            a = ns["answer_question"](paragraph, question) or ""
        except Exception:
            a = ""
        return a, source["last"] if a.strip() else "none"

    return answer


def rules_only():
    """Positional/lexical heuristics of the v3 pipeline with no SRL model at all."""
    return load_pipeline(V3_PIPE, V3_MODEL, use_model=False, use_rules=True)


def whole_sentence(paragraph, question):
    """Degenerate baseline: return the full passage."""
    return paragraph, "copy"


# ── Metrics ───────────────────────────────────────────────────────────────────

def normalize(text):
    return text.lower().strip().rstrip("।?!.。？").strip()


def tokens(text, lang):
    text = normalize(text)
    if lang == "ZH":
        return [c for c in text if not c.isspace() and c not in "，。？！、"]
    return text.split()


def score(pred, gold, lang):
    p, g = normalize(pred), normalize(gold)
    lenient = bool(p) and (g in p or p in g)
    em = p == g
    pt, gt = tokens(pred, lang), tokens(gold, lang)
    common = sum((Counter(pt) & Counter(gt)).values())
    if not pt or not gt or common == 0:
        f1 = 0.0
    else:
        prec, rec = common / len(pt), common / len(gt)
        f1 = 2 * prec * rec / (prec + rec)
    return {"lenient": lenient, "em": em, "f1": f1}


# ── Run ───────────────────────────────────────────────────────────────────────

def run(name, fn, cases):
    rows = []
    for i, (para, q, gold, lang, role) in enumerate(cases):
        pred, src = fn(para, q)
        rows.append({"id": i, "lang": lang, "role": role, "question": q,
                     "gold": gold, "pred": pred, "source": src,
                     **score(pred, gold, lang)})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    n = len(rows)
    print(f"{name:28} lenient={sum(r['lenient'] for r in rows)/n:.3f} "
          f"em={sum(r['em'] for r in rows)/n:.3f} f1={sum(r['f1'] for r in rows)/n:.3f} "
          f"src={dict(Counter(r['source'] for r in rows))}", flush=True)
    return rows


def main():
    cases = load_test_cases()
    assert len(cases) == 1000
    only = set(sys.argv[1:])

    configs = {
        "baseline_whole_sentence": lambda: whole_sentence,
        "baseline_rules_only": rules_only,
        "v2model_v2pipe": lambda: load_pipeline(V2_PIPE, V2_MODEL),
        "v3model_v2pipe": lambda: load_pipeline(V2_PIPE, V3_MODEL),
        "v2model_v3pipe": lambda: load_pipeline(V3_PIPE, V2_MODEL),
        "v3model_v3pipe": lambda: load_pipeline(V3_PIPE, V3_MODEL),
        "v2model_v2pipe_norules": lambda: load_pipeline(V2_PIPE, V2_MODEL, use_rules=False),
        "v3model_v3pipe_norules": lambda: load_pipeline(V3_PIPE, V3_MODEL, use_rules=False),
        "v2model_v3pipe_norules": lambda: load_pipeline(V3_PIPE, V2_MODEL, use_rules=False),
        # v1 (mBERT, 15 labels, ARGM collapsed): only core-role questions are meaningful
        "v1model_offsets_norules": lambda: load_pipeline(V3_PIPE, V1_MODEL, use_rules=False,
                                                          offsets=True),
        # v3 pipeline with offset-based span reconstruction (Section 3, Stage 4)
        "v2model_offsets": lambda: load_pipeline(V3_PIPE, V2_MODEL, offsets=True),
        "v3model_offsets": lambda: load_pipeline(V3_PIPE, V3_MODEL, offsets=True),
        "v2model_offsets_norules": lambda: load_pipeline(V3_PIPE, V2_MODEL, use_rules=False,
                                                          offsets=True),
        "v3model_offsets_norules": lambda: load_pipeline(V3_PIPE, V3_MODEL, use_rules=False,
                                                          offsets=True),
    }
    for name, make in configs.items():
        if only and name not in only:
            continue
        run(name, make(), cases)


if __name__ == "__main__":
    main()
