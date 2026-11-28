"""
Kaggle kernel 10 (GPU, two T4s): a recent open-weight LLM baseline.

Repeats both LLM baselines of the paper with a 2026 model in the same size range as
Qwen2.5-7B-Instruct, with the prompts unchanged:

  1. QA (kernel 3): copy the shortest answer span from the passage, 1000 cases;
  2. argument labelling (kernel 6): numbered words with the predicate in [[ ]], k = 0 and
     k = 5 in-context examples from the UP 2.0 training split (drawn once, seed 42), scored
     with head-word seqeval F1 on the UP 2.0 Hindi, Tamil and Chinese test sets.

The first model in CANDIDATES that loads is used (Qwen3.5-9B, released March 2026; Qwen3-8B as
a fallback) and recorded in the outputs. Thinking mode is switched off and greedy decoding is used.
"""

import glob
import os
import random
import re
import shutil
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate",
                "seqeval"], check=False)

import torch  # noqa: E402

T0 = time.time()
found = glob.glob("/kaggle/input/**/srl_common.py", recursive=True)
SRC = os.path.dirname(sorted(found, key=lambda p: "srl-paper-code" not in p)[0])
CODE = "/kaggle/working/code"
for sub in ("experiments", "src/inference"):
    os.makedirs(os.path.join(CODE, sub), exist_ok=True)
for name in os.listdir(SRC):
    if not os.path.isfile(os.path.join(SRC, name)):
        continue
    dst = {"srl_common.py": "", "run_eval.py": "experiments"}.get(name, "src/inference")
    shutil.copy(os.path.join(SRC, name), os.path.join(CODE, dst, name))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))
import run_eval  # noqa: E402
import srl_common as C  # noqa: E402
from seqeval.metrics import f1_score, precision_score, recall_score  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

CANDIDATES = ["Qwen/Qwen3.5-9B", "Qwen/Qwen3-8B"]
if torch.cuda.device_count() < 2:
    CANDIDATES = ["Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B"]  # one 16 GB GPU


def load(name):
    from transformers import AutoModelForCausalLM
    kw = dict(torch_dtype=torch.float16, device_map="auto")
    try:
        return AutoModelForCausalLM.from_pretrained(name, **kw)
    except Exception:  # noqa: BLE001 - multimodal checkpoints
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(name, **kw)


llm = tok = MODEL = None
for name in CANDIDATES:
    try:
        tok = AutoTokenizer.from_pretrained(name)
        llm = load(name).eval()
        MODEL = name
        break
    except Exception as e:  # noqa: BLE001
        print("could not load", name, e, flush=True)
assert llm is not None, "no candidate model could be loaded"
print("model:", MODEL, flush=True)


def chat(msgs, max_new):
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                         enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(prompt, return_tensors="pt").to(llm.device)
    with torch.no_grad():
        out = llm.generate(**enc, max_new_tokens=max_new, do_sample=False)
    text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


# ── 1. QA (prompt of kernel 3) ────────────────────────────────────────────────
run_eval.OUT = os.path.join(C.WORK, "results")
QA_SYSTEM = ("You extract answers. Reply with the shortest span copied exactly from the passage "
             "that answers the question, in the passage's language. Reply with the span only.")
rows = []
for i, (para, q, gold, lang, role) in enumerate(run_eval.load_test_cases()):
    pred = chat([{"role": "system", "content": QA_SYSTEM},
                 {"role": "user", "content": f"Passage: {para}\nQuestion: {q}\nAnswer:"}],
                24).split("\n")[0].strip()
    rows.append({"id": i, "lang": lang, "role": role, "question": q, "gold": gold, "pred": pred,
                 "source": MODEL, **run_eval.score(pred, gold, lang)})
C.save_json(rows, "baseline_llm_recent.json")
print("QA lenient", sum(r["lenient"] for r in rows) / len(rows),
      "EM", sum(r["em"] for r in rows) / len(rows), f"{(time.time() - T0) / 3600:.1f}h", flush=True)

# ── 2. Argument labelling (prompt of kernel 6) ───────────────────────────────
ROLES = {"ARG0": "agent / doer", "ARG1": "patient / theme / thing affected",
         "ARG2": "instrument, beneficiary, attribute or end state",
         "ARG3": "starting point or beneficiary", "ARG4": "end point",
         "ARGM-TMP": "time", "ARGM-LOC": "location", "ARGM-MNR": "manner",
         "ARGM-CAU": "cause", "ARGM-PRP": "purpose", "ARGM-DIR": "direction",
         "ARGM-EXT": "extent", "ARGM-NEG": "negation", "ARGM-MOD": "modal",
         "ARGM-DIS": "discourse marker", "ARGM-ADV": "other adverbial",
         "ARGM-PRD": "secondary predication"}
SYSTEM = ("You are a semantic role labeller (PropBank style). You get a sentence as numbered "
          "words; the predicate is marked with [[ ]]. List the arguments of that predicate, "
          "one per line, as: word number<TAB>role. Give only the head word of each argument "
          "(one word per argument). Roles:\n" +
          "\n".join(f"{r}: {d}" for r, d in ROLES.items()) +
          "\nIf there are no arguments, reply NONE. Reply with the lines only.")


def render(ex):
    return " ".join(f"{i + 1}:[[{w}]]" if i == ex["pred"] else f"{i + 1}:{w}"
                    for i, w in enumerate(ex["words"]))


def answer(ex):
    lines = [f"{i + 1}\t{l[2:]}" for i, l in enumerate(ex["labels"]) if l not in ("O", "B-V")]
    return "\n".join(lines) or "NONE"


def demos(lang, k):
    if k == 0:
        return []
    pool = [e for e in C.load_up2(lang, "train")[0]
            if 2 <= sum(l not in ("O", "B-V") for l in e["labels"]) and len(e["words"]) <= 25]
    return random.Random(42).sample(pool, k)


def label(ex, shots):
    msgs = [{"role": "system", "content": SYSTEM}]
    for d in shots:
        msgs += [{"role": "user", "content": render(d)},
                 {"role": "assistant", "content": answer(d)}]
    msgs.append({"role": "user", "content": render(ex)})
    text = chat(msgs, 96)
    labels = ["O"] * len(ex["words"])
    for m in re.finditer(r"(\d+)\s*[\t:\-–>]+\s*((?:ARGM-[A-Z]+)|(?:ARG\d))", text):
        i = int(m.group(1)) - 1
        if 0 <= i < len(labels) and i != ex["pred"]:
            labels[i] = "B-" + m.group(2)
    labels[ex["pred"]] = "B-V"
    return labels, text


def score(gold, pred):
    drop = lambda seqs: [["O" if l == "B-V" else l for l in s] for s in seqs]
    s = lambda g, p: {"precision": float(precision_score(g, p)),
                      "recall": float(recall_score(g, p)), "f1": float(f1_score(g, p))}
    return {"n": len(gold), "with_V": s(gold, pred), "without_V": s(drop(gold), drop(pred))}


summary, raw = {"model": MODEL}, []
for k in (0, 5):
    for lang in ("hi", "ta", "zh"):
        if (time.time() - T0) / 3600 > 11:
            print("stopping (time)", flush=True)
            break
        test = C.load_up2(lang, "test")[0]
        shots = demos(lang, k)
        gold, pred = [], []
        for ex in test:
            p, text = label(ex, shots)
            gold.append(ex["labels"])
            pred.append(p)
            raw.append({"lang": lang, "k": k, "sid": ex["sid"], "pred_idx": ex["pred"],
                        "output": text})
        single = [i for i, ex in enumerate(test) if ex["n_preds"] == 1]
        summary[f"{lang}_k{k}"] = {"all": score(gold, pred),
                                   "single": score([gold[i] for i in single],
                                                   [pred[i] for i in single])}
        print(lang, k, round(summary[f"{lang}_k{k}"]["all"]["without_V"]["f1"], 3),
              f"{(time.time() - T0) / 3600:.1f}h", flush=True)
        C.save_json(summary, "llm_recent_srl_summary.json")
        C.save_json(raw, "llm_recent_srl_outputs.json")
print("done", flush=True)
