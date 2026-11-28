"""
Kaggle kernel 6 (GPU): LLM baseline for SRL on the UP 2.0 Hindi, Tamil and Chinese test sets.

Qwen2.5-7B-Instruct receives the sentence as numbered words with the predicate marked and
returns "word number<TAB>role" lines for the head words of its arguments. It runs with no
examples (k=0) and with k=5 labelled examples drawn once from the UP 2.0 training split of
the same language (seed 42), matching the few-shot setting of kernel 4. Predictions are
scored exactly like the XLM-R models: head-word seqeval F1 with and without V.
"""

import glob
import os
import random
import re
import shutil
import subprocess
import sys

import torch

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "seqeval", "accelerate"],
               check=False)

SRC = os.path.dirname(glob.glob("/kaggle/input/**/srl_common.py", recursive=True)[0])
CODE = "/kaggle/working/code"
os.makedirs(CODE, exist_ok=True)
shutil.copy(os.path.join(SRC, "srl_common.py"), CODE)
sys.path.insert(0, CODE)
import srl_common as C  # noqa: E402
from seqeval.metrics import f1_score, precision_score, recall_score  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

LANGS = ("hi", "ta", "zh")
K = (0, 5)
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

name = "Qwen/Qwen2.5-7B-Instruct" if torch.cuda.device_count() >= 2 else "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
llm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16,
                                           device_map="auto").eval()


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


@torch.no_grad()
def predict(ex, shots):
    msgs = [{"role": "system", "content": SYSTEM}]
    for d in shots:
        msgs += [{"role": "user", "content": render(d)},
                 {"role": "assistant", "content": answer(d)}]
    msgs.append({"role": "user", "content": render(ex)})
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(prompt, return_tensors="pt").to(llm.device)
    out = llm.generate(**enc, max_new_tokens=96, do_sample=False)
    text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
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


summary, raw = {}, []
for lang in LANGS:
    test = C.load_up2(lang, "test")[0]
    for k in K:
        shots = demos(lang, k)
        gold, pred = [], []
        for j, ex in enumerate(test):
            p, text = predict(ex, shots)
            gold.append(ex["labels"])
            pred.append(p)
            raw.append({"lang": lang, "k": k, "sid": ex["sid"], "pred_idx": ex["pred"],
                        "output": text})
        single = [i for i, ex in enumerate(test) if ex["n_preds"] == 1]
        summary[f"{lang}_k{k}"] = {"all": score(gold, pred),
                                   "single": score([gold[i] for i in single],
                                                   [pred[i] for i in single])}
        print(lang, k, round(summary[f"{lang}_k{k}"]["all"]["without_V"]["f1"], 3), flush=True)
        C.save_json({"model": name, **summary}, "llm_srl_summary.json")
        C.save_json(raw, "llm_srl_outputs.json")
print("done", flush=True)
