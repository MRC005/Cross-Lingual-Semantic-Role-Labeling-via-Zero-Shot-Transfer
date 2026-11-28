"""
Kaggle kernel 9 (GPU): Indic-specific encoders with the BhashaSRL-PM recipe.

Replaces XLM-RoBERTa-base with MuRIL (google/muril-base-cased; Khanuja et al., 2021) and, if
time allows, IndicBERT v2 (ai4bharat/IndicBERTv2-MLM-only; Doddapaneni et al., 2023), and runs
exactly the recipe of kernels 2 and 4:

  1. predicate-marked training on all EWT predicate instances (5 epochs, lr 2e-5);
     MuRIL with seeds 13, 42, 87, IndicBERT v2 with seed 42;
  2. zero-shot scores on EWT test and the UP 2.0 Hindi, Tamil and Chinese test sets;
  3. from the seed-42 checkpoint: k = 100 target-language sentences (Hindi, Tamil; seeds 13,
     42, 87, 10 epochs) and a joint model on all Hindi, Tamil and Chinese training data
     (3 epochs, seed 42).

Neither encoder was pretrained on Chinese, so Chinese scores are reported for completeness only.
Per-instance UP 2.0 test predictions of the seed-42 models are saved so that they can also be
scored against the authors' corrected Hindi and Tamil labels (experiments/rescore_gold_check.py).
"""

import glob
import os
import random
import shutil
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "seqeval", "sentencepiece"],
               check=False)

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
import srl_common as C  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForTokenClassification, AutoTokenizer  # noqa: E402

ENCODERS = [("muril", "google/muril-base-cased", (13, 42, 87)),
            ("indicbert2", "ai4bharat/IndicBERTv2-MLM-only", (42,))]
TIME_LIMIT_H = 10.5  # stop starting new work before Kaggle's 12-hour limit
LANGS = ("hi", "ta", "zh")
FS_LANGS = ("hi", "ta")

data = C.load_ewt()
ewt_train = C.instances(data["train"], "all")
ewt_test = C.instances(data["test"], "all")
labels = ["O"] + sorted({l for ex in ewt_train for l in ex["labels"] if l != "O"})
up2_train = {l: C.load_up2(l, "train")[0] for l in LANGS}
up2_test = {l: C.load_up2(l, "test")[0] for l in LANGS}
print("EWT instances:", len(ewt_train), " labels:", len(labels), flush=True)


def hours():
    return (time.time() - T0) / 3600


def score(model_dir, lang):
    exs = up2_test[lang]
    return {"all": C.eval_ewt(model_dir, exs, use_marker=True),
            "single": C.eval_ewt(model_dir, [e for e in exs if e["n_preds"] == 1],
                                 use_marker=True)}


@torch.no_grad()
def predictions(model_dir, lang):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    out = []
    for ex in up2_test[lang]:
        p = C.predict_words(model, tok, ex["words"], True, ex["pred"])
        out.append(["B-" + l[2:] if l.startswith("I-") else l for l in p])
    return out


def sample(exs, k, seed):
    sids = sorted({e["sid"] for e in exs})
    sids = set(random.Random(seed).sample(sids, min(k, len(sids))))
    return [e for e in exs if e["sid"] in sids]


summary = {}
preds = {"sid": {l: [e["sid"] for e in up2_test[l]] for l in FS_LANGS},
         "pred_idx": {l: [e["pred"] for e in up2_test[l]] for l in FS_LANGS}}
for key, init, seeds in ENCODERS:
    if hours() > TIME_LIMIT_H - 2:
        print("skipping", key, "(time)", flush=True)
        continue
    try:
        t = AutoTokenizer.from_pretrained(init, use_fast=True)
        assert t.is_fast, "a fast tokenizer is needed for word_ids()"
        t(["a", "test"], is_split_into_words=True).word_ids()
    except Exception as e:  # noqa: BLE001
        print("cannot load", init, e, flush=True)
        summary[key] = {"error": str(e)}
        continue
    res = summary.setdefault(key, {"model": init, "zero_shot": {}, "k100": [], "joint": None})
    for seed in seeds:
        out = f"/kaggle/working/{key}_pm_{seed}"
        C.train(ewt_train, None, out, init=init, label_list=labels, use_marker=True, epochs=5,
                lr=2e-5, seed=seed)
        res["zero_shot"][seed] = {"ewt_all_predicates": C.eval_ewt(out, ewt_test, use_marker=True),
                                  **{l: score(out, l) for l in LANGS}}
        print(key, seed, {l: round(res["zero_shot"][seed][l]["all"]["without_V"]["f1"], 3)
                          for l in LANGS}, f"{hours():.1f}h", flush=True)
        C.save_json(summary, "indic_encoder_summary.json")
        if seed != 42:
            shutil.rmtree(out, ignore_errors=True)
    pm = f"/kaggle/working/{key}_pm_42"
    for l in FS_LANGS:
        preds[f"{key}_pm"] = {**preds.get(f"{key}_pm", {}), l: predictions(pm, l)}
    C.save_json(preds, "indic_encoder_predictions.json")

    for lang in FS_LANGS:
        for seed in (13, 42, 87):
            if hours() > TIME_LIMIT_H:
                break
            out = f"/kaggle/working/{key}_k100_{lang}_{seed}"
            C.train(sample(up2_train[lang], 100, seed), None, out, init=pm, label_list=labels,
                    use_marker=True, epochs=10, lr=2e-5, seed=seed)
            res["k100"].append({"lang": lang, "seed": seed, **score(out, lang)})
            if seed == 42:
                preds[f"{key}_k100"] = {**preds.get(f"{key}_k100", {}), lang: predictions(out, lang)}
                C.save_json(preds, "indic_encoder_predictions.json")
            print(key, "k100", lang, seed,
                  round(res["k100"][-1]["all"]["without_V"]["f1"], 3), flush=True)
            C.save_json(summary, "indic_encoder_summary.json")
            shutil.rmtree(out, ignore_errors=True)

    if hours() < TIME_LIMIT_H:
        out = f"/kaggle/working/{key}_joint_42"
        C.train([e for l in LANGS for e in up2_train[l]], None, out, init=pm, label_list=labels,
                use_marker=True, epochs=3, lr=2e-5, seed=42)
        res["joint"] = {l: score(out, l) for l in LANGS}
        preds[f"{key}_joint"] = {l: predictions(out, l) for l in FS_LANGS}
        C.save_json(preds, "indic_encoder_predictions.json")
        C.save_json(summary, "indic_encoder_summary.json")
        print(key, "joint", {l: round(res["joint"][l]["all"]["without_V"]["f1"], 3)
                             for l in LANGS}, flush=True)
        shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(pm, ignore_errors=True)
print("done", f"{hours():.1f}h", flush=True)
