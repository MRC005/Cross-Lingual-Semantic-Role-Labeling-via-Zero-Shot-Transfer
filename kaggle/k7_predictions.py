"""
Kaggle kernel 7 (GPU): per-instance predictions for paired bootstrap tests.

Re-trains the seed-42 models behind the main natural-text comparisons (they are deterministic,
so the scores match kernels 4 and 5) and saves every predicted label sequence:

  * BhashaSRL-ZS (v2, no marker) on single-predicate UP 2.0 test sentences
  * BhashaSRL-PM zero-shot, k = 100 per language, all Tamil data, Joint and Joint+EN
    on all UP 2.0 test instances, and PM / Joint / Joint+EN on EWT test

experiments/bootstrap_up2.py turns predictions.json into confidence intervals.
"""

import glob
import os
import random
import shutil
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "seqeval"], check=False)

found = glob.glob("/kaggle/input/**/srl_common.py", recursive=True)
SRC = os.path.dirname(sorted(found, key=lambda p: "srl-paper-code" not in p)[0])
CODE = "/kaggle/working/code"
os.makedirs(CODE, exist_ok=True)
shutil.copy(os.path.join(SRC, "srl_common.py"), CODE)
sys.path.insert(0, CODE)
import srl_common as C  # noqa: E402
import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer  # noqa: E402

PM = os.path.dirname(glob.glob("/kaggle/input/**/pm_seed42/config.json", recursive=True)[0])
cfg = AutoConfig.from_pretrained(PM)
labels = [cfg.id2label[i] for i in range(len(cfg.id2label))]
LANGS = ("hi", "ta", "zh")
SEED = 42
train_data = {l: C.load_up2(l, "train")[0] for l in LANGS}
test_data = {l: C.load_up2(l, "test")[0] for l in LANGS}
ewt_all = C.load_ewt()
ewt_test = C.instances(ewt_all["test"], "all")
ewt_train = C.instances(ewt_all["train"], "all")


def predict(model_dir, exs, use_marker):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    out = []
    for ex in exs:
        p = C.predict_words(model, tok, ex["words"], use_marker, ex["pred"] if use_marker else None)
        out.append(["B-" + l[2:] if l.startswith("I-") else l for l in p])
    return out


def sample(exs, k, seed):
    sids = sorted({e["sid"] for e in exs})
    if k is not None and k < len(sids):
        sids = set(random.Random(seed).sample(sids, k))
    return [e for e in exs if e["sid"] in sids]


preds = {"gold": {l: [e["labels"] for e in test_data[l]] for l in LANGS},
         "sid": {l: [e["sid"] for e in test_data[l]] for l in LANGS},
         "words": {l: [e["words"] for e in test_data[l]] for l in LANGS},
         "pred_idx": {l: [e["pred"] for e in test_data[l]] for l in LANGS},
         "n_preds": {l: [e["n_preds"] for e in test_data[l]] for l in LANGS},
         "ewt_gold": [e["labels"] for e in ewt_test]}


def save():
    C.save_json(preds, "predictions.json")


preds["zs_single"] = {l: predict(C.V2, test_data[l], use_marker=False) for l in LANGS}
preds["pm"] = {l: predict(PM, test_data[l], use_marker=True) for l in LANGS}
preds["pm_ewt"] = predict(PM, ewt_test, use_marker=True)
save()
print("zero-shot done", flush=True)

for lang in LANGS:
    out = f"/kaggle/working/k100_{lang}"
    C.train(sample(train_data[lang], 100, SEED), None, out, init=PM, label_list=labels,
            use_marker=True, epochs=10, lr=2e-5, seed=SEED)
    preds.setdefault("k100", {})[lang] = predict(out, test_data[lang], use_marker=True)
    shutil.rmtree(out, ignore_errors=True)
    save()
    print("k100", lang, flush=True)

out = "/kaggle/working/ta_all"
C.train(train_data["ta"], None, out, init=PM, label_list=labels, use_marker=True, epochs=5,
        lr=2e-5, seed=SEED)
preds["ta_all"] = predict(out, test_data["ta"], use_marker=True)
shutil.rmtree(out, ignore_errors=True)
save()
print("ta_all", flush=True)

joint = [e for l in LANGS for e in train_data[l]]
for name, exs in (("joint", joint),
                  ("joint_en", joint + random.Random(SEED).sample(ewt_train, 10000))):
    out = f"/kaggle/working/{name}"
    C.train(exs, None, out, init=PM, label_list=labels, use_marker=True, epochs=3, lr=2e-5,
            seed=SEED)
    preds[name] = {l: predict(out, test_data[l], use_marker=True) for l in LANGS}
    preds[name + "_ewt"] = predict(out, ewt_test, use_marker=True)
    shutil.rmtree(out, ignore_errors=True)
    save()
    print(name, flush=True)
print("done", flush=True)
