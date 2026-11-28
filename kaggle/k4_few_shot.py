"""
Kaggle kernel 4 (GPU): few-shot learning curve on UP 2.0 Hindi, Tamil and Chinese.

Starts from the predicate-marker model of kernel 2 (seed 42, trained on English EWT only)
and fine-tunes it on k randomly sampled target-language training sentences (all their
predicates), k in {100, 300, 1000, all}. Each point is repeated with seeds 13, 42 and 87;
the seed sets both the sentence sample and the training run. Hyperparameters are fixed in
advance (lr 2e-5, 10/5/3 epochs for <=300 / <=1000 / more sentences); the test split is
used only for the final scores.

A joint model fine-tuned on all Hindi, Tamil and Chinese training data (seed 42) is also
scored on English EWT and on the 1000-case QA set.
"""

import glob
import os
import random
import shutil
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "seqeval"], check=False)

SRC = os.path.dirname(glob.glob("/kaggle/input/**/srl_common.py", recursive=True)[0])
CODE = "/kaggle/working/code"
for sub in ("experiments", "src/inference"):
    os.makedirs(os.path.join(CODE, sub), exist_ok=True)
for name in os.listdir(SRC):
    dst = {"srl_common.py": "", "run_eval.py": "experiments"}.get(name, "src/inference")
    shutil.copy(os.path.join(SRC, name), os.path.join(CODE, dst, name))
sys.path.insert(0, CODE)
import srl_common as C  # noqa: E402
from transformers import AutoConfig, pipeline  # noqa: E402

PM = os.path.dirname(glob.glob("/kaggle/input/**/pm_seed42/config.json", recursive=True)[0])
cfg = AutoConfig.from_pretrained(PM)
labels = [cfg.id2label[i] for i in range(len(cfg.id2label))]
print("init:", PM, " labels:", len(labels), flush=True)

LANGS = ("hi", "ta", "zh")
train_data = {l: C.load_up2(l, "train")[0] for l in LANGS}
test_data = {l: C.load_up2(l, "test")[0] for l in LANGS}
SIZES = (100, 300, 1000, None)  # None = all training sentences
SEEDS = (13, 42, 87)


def sample(exs, k, seed):
    sids = sorted({e["sid"] for e in exs})
    if k is not None and k < len(sids):
        sids = set(random.Random(seed).sample(sids, k))
    else:
        k, sids = len(sids), set(sids)
    return [e for e in exs if e["sid"] in sids], k


def epochs_for(k):
    return 10 if k <= 300 else 5 if k <= 1000 else 3


def score(model_dir, lang):
    exs = test_data[lang]
    return {"all": C.eval_ewt(model_dir, exs, use_marker=True),
            "single": C.eval_ewt(model_dir, [e for e in exs if e["n_preds"] == 1],
                                 use_marker=True)}


summary = {"zero_shot": {l: score(PM, l) for l in LANGS}, "curve": []}
print("zero-shot", {l: round(summary["zero_shot"][l]["all"]["without_V"]["f1"], 3)
                    for l in LANGS}, flush=True)
C.save_json(summary, "fewshot_summary.json")

for lang in LANGS:
    n_sents = len({e["sid"] for e in train_data[lang]})
    for size in SIZES:
        if size is not None and size >= n_sents:
            continue  # the "all" point covers it
        for seed in SEEDS:
            exs, k = sample(train_data[lang], size, seed)
            out = f"/kaggle/working/fs_{lang}_{k}_{seed}"
            C.train(exs, None, out, init=PM, label_list=labels, use_marker=True,
                    epochs=epochs_for(k), lr=2e-5, seed=seed)
            row = {"lang": lang, "sentences": k, "instances": len(exs), "seed": seed,
                   "epochs": epochs_for(k), **score(out, lang)}
            summary["curve"].append(row)
            print(lang, k, seed, round(row["all"]["without_V"]["f1"], 3), flush=True)
            C.save_json(summary, "fewshot_summary.json")
            shutil.rmtree(out, ignore_errors=True)

# Joint model on all target-language training data
joint = [e for l in LANGS for e in train_data[l]]
out = "/kaggle/working/fs_joint_42"
C.train(joint, None, out, init=PM, label_list=labels, use_marker=True, epochs=3, lr=2e-5,
        seed=42)
ewt_test = C.instances(C.load_ewt()["test"], "all")
summary["joint"] = {"instances": len(joint), **{l: score(out, l) for l in LANGS},
                    "ewt_all_predicates": C.eval_ewt(out, ewt_test, use_marker=True)}
C.save_json(summary, "fewshot_summary.json")

finder = pipeline("token-classification", model=C.V2, aggregation_strategy="simple", device=0)
wrap = lambda p: C.PredicateMarkedPipe(p, finder)
C.run_qa("fewshot_joint_offsets", out, use_rules=True, pipe_wrapper=wrap)
C.run_qa("fewshot_joint_offsets_norules", out, use_rules=False, pipe_wrapper=wrap)
shutil.rmtree(out, ignore_errors=True)
print("done", flush=True)
