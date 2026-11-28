"""
Kaggle kernel 5 (GPU): joint few-shot model, with and without English replay.

Starts from the predicate-marker model of kernel 2 (seed 42) and fine-tunes it on all
UP 2.0 Hindi, Tamil and Chinese training data ("joint"), or on the same data plus 10,000
randomly sampled English EWT predicate instances ("joint+en"), for seeds 13, 42 and 87.
Hyperparameters match kernel 4 (lr 2e-5, 3 epochs). Every model is scored on the UP 2.0
test sets, on the full English EWT test split and on the 1000-case QA set.
"""

import glob
import os
import random
import shutil
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "seqeval"], check=False)

# Prefer the code dataset over the copy inside kernel 2's output (which may be older).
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
from transformers import AutoConfig, pipeline  # noqa: E402

PM = os.path.dirname(glob.glob("/kaggle/input/**/pm_seed42/config.json", recursive=True)[0])
cfg = AutoConfig.from_pretrained(PM)
labels = [cfg.id2label[i] for i in range(len(cfg.id2label))]

LANGS = ("hi", "ta", "zh")
target = [e for l in LANGS for e in C.load_up2(l, "train")[0]]
test_data = {l: C.load_up2(l, "test")[0] for l in LANGS}
ewt = C.load_ewt()
ewt_train = C.instances(ewt["train"], "all")
ewt_test = C.instances(ewt["test"], "all")
N_ENGLISH = 10000
finder = pipeline("token-classification", model=C.V2, aggregation_strategy="simple", device=0)
wrap = lambda p: C.PredicateMarkedPipe(p, finder)

summary = {}
for seed in (13, 42, 87):
    for name in ("joint", "joint_en"):
        exs = list(target)
        if name == "joint_en":
            exs += random.Random(seed).sample(ewt_train, N_ENGLISH)
        out = f"/kaggle/working/{name}_{seed}"
        C.train(exs, None, out, init=PM, label_list=labels, use_marker=True, epochs=3,
                lr=2e-5, seed=seed)
        res = {"instances": len(exs),
               "ewt_all_predicates": C.eval_ewt(out, ewt_test, use_marker=True)}
        for l in LANGS:
            res[l] = {"all": C.eval_ewt(out, test_data[l], use_marker=True),
                      "single": C.eval_ewt(out, [e for e in test_data[l] if e["n_preds"] == 1],
                                           use_marker=True)}
        summary[f"{name}_{seed}"] = res
        print(name, seed, {l: round(res[l]["all"]["without_V"]["f1"], 3) for l in LANGS},
              "en", round(res["ewt_all_predicates"]["without_V"]["f1"], 3), flush=True)
        C.save_json(summary, "joint_summary.json")
        C.run_qa(f"{name}_seed{seed}_offsets", out, use_rules=True, pipe_wrapper=wrap)
        C.run_qa(f"{name}_seed{seed}_offsets_norules", out, use_rules=False, pipe_wrapper=wrap)
        shutil.rmtree(out, ignore_errors=True)
print("done", flush=True)
