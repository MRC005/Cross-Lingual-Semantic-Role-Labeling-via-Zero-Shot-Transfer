"""
Kaggle kernel 2 (GPU): SRL with a predicate marker, three seeds.

Trains xlm-roberta-base on every predicate instance of EWT (40,284) with the
predicate wrapped in <p> ... </p> (Shi & Lin, 2019), for seeds 13, 42 and 87.
Each model is scored on the full EWT test split, on the UP 2.0 Hindi, Tamil and
Chinese test sets (gold predicate marked), and on the 1000-case QA set,
where the predicate is located with v2's V label and then marked.
"""

import glob
import os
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
from transformers import pipeline  # noqa: E402

data = C.load_ewt()
train = C.instances(data["train"], "all")
test_all = C.instances(data["test"], "all")
up2 = {lang: C.load_up2(lang)[0] for lang in ("hi", "ta", "zh")}
labels = ["O"] + sorted({l for ex in train for l in ex["labels"] if l != "O"})
print("train instances:", len(train), " labels:", len(labels), flush=True)

finder = pipeline("token-classification", model=C.V2, aggregation_strategy="simple",
                  device=0)
summary = {}
for seed in (13, 42, 87):
    out = f"/kaggle/working/pm_seed{seed}"
    C.train(train, None, out, init="xlm-roberta-base", label_list=labels, use_marker=True,
            epochs=5, lr=2e-5, seed=seed)
    summary[seed] = {"ewt_all_predicates": C.eval_ewt(out, test_all, use_marker=True)}
    for lang, exs in up2.items():
        summary[seed][f"up2_{lang}_all"] = C.eval_ewt(out, exs, use_marker=True)
        summary[seed][f"up2_{lang}_single"] = C.eval_ewt(
            out, [e for e in exs if e["n_preds"] == 1], use_marker=True)
    print(seed, summary[seed], flush=True)
    wrappers = []

    def wrap(p):
        w = C.PredicateMarkedPipe(p, finder)
        wrappers.append(w)
        return w

    C.run_qa(f"pm_seed{seed}_offsets", out, use_rules=True, pipe_wrapper=wrap)
    C.run_qa(f"pm_seed{seed}_offsets_norules", out, use_rules=False, pipe_wrapper=wrap)
    summary[seed]["predicate_found_rate"] = [w.found / max(w.calls, 1) for w in wrappers]
    C.save_json(summary, "pm_summary.json")
    if seed != 42:
        shutil.rmtree(out, ignore_errors=True)  # keep one checkpoint for release
print("done", flush=True)
