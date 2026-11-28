"""
Kaggle kernel 1 (GPU): English EWT evaluation of the released models + few-shot control.

  1. seqeval on the full EWT test split for v2 and v3, with and without V,
     on (a) the first predicate of every sentence (v2's training recipe) and
     (b) sentences with exactly one predicate; the same on the UP 2.0 Hindi,
     Tamil and Chinese test sets (silver, projected annotation).
  2. Control: continue v2 for 5 epochs on English only, with v3's 85-label set
     and hyperparameters, but no Tamil/Assamese sentences. Score it on the
     1000-case QA set; if Hindi still improves, the v3 gain is not from the
     target-language data.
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
from transformers import AutoConfig  # noqa: E402

data = C.load_ewt()
test_first = C.instances(data["test"], "first")
test_single = [ex for ex in C.instances(data["test"], "all") if ex["n_preds"] == 1]
print("test first-predicate:", len(test_first), " single-predicate:", len(test_single), flush=True)

up2 = {lang: C.load_up2(lang)[0] for lang in ("hi", "ta", "zh")}


def evaluate(mid):
    res = {"first_predicate": C.eval_ewt(mid, test_first),
           "single_predicate": C.eval_ewt(mid, test_single)}
    for lang, exs in up2.items():
        res[f"up2_{lang}_single"] = C.eval_ewt(mid, [e for e in exs if e["n_preds"] == 1])
        res[f"up2_{lang}_first"] = C.eval_ewt(mid, C.first_predicate(exs))
    return res


ewt = {}
for name, mid in (("v2", C.V2), ("v3", C.V3)):
    ewt[name] = evaluate(mid)
    print(name, ewt[name], flush=True)
C.save_json(ewt, "ewt_released.json")

# Control: v3 recipe without the 40 target-language sentences
labels = list(AutoConfig.from_pretrained(C.V3).label2id.keys())
ctrl_dir = "/kaggle/working/control"
C.train(C.instances(data["train"], "first"), None, ctrl_dir, init=C.V2, label_list=labels,
        use_marker=False, epochs=5, lr=5e-6, seed=42, copy_head_from=C.V2)
ewt["control"] = evaluate(ctrl_dir)
C.save_json(ewt, "ewt_released.json")

C.run_qa("control_offsets", ctrl_dir, use_rules=True)
C.run_qa("control_offsets_norules", ctrl_dir, use_rules=False)
shutil.rmtree(ctrl_dir, ignore_errors=True)  # keep the output small
print("done", flush=True)
