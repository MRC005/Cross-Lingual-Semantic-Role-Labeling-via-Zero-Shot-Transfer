"""
Kaggle kernel 8 (GPU): QA re-run after the post-processing fix.

postprocess_answer no longer strips word endings that look like case markers (it cut stems
such as Assamese সুৰ -> সু). This kernel re-runs the QA evaluation for the models whose
checkpoints are not kept: the control model and the seed-42 BhashaSRL-Joint and
BhashaSRL-Joint+EN models are re-trained with their original, deterministic recipes, and the
kept BhashaSRL-PM seed-42 checkpoint is re-scored.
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
pm_labels = [AutoConfig.from_pretrained(PM).id2label[i]
             for i in range(len(AutoConfig.from_pretrained(PM).id2label))]
finder = pipeline("token-classification", model=C.V2, aggregation_strategy="simple", device=0)
wrap = lambda p: C.PredicateMarkedPipe(p, finder)
ewt = C.load_ewt()

C.run_qa("pm_seed42_offsets", PM, use_rules=True, pipe_wrapper=wrap)

# Control: BhashaSRL-FS recipe without the 40 target-language sentences (as in kernel 1)
labels = list(AutoConfig.from_pretrained(C.V3).label2id.keys())
ctrl = "/kaggle/working/control"
C.train(C.instances(ewt["train"], "first"), None, ctrl, init=C.V2, label_list=labels,
        use_marker=False, epochs=5, lr=5e-6, seed=42, copy_head_from=C.V2)
print("control EWT first-predicate:",
      C.eval_ewt(ctrl, C.instances(ewt["test"], "first"))["without_V"], flush=True)
C.run_qa("control_offsets", ctrl, use_rules=True)
C.run_qa("control_offsets_norules", ctrl, use_rules=False)
shutil.rmtree(ctrl, ignore_errors=True)

LANGS = ("hi", "ta", "zh")
joint = [e for l in LANGS for e in C.load_up2(l, "train")[0]]
ewt_train = C.instances(ewt["train"], "all")
for name, exs in (("joint", joint),
                  ("joint_en", joint + random.Random(42).sample(ewt_train, 10000))):
    out = f"/kaggle/working/{name}"
    C.train(exs, None, out, init=PM, label_list=pm_labels, use_marker=True, epochs=3, lr=2e-5,
            seed=42)
    C.run_qa(f"{name}_seed42_offsets", out, use_rules=True, pipe_wrapper=wrap)
    shutil.rmtree(out, ignore_errors=True)
print("done", flush=True)
