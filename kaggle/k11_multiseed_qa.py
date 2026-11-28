"""
Kaggle kernel 11 (GPU): QA results over three training seeds.

The QA benchmark numbers of BhashaSRL-PM and BhashaSRL-Joint use the seed-42 runs. This kernel
re-trains both with seeds 13 and 87, using the recipes of kernels 2 and 4 unchanged, and scores
them on the 1000-case QA set with the same pipeline (predicate found with BhashaSRL-ZS's V label,
offset-based span reconstruction, fallbacks on). Together with the seed-42 files in
experiments/results this gives a mean and standard deviation over three seeds.

BhashaSRL-FS cannot be re-trained here, because its 40 hand-written sentences are not part of
the released data.
"""

import glob
import os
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
from transformers import pipeline  # noqa: E402

data = C.load_ewt()
ewt_train = C.instances(data["train"], "all")
labels = ["O"] + sorted({l for ex in ewt_train for l in ex["labels"] if l != "O"})
joint = [e for l in ("hi", "ta", "zh") for e in C.load_up2(l, "train")[0]]
finder = pipeline("token-classification", model=C.V2, aggregation_strategy="simple", device=0)
wrap = lambda p: C.PredicateMarkedPipe(p, finder)

for seed in (13, 87):
    pm = f"/kaggle/working/pm_seed{seed}"
    C.train(ewt_train, None, pm, init="xlm-roberta-base", label_list=labels, use_marker=True,
            epochs=5, lr=2e-5, seed=seed)
    C.run_qa(f"pm_seed{seed}_offsets", pm, use_rules=True, pipe_wrapper=wrap)
    out = f"/kaggle/working/joint_seed{seed}"
    C.train(joint, None, out, init=pm, label_list=labels, use_marker=True, epochs=3, lr=2e-5,
            seed=seed)
    C.run_qa(f"joint_seed{seed}_offsets", out, use_rules=True, pipe_wrapper=wrap)
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(pm, ignore_errors=True)
    print("seed", seed, "done", flush=True)
print("done", flush=True)
