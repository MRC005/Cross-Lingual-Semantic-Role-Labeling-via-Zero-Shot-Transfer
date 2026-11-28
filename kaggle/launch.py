"""
launch.py — Upload the code as a private Kaggle dataset and push the GPU kernels.

    python kaggle/launch.py push [slug ...] # create/update dataset, push all (or the named) kernels
    python kaggle/launch.py status          # kernel status
    python kaggle/launch.py fetch           # download outputs into experiments/results/kaggle/

Needs a Kaggle API token: ~/.kaggle/access_token (new KGAT_ tokens) or ~/.kaggle/kaggle.json.
GPU and internet must be enabled for the account (phone-verified).
"""

import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STAGE = os.path.join(HERE, "_upload")
KERNELS = {"srl-k1-ewt-control": "k1_ewt_and_control.py",
           "srl-k2-predicate-marker": "k2_predicate_marker.py",
           "srl-k3-baselines": "k3_baselines.py",
           "srl-k4-few-shot": "k4_few_shot.py",
           "srl-k5-joint-english": "k5_joint_english.py",
           "srl-k6-llm-srl": "k6_llm_srl.py",
           "srl-k7-predictions": "k7_predictions.py",
           "srl-k8-qa-rerun": "k8_qa_rerun.py",
           "srl-k9-indic-encoder": "k9_indic_encoder.py",
           "srl-k10-llm-recent": "k10_llm_recent.py",
           "srl-k11-multiseed-qa": "k11_multiseed_qa.py"}
# Kernels that read another kernel's output (k4 starts from the k2 checkpoint).
KERNEL_SOURCES = {"srl-k4-few-shot": ["srl-k2-predicate-marker"],
                  "srl-k5-joint-english": ["srl-k2-predicate-marker"],
                  "srl-k7-predictions": ["srl-k2-predicate-marker"],
                  "srl-k8-qa-rerun": ["srl-k2-predicate-marker"]}
FILES = ["experiments/run_eval.py", "src/inference/demo_few_shot.py",
         "src/inference/demo_v2_roberta.py", "src/inference/span_utils.py", "src/inference/Eval.py"]


def kaggle(*args):
    print("+ kaggle", " ".join(args), flush=True)
    return subprocess.run(["kaggle", *args], check=False)


def user():
    """Username from whichever credential the Kaggle CLI finds (access_token or kaggle.json)."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api.config_values[api.CONFIG_NAME_USER]


def push(only=()):
    u = user()
    shutil.rmtree(STAGE, ignore_errors=True)
    os.makedirs(STAGE)
    shutil.copy(os.path.join(HERE, "srl_common.py"), STAGE)
    for rel in FILES:  # flat: Kaggle datasets do not keep folders reliably
        shutil.copy(os.path.join(ROOT, rel), STAGE)
    ds = f"{u}/srl-paper-code"
    with open(os.path.join(STAGE, "dataset-metadata.json"), "w") as f:
        json.dump({"title": "srl-paper-code", "id": ds, "licenses": [{"name": "MIT"}]}, f)
    if kaggle("datasets", "status", ds).returncode == 0:
        kaggle("datasets", "version", "-p", STAGE, "-m", "update")
    else:
        kaggle("datasets", "create", "-p", STAGE)
    for _ in range(60):  # kernels attach the dataset version that is ready at push time
        r = subprocess.run(["kaggle", "datasets", "status", ds], capture_output=True, text=True)
        if "ready" in r.stdout.lower():
            break
        time.sleep(10)

    for slug, script in KERNELS.items():
        if only and slug not in only:
            continue
        kdir = os.path.join(HERE, "_kernels", slug)
        shutil.rmtree(kdir, ignore_errors=True)
        os.makedirs(kdir)
        shutil.copy(os.path.join(HERE, script), kdir)
        meta = {"id": f"{u}/{slug}", "title": slug, "code_file": script, "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True,
                "enable_internet": True, "dataset_sources": [ds],
                "kernel_sources": [f"{u}/{k}" for k in KERNEL_SOURCES.get(slug, [])]}
        with open(os.path.join(kdir, "kernel-metadata.json"), "w") as f:
            json.dump(meta, f, indent=1)
        kaggle("kernels", "push", "-p", kdir)


def status():
    u = user()
    for slug in KERNELS:
        kaggle("kernels", "status", f"{u}/{slug}")


def fetch():
    u = user()
    for slug in KERNELS:
        out = os.path.join(ROOT, "experiments", "results", "kaggle", slug)
        os.makedirs(out, exist_ok=True)
        kaggle("kernels", "output", f"{u}/{slug}", "-p", out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "push":
        push(set(sys.argv[2:]))
    else:
        {"status": status, "fetch": fetch}[cmd]()
