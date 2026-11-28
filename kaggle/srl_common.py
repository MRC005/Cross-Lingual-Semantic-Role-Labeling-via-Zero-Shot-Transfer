"""
srl_common.py — Shared code for the Kaggle GPU experiments.

  * load_ewt()            Universal Propositions English EWT (downloaded from GitHub)
  * instances()           one example per predicate, or the first predicate per sentence
  * train()               fine-tune XLM-R token classification (optionally with predicate markers)
  * eval_ewt()            seqeval F1 on EWT, with and without the predicate label V
  * PredicateMarkedPipe   inference wrapper that marks the predicate found by v2
  * run_qa()              1000-case QA evaluation through experiments/run_eval.py
"""

import json
import os
import random
import sys
import urllib.request

import numpy as np
import torch

CODE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("SRL_WORK", "/kaggle/working")
EWT_DIR = os.path.join(WORK, "ewt")
MARK_OPEN, MARK_CLOSE = "<p>", "</p>"
V2 = "cheralathan-m/cross-lingual-srl-v2"
V3 = "cheralathan-m/cross-lingual-srl-v3"


# ── Data ──────────────────────────────────────────────────────────────────────

def load_ewt():
    os.makedirs(EWT_DIR, exist_ok=True)
    out = {}
    for split in ("train", "dev", "test"):
        path = os.path.join(EWT_DIR, f"en_ewt-up-{split}.conllu")
        if not os.path.exists(path):
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/UniversalPropositions/UP-1.0/master/"
                f"UP_English-EWT/en_ewt-up-{split}.conllu", path)
        out[split] = parse_conllu(path)
    return out


# Universal Proposition Bank 2.0 (Jindal et al., 2022): SRL columns only, merged with UD 2.9 tokens.
# The annotation is projected from English, so these test sets are silver, not gold.
UP2 = {"hi": ("UP_Hindi-HDTB", "UD_Hindi-HDTB", "hi_hdtb"),
       "ta": ("UP_Tamil-TTB", "UD_Tamil-TTB", "ta_ttb"),
       "zh": ("UP_Chinese-GSD", "UD_Chinese-GSD", "zh_gsd")}


def _fetch(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def _blocks(path):
    """Yield (sent_id, rows) for each sentence; rows are tab-split token lines."""
    sid, rows = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# sent_id"):
                sid = line.split("=", 1)[1].strip()
            elif not line.strip():
                if rows:
                    yield sid, rows
                sid, rows = None, []
            elif not line.startswith("#"):
                rows.append(line.split("\t"))
    if rows:
        yield sid, rows


def up2_role(label):
    """UP 2.0 labels (A0, AM-LOC, C-A1, R-A0) → EWT-style labels (ARG0, ARGM-LOC, ...)."""
    import re
    label = re.sub(r"\bAM-", "ARGM-", label)
    label = re.sub(r"\bAA\b", "ARGA", label)
    return re.sub(r"\bA(\d)\b", r"ARG\1", label)


def load_up2(lang, split="test"):
    up_repo, ud_repo, prefix = UP2[lang]
    d = os.path.join(WORK, "up2")
    os.makedirs(d, exist_ok=True)
    up = _fetch(f"https://raw.githubusercontent.com/UniversalPropositions/{up_repo}/main/"
                f"{prefix}-up-{split}.conllup", os.path.join(d, f"{prefix}-up-{split}.conllup"))
    ud = _fetch(f"https://raw.githubusercontent.com/UniversalDependencies/{ud_repo}/r2.9/"
                f"{prefix}-ud-{split}.conllu", os.path.join(d, f"{prefix}-ud-{split}.conllu"))
    forms = {sid: {r[0]: r[1] for r in rows if r[0].isdigit()} for sid, rows in _blocks(ud)}
    out, skipped = [], 0
    for sid, rows in _blocks(up):
        if sid not in forms:
            skipped += 1
            continue
        ids = [r[0] for r in rows if r[0].isdigit()]
        if any(i not in forms[sid] for i in ids):
            skipped += 1
            continue
        words = [forms[sid][i] for i in ids]
        pos = {i: k for k, i in enumerate(ids)}
        preds = [r for r in rows if r[0].isdigit() and len(r) > 2 and r[1] != "_"]
        for r in preds:
            labels = ["O"] * len(words)
            for arg in (r[2].split("|") if r[2] != "_" else []):
                role, _, head = arg.rpartition(":")
                if head in pos:
                    labels[pos[head]] = "B-" + up2_role(role)
            labels[pos[r[0]]] = "B-V"
            out.append({"words": words, "labels": labels, "pred": pos[r[0]],
                        "n_preds": len(preds), "sid": sid})
    return out, skipped


def first_predicate(exs):
    """Keep the leftmost predicate of each sentence (v2's training recipe)."""
    best = {}
    for ex in exs:
        k = ex.get("sid", id(ex["words"]))
        if k not in best or ex["pred"] < best[k]["pred"]:
            best[k] = ex
    return list(best.values())


def parse_conllu(path):
    sents, cur = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                continue
            if not line.strip():
                if cur:
                    sents.append(cur)
                    cur = []
                continue
            cols = line.split("\t")
            if "-" in cols[0] or "." in cols[0]:
                continue
            cur.append({"form": cols[1], "pred": cols[10] if len(cols) > 10 else "_",
                        "args": cols[11:] if len(cols) > 11 else []})
    if cur:
        sents.append(cur)
    return sents


def to_label(raw):
    if raw in ("_", ""):
        return "O"
    return "B-" + raw


def instances(sents, mode="all"):
    """mode='all': one example per predicate; mode='first': first predicate only."""
    out = []
    for sent in sents:
        n = len(sent[0]["args"]) if sent else 0
        words = [t["form"] for t in sent]
        for p in range(n if mode == "all" else min(n, 1)):
            labels = [to_label(t["args"][p] if p < len(t["args"]) else "_") for t in sent]
            v = [i for i, l in enumerate(labels) if l == "B-V"]
            out.append({"words": words, "labels": labels, "pred": v[0] if v else None,
                        "n_preds": n})
    return out


def mark(words, labels, k):
    """Wrap word k in predicate markers; markers carry no label (None)."""
    return (words[:k] + [MARK_OPEN, words[k], MARK_CLOSE] + words[k + 1:],
            labels[:k] + [None, labels[k], None] + labels[k + 1:])


# ── Training ──────────────────────────────────────────────────────────────────

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TokDataset(torch.utils.data.Dataset):
    def __init__(self, exs, tok, label2id, use_marker, max_len=128):
        self.items = []
        for ex in exs:
            words, labels = ex["words"], ex["labels"]
            if use_marker and ex["pred"] is not None:
                words, labels = mark(words, labels, ex["pred"])
            enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len)
            prev, ids = None, []
            for w in enc.word_ids():
                if w is None or w == prev or labels[w] is None:
                    ids.append(-100)
                else:
                    ids.append(label2id.get(labels[w], label2id["O"]))
                prev = w
            enc["labels"] = ids
            self.items.append(enc)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def train(train_exs, dev_exs, out_dir, *, init, label_list, use_marker, epochs, lr, seed,
          batch_size=16, copy_head_from=None):
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, Trainer, TrainingArguments)
    seed_all(seed)
    tok = AutoTokenizer.from_pretrained(init)
    if use_marker:
        tok.add_special_tokens({"additional_special_tokens": [MARK_OPEN, MARK_CLOSE]})
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for l, i in label2id.items()}
    model = AutoModelForTokenClassification.from_pretrained(
        init, num_labels=len(label_list), id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True)
    if copy_head_from is not None:
        # keep the trained classifier rows for labels the source model already had
        src = AutoModelForTokenClassification.from_pretrained(copy_head_from)
        with torch.no_grad():
            for lab, j in src.config.label2id.items():
                if lab in label2id:
                    model.classifier.weight[label2id[lab]] = src.classifier.weight[j]
                    model.classifier.bias[label2id[lab]] = src.classifier.bias[j]
    if use_marker:
        model.resize_token_embeddings(len(tok))
    common = dict(output_dir=out_dir, learning_rate=lr, per_device_train_batch_size=batch_size,
                  per_device_eval_batch_size=64, num_train_epochs=epochs, weight_decay=0.01,
                  fp16=torch.cuda.is_available(), seed=seed, save_strategy="no",
                  eval_strategy="no", logging_steps=200, report_to=[])
    try:
        args = TrainingArguments(warmup_ratio=0.1, **common)
    except TypeError:  # newer transformers: a float warmup_steps is a ratio
        args = TrainingArguments(warmup_steps=0.1, **common)
    trainer = Trainer(model=model, args=args,
                      train_dataset=TokDataset(train_exs, tok, label2id, use_marker),
                      data_collator=DataCollatorForTokenClassification(tok))
    trainer.train()
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


# ── EWT evaluation ────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_words(model, tok, words, use_marker, pred_idx):
    w = words
    if use_marker and pred_idx is not None:
        w, _ = mark(words, [None] * len(words), pred_idx)
    enc = tok(w, is_split_into_words=True, truncation=True, max_length=128,
              return_tensors="pt").to(model.device)
    logits = model(**enc).logits[0]
    pred = logits.argmax(-1).tolist()
    out, prev = {}, None
    for pos, wid in enumerate(enc.word_ids()):
        if wid is not None and wid != prev:
            out[wid] = model.config.id2label[pred[pos]]
        prev = wid
    if use_marker and pred_idx is not None:
        # drop the two marker positions and map back to original word indices
        back = []
        for i in range(len(w)):
            if i in (pred_idx, pred_idx + 2):
                continue
            back.append(out.get(i, "O"))
        return back
    return [out.get(i, "O") for i in range(len(words))]


def eval_ewt(model_dir, exs, use_marker=False):
    from seqeval.metrics import f1_score, precision_score, recall_score
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    gold, pred = [], []
    for ex in exs:
        p = predict_words(model, tok, ex["words"], use_marker, ex["pred"])
        p = ["B-" + l[2:] if l.startswith("I-") else l for l in p]  # head-based gold
        gold.append(ex["labels"])
        pred.append(p)

    def score(g, p):
        return {"precision": float(precision_score(g, p)), "recall": float(recall_score(g, p)),
                "f1": float(f1_score(g, p))}

    drop_v = lambda seqs: [["O" if l == "B-V" else l for l in s] for s in seqs]
    return {"n": len(exs), "with_V": score(gold, pred),
            "without_V": score(drop_v(gold), drop_v(pred))}


# ── QA evaluation ─────────────────────────────────────────────────────────────

class PredicateMarkedPipe:
    """Find the predicate with v2's V label, mark it, run the marker model, map offsets back."""

    def __init__(self, pm_pipe, finder_pipe):
        self.pm, self.finder = pm_pipe, finder_pipe
        self.found = 0
        self.calls = 0

    def __call__(self, sentence):
        self.calls += 1
        verbs = [t for t in self.finder(sentence) if t["entity_group"] == "V"]
        if not verbs:
            return self.pm(sentence)
        self.found += 1
        a, b = verbs[0]["start"], verbs[0]["end"]
        while a > 0 and not sentence[a - 1].isspace() and not _cjk(sentence[a]):
            a -= 1
        while b < len(sentence) and not sentence[b].isspace() and not _cjk(sentence[b - 1]):
            b += 1
        o, c = MARK_OPEN + " ", " " + MARK_CLOSE
        marked = sentence[:a] + o + sentence[a:b] + c + sentence[b:]
        out = []
        for t in self.pm(marked):
            s, e = t["start"], t["end"]
            if s >= a + len(o) and e <= b + len(o):
                s, e = s - len(o), e - len(o)
            elif e <= a:
                pass
            elif s >= b + len(o) + len(c):
                s, e = s - len(o) - len(c), e - len(o) - len(c)
            else:
                continue  # marker token
            out.append({**t, "start": s, "end": e})
        return out


def _cjk(ch):
    return 0x2E80 <= ord(ch) <= 0x9FFF


def run_qa(name, model_dir, use_rules=True, pipe_wrapper=None, limit=None):
    sys.path.insert(0, os.path.join(CODE, "experiments"))
    import run_eval
    run_eval.OUT = os.path.join(WORK, "results")
    cases = run_eval.load_test_cases()[:limit]
    fn = run_eval.load_pipeline(run_eval.V3_PIPE, model_dir, use_rules=use_rules, offsets=True,
                                pipe_wrapper=pipe_wrapper)
    rows = run_eval.run(name, fn, cases)
    return rows


def save_json(obj, name):
    os.makedirs(os.path.join(WORK, "results"), exist_ok=True)
    with open(os.path.join(WORK, "results", name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
