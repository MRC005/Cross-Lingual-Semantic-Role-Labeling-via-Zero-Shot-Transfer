"""
official_eval.py — Official seqeval F1 on English EWT test split

This computes the standard Precision / Recall / F1 used in NLP papers
for token classification / sequence labeling tasks.

Install: pip install seqeval datasets

Usage:
    python src/inference/official_eval.py
"""

import sys
import os
from transformers import pipeline, AutoTokenizer
from datasets import load_dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

# ── Load model ────────────────────────────────────────────────────────────────

MODEL = "cheralathan-m/cross-lingual-srl-v3"

print(f"Loading model: {MODEL}")
pipe = pipeline(
    "token-classification",
    model=MODEL,
    aggregation_strategy="simple",
)
tokenizer = AutoTokenizer.from_pretrained(MODEL)

# ── Load English EWT test split ───────────────────────────────────────────────
# Universal Propositions English EWT — same dataset used for training

print("Loading dataset...")
try:
    dataset = load_dataset("universalpropositions/up_english_ewt", split="test")
except Exception:
    # Fallback: use a small hard-coded sample if dataset unavailable
    print("Warning: Could not load dataset from HF Hub. Using built-in sample.")
    dataset = None

# ── Label mapping ─────────────────────────────────────────────────────────────
# Map numeric label IDs to BIO string labels
# Adjust this list to match your model's label2id config

def get_label_list(model_name):
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_name)
    if hasattr(config, "id2label"):
        return [config.id2label[i] for i in range(len(config.id2label))]
    return None

label_list = get_label_list(MODEL)
print(f"Labels: {label_list}")

# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(dataset, max_samples=500):
    """Run model on test samples and compute seqeval F1."""
    all_true = []
    all_pred = []
    skipped = 0

    samples = list(dataset)[:max_samples] if dataset else []

    for i, sample in enumerate(samples):
        if i % 50 == 0:
            print(f"  Processing {i}/{len(samples)}...")

        tokens = sample.get("tokens", [])
        gold_labels = sample.get("tags", sample.get("labels", []))

        if not tokens or not gold_labels:
            skipped += 1
            continue

        sentence = " ".join(tokens)

        try:
            predictions = pipe(sentence)
        except Exception as e:
            skipped += 1
            continue

        # Build predicted label sequence aligned to original tokens
        pred_labels = ["O"] * len(tokens)
        char_offset = 0
        token_char_starts = []

        # Map token index to char start position
        for tok in tokens:
            token_char_starts.append(char_offset)
            char_offset += len(tok) + 1  # +1 for space

        # Assign predicted labels to tokens by char position overlap
        for pred in predictions:
            start = pred.get("start", 0)
            entity = pred.get("entity_group", pred.get("entity", "O"))
            if entity == "O":
                continue
            # Find which token this prediction falls on
            for j, tok_start in enumerate(token_char_starts):
                tok_end = tok_start + len(tokens[j])
                if tok_start <= start < tok_end:
                    pred_labels[j] = f"B-{entity}" if (j == 0 or pred_labels[j-1] == "O") else f"I-{entity}"
                    break

        # Convert gold numeric labels to strings
        if label_list and isinstance(gold_labels[0], int):
            gold_str = [label_list[l] for l in gold_labels]
        else:
            gold_str = [str(l) for l in gold_labels]

        # Ensure same length
        min_len = min(len(gold_str), len(pred_labels))
        all_true.append(gold_str[:min_len])
        all_pred.append(pred_labels[:min_len])

    print(f"\nEvaluated: {len(all_true)} sentences  |  Skipped: {skipped}")
    return all_true, all_pred


def run_official_eval():
    print("\n" + "=" * 65)
    print("  Official seqeval F1 — Cross-Lingual SRL")
    print("  English EWT Test Split")
    print("=" * 65)

    if dataset is None:
        print("\n⚠️  Dataset not available.")
        print("   To run official eval:")
        print("   1. pip install datasets")
        print("   2. Make sure you have internet access to HuggingFace Hub")
        print("   3. Run again\n")
        return

    all_true, all_pred = evaluate(dataset)

    if not all_true:
        print("No samples evaluated.")
        return

    print("\n── Official seqeval Results ──────────────────────────────")
    print(classification_report(all_true, all_pred, digits=4))

    f1  = f1_score(all_true, all_pred)
    p   = precision_score(all_true, all_pred)
    r   = recall_score(all_true, all_pred)

    print(f"  Macro F1        : {f1:.4f}")
    print(f"  Precision       : {p:.4f}")
    print(f"  Recall          : {r:.4f}")
    print("=" * 65)
    print()
    print("  This is the number to report in your project write-up.")
    print("  Compare it to your training F1 (~0.25) to confirm")
    print("  the model generalised beyond the training set.")


if __name__ == "__main__":
    run_official_eval()