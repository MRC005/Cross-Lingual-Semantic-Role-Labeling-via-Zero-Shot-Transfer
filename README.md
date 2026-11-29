# BhashaSRL: Zero-Shot and Few-Shot Cross-Lingual Semantic Role Labeling for Hindi, Tamil and Assamese

Code, evaluation data and annotations for the paper *English supervision with minimal target-language data transfers semantic role labeling to Hindi and Tamil and role-targeted question answering to Assamese* (Machum Roy Choudhury, Cheralathan M, Rajeshkannan Regunathan).

BhashaSRL fine-tunes XLM-RoBERTa-base on English PropBank data (Universal Propositions English EWT). It then studies how far the model transfers to Hindi, Tamil and Assamese, with Chinese as a non-Indic control. The evaluation has two levels:

1. **Argument F1 on natural text:** the Universal Proposition Bank 2.0 test sets for Hindi, Tamil and Chinese. For Hindi and Tamil there are also author-corrected test labels.
2. **A role-targeted QA benchmark:** 1,000 cases, 200 per language for English, Hindi, Tamil, Assamese and Chinese.

> The earlier mBERT prototype described in previous versions of this README is the `mBERT-ZS` baseline in the paper.

## Models

| Name in the paper | Description | Checkpoint |
|---|---|---|
| mBERT-ZS | mBERT, English only, collapsed ARGM labels | [`MRC005/cross-lingual-srl`](https://huggingface.co/MRC005/cross-lingual-srl) |
| BhashaSRL-ZS | XLM-R-base, English only (first predicate), 43 labels | [`cheralathan-m/cross-lingual-srl-v2`](https://huggingface.co/cheralathan-m/cross-lingual-srl-v2) |
| BhashaSRL-FS | BhashaSRL-ZS + 40 Tamil/Assamese sentences, 85 labels | [`cheralathan-m/cross-lingual-srl-v3`](https://huggingface.co/cheralathan-m/cross-lingual-srl-v3) |
| BhashaSRL-PM, -Joint, -Joint+EN, control | predicate-marked and UP 2.0-adapted models | trained by the Kaggle scripts below (`kaggle/k1`, `k2`, `k4`, `k5`) |

## Repository layout

| Path | Contents |
|---|---|
| `src/inference/Eval.py` | The 1,000-case QA evaluation set (`TEST_CASES`) |
| `src/inference/demo_few_shot.py`, `demo_v2_roberta.py` | QA pipeline: sentence selection, SRL tagging, question-to-role mapping, fallbacks |
| `src/inference/span_utils.py` | Offset-based span reconstruction (the span-reconstruction algorithm in the paper) |
| `src/train/`, `src/preprocess/` | Training and data preparation for the English models |
| `experiments/` | Evaluation, statistics and figure scripts; results in `experiments/results/` |
| `kaggle/` | GPU experiments (UP 2.0, few-shot learning curve, joint training, baselines) |
| `paper_revision/annotation/` | Gold check of UP 2.0 test labels and error-analysis sheets, with the annotation guide |

## Reproducing the results

```bash
pip install -r requirements.txt
```

| Paper | Command |
|---|---|
| QA benchmark results (overall, per-language, per-role and ablation tables) | `python experiments/run_eval.py`, then `python experiments/analyze.py` |
| Passage-clustered significance tests (QA comparisons) | `python experiments/cluster_tests.py` |
| UP 2.0 argument F1 and learning curve (zero-shot and learning-curve tables) | `python kaggle/launch.py push`, then `python kaggle/launch.py fetch` and `python experiments/analyze_kaggle.py` |
| Bootstrap CIs for argument F1 | `python experiments/bootstrap_up2.py` |
| Corrected-label re-scoring (manually corrected Hindi and Tamil labels) | `python experiments/rescore_gold_check.py` |
| Gold-check agreement with projected labels | `python experiments/make_annotation_sheets.py --score` |
| Figures | `python experiments/make_figures.py` |

The Kaggle scripts need a Kaggle API token in `~/.kaggle/`. All UP 2.0 models use seeds 13, 42 and 87. The QA numbers use the seed-42 runs.

## Data

- **Universal Propositions English EWT:** https://github.com/UniversalPropositions/UP_English-EWT
- **Universal Proposition Bank 2.0** (Hindi HDTB, Tamil TTB, Chinese GSD): https://github.com/UniversalPropositions, merged with the word forms of UD 2.9. Each dataset keeps its original licence.
- **QA evaluation set:** `src/inference/Eval.py`.
- **Corrected UP 2.0 test labels:** `paper_revision/annotation/gold_check_{hi,ta}.xlsx`. This is a random sample of 100 test sentences per language.
