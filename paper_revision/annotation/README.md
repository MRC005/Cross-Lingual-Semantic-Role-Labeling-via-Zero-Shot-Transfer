# Annotation guide

Two short manual checks for the paper. Both use Excel; pick values from the dropdowns in the yellow cells.

| File | Who | What | Time |
|---|---|---|---|
| `gold_check_ta.xlsx` | Tamil speaker | Check the role labels of 100 Tamil test sentences (146 verbs) | ~2 hours |
| `gold_check_hi.xlsx` | Hindi speaker | Same for 100 Hindi sentences (156 verbs); stop at instance 80 if short of time | ~2–3 hours |
| `error_analysis_ta.xlsx` | Tamil speaker | Tag 50 wrong QA answers with an error type | ~1 hour |
| `error_analysis_hi.xlsx` | Hindi speaker | Tag 54 wrong QA answers | ~1 hour |
| `error_analysis_as.xlsx` | Assamese speaker | Tag 88 wrong QA answers | ~2 hours |

## 1. Gold check (`gold_check_*.xlsx`)

Each block of rows is one verb (the blue row) in one sentence. Every other word has a **Silver role** that was copied automatically from English, so some are wrong. For each word, set **Corrected role** to the right label. It starts as a copy of the silver label, so you only change the wrong ones.

- **Label only the head word** of each argument, the way the silver data does. For *the old farmer in the village*, label *farmer*, not *the* or *old*. Postpositions and case suffixes stay attached to their word.
- For coordinated arguments (*X and Y*), label only the first conjunct; the others are **O**.
- Everything that is not an argument of the blue verb is **O**.
- Use the **Notes** column for anything unclear, for example a sentence that was split badly.

| Label | Meaning | Tamil example |
|---|---|---|
| ARG0 | Doer / agent | **ராமன்** பழம் வாங்கினான் |
| ARG1 | Thing affected / theme | ராமன் **பழம்** வாங்கினான் |
| ARG2 | Recipient, instrument, attribute, end state | அவன் **அவளுக்கு** புத்தகம் கொடுத்தான் |
| ARGM-TMP | Time | **நேற்று** வந்தான் |
| ARGM-LOC | Place | **கடையில்** வாங்கினான் |
| ARGM-MNR | Manner | **வேகமாக** ஓடினான் |
| ARGM-CAU | Cause | **மழையால்** நின்றது |
| ARGM-PRP | Purpose | **படிப்பதற்காக** வந்தான் |
| ARGM-NEG | Negation | — |
| ARGM-MOD | Modal (can, must…) | — |
| ARGM-DIS | Discourse marker (but, also, so…) | **மேலும்** … |
| ARGM-ADV | Other adverbial | — |
| ARGM-DIR / EXT | Direction / extent | — |

When two of you check the same file, work separately and don't discuss until both are done; the disagreements give the agreement score for the paper.

## 2. Error analysis (`error_analysis_*.xlsx`)

Each row is a QA case where the system's answer was not exactly right. Read the passage, question, gold answer and model answer, and pick the **Error type** that explains it best (optionally a second one).

| Error type | When to use it |
|---|---|
| Wrong role | Picked a real argument, but the wrong one (e.g. the doer instead of the object) |
| Missed argument | The answer should have been found but nothing / "Not found" came back |
| Extra words / too long | Correct words plus extra ones |
| Too short / head only | Only part of the answer, e.g. *night* for *last night* |
| Case-marker issue | The error is about a suffix or postposition (-ஐ, -இல், -ஆல், -ৰ, -ক…) |
| Dropped subject | The answer is implied, not written in the passage |
| Wrong predicate | The answer belongs to a different verb |
| Question mapped to wrong role | The question word was misread (e.g. a "who" question asking for the object) |
| Gold answer wrong | The gold answer itself is wrong or questionable |
| Other | None of the above (explain in Notes) |

## Scoring the sheets

After the sheets are filled in and saved in this folder, run:

```bash
python experiments/make_annotation_sheets.py --score
```

to compute the agreement and error counts reported in the paper.
