"""
make_annotation_sheets.py — Spreadsheets for the two manual checks.

  * gold_check_{hi,ta}.xlsx   100 random UP 2.0 test sentences per language, one row per word
                              of each predicate instance, pre-filled with the silver (projected)
                              label. Annotators correct the "Corrected role" column.
  * error_analysis_{hi,ta,as}.xlsx
                              v3 QA cases that fail exact match (at most 100 per language),
                              to be tagged with an error type.

    python experiments/make_annotation_sheets.py      # writes paper_revision/annotation/
    python experiments/make_annotation_sheets.py --score   # silver-vs-corrected agreement
"""

import glob
import json
import os
import random
import sys

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "paper_revision", "annotation")
sys.path.insert(0, os.path.join(ROOT, "kaggle"))
sys.path.insert(0, HERE)

ROLES = ["O", "ARG0", "ARG1", "ARG2", "ARG3", "ARG4", "ARG5", "ARGA", "ARGM-TMP", "ARGM-LOC",
         "ARGM-MNR", "ARGM-CAU", "ARGM-PRP", "ARGM-DIR", "ARGM-EXT", "ARGM-NEG", "ARGM-MOD",
         "ARGM-DIS", "ARGM-ADV", "ARGM-PRD", "ARGM-GOL", "ARGM-COM", "ARGM-REC", "ARGM-LVB",
         "ARGM-ADJ", "ARGM-PRR", "ARGM-CXN", "C-ARG0", "C-ARG1", "R-ARG0", "R-ARG1", "R-ARGM-LOC",
         "R-ARGM-TMP"]
ERROR_TYPES = ["Wrong role", "Missed argument", "Extra words / too long", "Too short / head only",
               "Case-marker issue", "Dropped subject", "Wrong predicate", "Question mapped to wrong role",
               "Gold answer wrong", "Other"]
HEAD = Font(bold=True)
FILL = PatternFill("solid", fgColor="FFF2CC")
PRED = PatternFill("solid", fgColor="DDEBF7")


def lists_sheet(wb, name, values):
    ws = wb.create_sheet(name)
    for i, v in enumerate(values, 1):
        ws.cell(i, 1, v)
    ws.sheet_state = "hidden"
    return f"{name}!$A$1:$A${len(values)}"


def gold_check(lang, n=100, seed=0):
    import srl_common as C
    exs = C.load_up2(lang, "test")[0]
    sids = sorted({e["sid"] for e in exs})
    pick = set(random.Random(seed).sample(sids, min(n, len(sids))))
    wb = Workbook()
    ws = wb.active
    ws.title = "check"
    ref = lists_sheet(wb, "roles", ROLES)
    cols = ["Instance", "Sentence ID", "Word #", "Word", "Is predicate", "Silver role",
            "Corrected role", "Notes"]
    ws.append(cols)
    for c in ws[1]:
        c.font = HEAD
    dv = DataValidation(type="list", formula1=ref, allow_blank=False)
    ws.add_data_validation(dv)
    k = 0
    for e in exs:
        if e["sid"] not in pick:
            continue
        k += 1
        for i, w in enumerate(e["words"]):
            lab = e["labels"][i]
            silver = "V" if lab == "B-V" else lab[2:] if lab != "O" else "O"
            row = [k, e["sid"], i + 1, w, "yes" if i == e["pred"] else "", silver,
                   silver if silver != "V" else "V", ""]
            ws.append(row)
            r = ws.max_row
            if i == e["pred"]:
                for c in ws[r]:
                    c.fill = PRED
            else:
                dv.add(ws.cell(r, 7))
                ws.cell(r, 7).fill = FILL
        ws.append([])
    for col, w in zip("ABCDEFGH", (9, 22, 7, 24, 11, 13, 15, 40)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"gold_check_{lang}.xlsx")
    wb.save(path)
    print(path, "instances:", k, "sentences:", len(pick))


def error_analysis(lang, n=100, seed=0):
    import run_eval
    cases = run_eval.load_test_cases()
    with open(os.path.join(HERE, "results", "v3model_offsets.json"), encoding="utf-8") as f:
        rows = json.load(f)
    errs = [r for r in rows if r["lang"] == lang.upper() and r["em"] == 0]
    if len(errs) > n:
        errs = sorted(random.Random(seed).sample(errs, n), key=lambda r: r["id"])
    wb = Workbook()
    ws = wb.active
    ws.title = "errors"
    ref = lists_sheet(wb, "types", ERROR_TYPES)
    ws.append(["Case ID", "Role asked", "Passage", "Question", "Gold answer", "Model answer",
               "Lenient match", "Answer source", "Error type", "Second type (optional)", "Notes"])
    for c in ws[1]:
        c.font = HEAD
    dv = DataValidation(type="list", formula1=ref, allow_blank=True)
    ws.add_data_validation(dv)
    for r in errs:
        ws.append([r["id"], r["role"], cases[r["id"]][0], r["question"], r["gold"], r["pred"],
                   "yes" if r["lenient"] else "no", r["source"], "", "", ""])
        for col in (9, 10):
            dv.add(ws.cell(ws.max_row, col))
            ws.cell(ws.max_row, col).fill = FILL
    for col, w in zip("ABCDEFGHIJK", (8, 11, 45, 35, 22, 22, 9, 10, 26, 22, 35)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    path = os.path.join(OUT, f"error_analysis_{lang}.xlsx")
    wb.save(path)
    print(path, "errors:", len(errs))


def score():
    """Agreement of the silver labels with the corrected ones (argument F1, without V)."""
    for path in sorted(glob.glob(os.path.join(OUT, "gold_check_*.xlsx"))):
        ws = load_workbook(path)["check"]
        tp = fp = fn = changed = n = 0
        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row or row[0] is None or row[4] == "yes":
                continue
            s, g = (row[5] or "O"), (row[6] or "O")
            n += 1
            changed += s != g
            if s != "O" and s == g:
                tp += 1
            else:
                fp += s != "O"
                fn += g != "O"
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        print(f"{os.path.basename(path)}: words {n}, changed {changed}, silver vs corrected "
              f"P {p:.3f} R {r:.3f} F1 {2 * p * r / max(p + r, 1e-9):.3f}")


if __name__ == "__main__":
    if "--score" in sys.argv:
        score()
    else:
        for lang in ("hi", "ta"):
            gold_check(lang)
        for lang in ("hi", "ta", "as"):
            error_analysis(lang)
