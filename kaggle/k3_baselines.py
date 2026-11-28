"""
Kaggle kernel 3 (GPU): external baselines on the 1000-case QA set.

  * translate-test: NLLB-200 (distilled 600M) translates passage and question
    into English, the English v2 system answers, and the answer is translated
    back into the source language.
  * zero-shot LLM: Qwen2.5-Instruct (7B when two GPUs are available, else 3B)
    is asked to copy the answer span from the passage.
"""

import glob
import os
import shutil
import subprocess
import sys

import torch

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "accelerate"],
               check=False)

SRC = os.path.dirname(glob.glob("/kaggle/input/**/srl_common.py", recursive=True)[0])
CODE = "/kaggle/working/code"
for sub in ("experiments", "src/inference"):
    os.makedirs(os.path.join(CODE, sub), exist_ok=True)
for name in os.listdir(SRC):
    dst = {"srl_common.py": "", "run_eval.py": "experiments"}.get(name, "src/inference")
    shutil.copy(os.path.join(SRC, name), os.path.join(CODE, dst, name))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))
import run_eval  # noqa: E402
import srl_common as C  # noqa: E402
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

run_eval.OUT = os.path.join(C.WORK, "results")
cases = run_eval.load_test_cases()
# Parts to run. The translate-test predictions from the first run are kept in the repository
# (experiments/results/baseline_translate_test.json), so the re-run only needs the LLM.
PARTS = ("llm",)
NLLB_CODE = {"EN": "eng_Latn", "HI": "hin_Deva", "TA": "tam_Taml", "AS": "asm_Beng",
             "ZH": "zho_Hans"}

# ── Translate-test ────────────────────────────────────────────────────────────
if "translate" in PARTS:
    mt_name = "facebook/nllb-200-distilled-600M"
    mt_tok = AutoTokenizer.from_pretrained(mt_name)
    mt = AutoModelForSeq2SeqLM.from_pretrained(mt_name, torch_dtype=torch.float16).cuda().eval()


    @torch.no_grad()
    def translate(texts, src, tgt):
        if src == tgt:
            return list(texts)
        out = []
        mt_tok.src_lang = src
        for i in range(0, len(texts), 32):
            enc = mt_tok(texts[i:i + 32], return_tensors="pt", padding=True).to("cuda")
            gen = mt.generate(**enc, forced_bos_token_id=mt_tok.convert_tokens_to_ids(tgt),
                              max_new_tokens=64, num_beams=4)
            out += mt_tok.batch_decode(gen, skip_special_tokens=True)
        return out


    en_system = run_eval.load_pipeline(run_eval.V3_PIPE, C.V2, offsets=True)
    rows = []
    for lang in ("EN", "HI", "TA", "AS", "ZH"):
        idx = [i for i, c in enumerate(cases) if c[3] == lang]
        paras = translate([cases[i][0] for i in idx], NLLB_CODE[lang], "eng_Latn")
        qs = translate([cases[i][1] for i in idx], NLLB_CODE[lang], "eng_Latn")
        ans_en = [en_system(p, q)[0] for p, q in zip(paras, qs)]
        keep = [a if a.strip() and a != "Not found" else "" for a in ans_en]
        back = translate([a or "-" for a in keep], "eng_Latn", NLLB_CODE[lang])
        for j, i in enumerate(idx):
            para, q, gold, l, role = cases[i]
            pred = back[j] if keep[j] else ""
            rows.append({"id": i, "lang": l, "role": role, "question": q, "gold": gold,
                         "pred": pred, "source": "translate", "para_en": paras[j], "q_en": qs[j],
                         "ans_en": ans_en[j], **run_eval.score(pred, gold, l)})
    rows.sort(key=lambda r: r["id"])
    C.save_json(rows, "baseline_translate_test.json")
    del mt
    torch.cuda.empty_cache()

# ── Zero-shot LLM ─────────────────────────────────────────────────────────────
big = torch.cuda.device_count() >= 2
llm_name = "Qwen/Qwen2.5-7B-Instruct" if big else "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(llm_name)
llm = AutoModelForCausalLM.from_pretrained(llm_name, torch_dtype=torch.float16,
                                           device_map="auto").eval()
SYSTEM = ("You extract answers. Reply with the shortest span copied exactly from the passage "
          "that answers the question, in the passage's language. Reply with the span only.")


@torch.no_grad()
def ask(passage, question):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Passage: {passage}\nQuestion: {question}\nAnswer:"}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(prompt, return_tensors="pt").to(llm.device)
    out = llm.generate(**enc, max_new_tokens=24, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:],
                      skip_special_tokens=True).strip().split("\n")[0]


rows = []
for i, (para, q, gold, lang, role) in enumerate(cases):
    pred = ask(para, q)
    rows.append({"id": i, "lang": lang, "role": role, "question": q, "gold": gold, "pred": pred,
                 "source": llm_name, **run_eval.score(pred, gold, lang)})
C.save_json(rows, "baseline_llm.json")
print("done", llm_name, flush=True)
