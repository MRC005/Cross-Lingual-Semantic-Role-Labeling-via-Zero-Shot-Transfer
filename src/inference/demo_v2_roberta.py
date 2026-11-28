from transformers import pipeline, AutoModelForTokenClassification, AutoTokenizer
import re

# ─────────────────────────────────────────────
#  Load v3 model
# ─────────────────────────────────────────────
model_name = "cheralathan-m/cross-lingual-srl-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)

pipe = pipeline(
    "token-classification",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)

# ─────────────────────────────────────────────
#  Question → Role mapping
#  CRITICAL ORDER: multi-word / specific phrases
#  must be checked BEFORE short single words,
#  and ARG2 before ARG0 so "to whom" never
#  matches "who" first.
# ─────────────────────────────────────────────
QUESTION_MAP = {

    # ── ARG2: indirect object / recipient ─────
    # Must come before ARG0 so "to whom / किसे /
    # காக் / কাক" don't fall through to ARG0.
    "ARG2": [
        # English  — multi-word first
        "to whom", "for whom",
        # Hindi
        "किसे", "किसको", "किसके लिए",
        # Tamil
        "யாருக்கு", "எதற்கு", "யாரிடம்",
        # Assamese
        "কাক", "কাৰ",
        # Chinese
        "给谁", "向谁", "为谁",
    ],

    # ── ARGM-PRP: purpose clause ───────────────
    # Must come before ARGM-CAU so "किस लिए"
    # doesn't match generic "why" handlers.
    "ARGM-PRP": [
        # English
        "what for", "in order to",
        # Hindi
        "किसलिए", "किस लिए",
        # Tamil
        "எதற்காக",
        # Assamese
        "কিহেতু",
        # Chinese
        "为了什么",
    ],

    # ── ARG0: agent / subject ─────────────────
    "ARG0": [
        # English
        "who",
        # Hindi
        "किसने", "कौन",
        # Tamil
        "யார்",
        # Assamese
        "কোনে",
        # Chinese
        "谁",
    ],

    # ── ARG1: patient / direct object ─────────
    "ARG1": [
        # English
        "what",
        # Hindi
        "क्या",
        # Tamil
        "என்ன", "எதை",
        # Assamese
        "কি",
        # Chinese
        "什么",
    ],

    # ── ARGM-LOC: location ────────────────────
    "ARGM-LOC": [
        # English
        "where",
        # Hindi
        "कहाँ", "कहां",
        # Tamil
        "எங்கே", "எங்கு",
        # Assamese
        "ক'ত", "কত",
        # Chinese
        "哪里", "在哪",
    ],

    # ── ARGM-TMP: time ────────────────────────
    "ARGM-TMP": [
        # English
        "when",
        # Hindi
        "कब",
        # Tamil
        "எப்போது",
        # Assamese
        "কেতিয়া",
        # Chinese
        "什么时候", "何时",
    ],

    # ── ARGM-MNR: manner ─────────────────────
    "ARGM-MNR": [
        # English
        "how",
        # Hindi
        "कैसे", "कैसा",
        # Tamil
        "எப்படி",
        # Assamese
        "কেনেকৈ",
        # Chinese
        "怎么", "如何",
    ],

    # ── ARGM-CAU: cause ───────────────────────
    "ARGM-CAU": [
        # English
        "why",
        # Hindi
        "क्यों",
        # Tamil
        "ஏன்",
        # Assamese
        "কিয়",
        # Chinese
        "为什么",
    ],
}

# Explicit check order — longer/specific roles first,
# then generic single-word roles last.
_ROLE_CHECK_ORDER = [
    "ARG2",
    "ARGM-PRP",
    "ARGM-LOC",
    "ARGM-TMP",
    "ARGM-MNR",
    "ARGM-CAU",
    "ARG0",
    "ARG1",
]


def detect_question_type(question: str) -> str:
    """
    Map a question string to its PropBank role.
    Checks multi-word / specific phrases before short ones
    so e.g. "to whom" never accidentally matches "who" → ARG0.
    """
    q_lower = question.lower()
    for role in _ROLE_CHECK_ORDER:
        for keyword in QUESTION_MAP[role]:
            if keyword in q_lower:
                return role
    return "ARG1"   # safe default


# ─────────────────────────────────────────────
#  Sentence selection
# ─────────────────────────────────────────────

def extract_verb_keywords(question: str) -> list:
    """Content words from the question (skip WH-words, auxiliaries, pronouns)."""
    skip = {
        # English function words
        'who', 'what', 'where', 'when', 'why', 'how', 'which',
        'did', 'do', 'does', 'is', 'are', 'was', 'were',
        'has', 'have', 'had', 'will', 'would', 'can', 'could',
        'should', 'may', 'might', 'to', 'for', 'whom',
        'the', 'a', 'an', 'he', 'she', 'they', 'it',
        'his', 'her', 'their', 'him', 'them', 'i', 'we', 'you',
        # Tamil WH-words
        'யார்', 'என்ன', 'எங்கே', 'எப்போது', 'ஏன்', 'எப்படி',
        'எதை', 'யாருக்கு', 'எதற்காக',
        # Hindi WH-words
        'कौन', 'क्या', 'कहाँ', 'कब', 'क्यों', 'कैसे',
        'किसने', 'किसे', 'किसको', 'किसके', 'किसलिए',
        # Assamese WH-words
        'কোনে', 'কি', "ক'ত", 'কেতিয়া', 'কিয়', 'কাক', 'কেনেকৈ',
        # Chinese WH-words
        '谁', '什么', '哪里', '什么时候', '为什么', '怎么',
    }
    return [w.lower() for w in question.split()
            if w.lower() not in skip and len(w) > 1]


def select_best_sentence(paragraph: str, question: str) -> str:
    sentences = re.split(r'(?<=[.।。!?])\s+', paragraph)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) <= 1:
        return paragraph

    verb_keywords = extract_verb_keywords(question)
    q_words = set(question.lower().split())

    best_sentence, best_score = sentences[0], -1

    for sentence in sentences:
        s_lower = sentence.lower()
        s_words = set(s_lower.split())

        kw_score   = sum(1 for kw in verb_keywords if kw in s_lower)
        word_score = len(q_words & s_words)
        char_score = len(set(question) & set(sentence)) / max(len(set(question)), 1)
        ne_score   = sum(1 for w in question.split()
                         if w and w[0].isupper() and len(w) > 1 and w in sentence)

        score = 4 * kw_score + 2 * ne_score + word_score + char_score
        if score > best_score:
            best_score = score
            best_sentence = sentence

    return best_sentence


# ─────────────────────────────────────────────
#  SRL inference + token merging
# ─────────────────────────────────────────────

def run_srl(sentence: str) -> list:
    results = pipe(sentence)
    merged = []
    for token in results:
        word  = token['word'].strip()
        # Strip SentencePiece ▁ prefix marker (fixes Indic fragmentation)
        if word.startswith('▁'):
            word = word[1:]
        label = token['entity_group']
        score = token['score']

        if not word:
            continue

        if merged and merged[-1]['entity_group'] == label:
            prev = merged[-1]['word']
            if any(ord(c) > 0x2E80 for c in prev):     # CJK — no space
                merged[-1]['word'] += word
            elif any(ord(c) > 0x0900 for c in prev):    # Indic — no space
                merged[-1]['word'] += word
            elif word and not word[0].isalpha():         # punctuation fragment
                merged[-1]['word'] += word
            else:
                merged[-1]['word'] += ' ' + word
        else:
            merged.append({'word': word, 'entity_group': label, 'score': score})
    return merged


# ─────────────────────────────────────────────
#  Continuous tense rewriter
# ─────────────────────────────────────────────

CONTINUOUS_MAP = {
    'playing':   'played',   'running':    'ran',
    'eating':    'ate',      'going':      'went',
    'coming':    'came',     'reading':    'read',
    'writing':   'wrote',    'singing':    'sang',
    'dancing':   'danced',   'working':    'worked',
    'studying':  'studied',  'teaching':   'taught',
    'helping':   'helped',   'giving':     'gave',
    'taking':    'took',     'making':     'made',
    'doing':     'did',      'saying':     'said',
    'seeing':    'saw',      'looking':    'looked',
    'walking':   'walked',   'talking':    'talked',
    'sitting':   'sat',      'standing':   'stood',
    'buying':    'bought',   'selling':    'sold',
    'building':  'built',    'kicking':    'kicked',
    'throwing':  'threw',    'catching':   'caught',
    'donating':  'donated',  'finishing':  'finished',
    'cooking':   'cooked',   'cleaning':   'cleaned',
    'meeting':   'met',      'attending':  'attended',
    'driving':   'drove',    'flying':     'flew',
    'swimming':  'swam',     'fighting':   'fought',
    'drinking':  'drank',    'speaking':   'spoke',
    'drawing':   'drew',     'sleeping':   'slept',
}


def rewrite_continuous(sentence: str) -> str:
    words = sentence.split()
    result = []
    i = 0
    while i < len(words):
        if (words[i].lower() in ('is', 'are', 'was', 'were')
                and i + 1 < len(words)):
            nxt = words[i + 1].lower()
            if nxt in CONTINUOUS_MAP:
                result.append(CONTINUOUS_MAP[nxt])
                i += 2
                continue
            elif nxt.endswith('ing') and len(nxt) > 4:
                result.append(nxt[:-3] + 'ed')
                i += 2
                continue
        result.append(words[i])
        i += 1
    return ' '.join(result)


# ─────────────────────────────────────────────
#  Shared word-sets for heuristic fallback
# ─────────────────────────────────────────────

_STOP_WORDS = {
    'is', 'are', 'was', 'were', 'has', 'have', 'had',
    'do', 'does', 'did', 'will', 'would', 'can', 'could',
    'the', 'a', 'an',
}

_LOC_PREPS = {
    'in', 'on', 'at', 'near', 'inside', 'outside',
    'under', 'over', 'behind', 'beside', 'into', 'to', 'from',
    'above', 'below', 'across', 'along', 'around', 'through',
}

_TIME_WORDS = {
    # English
    'yesterday', 'today', 'tomorrow', 'now', 'soon',
    'morning', 'evening', 'night', 'afternoon', 'later',
    'midnight', 'noon', 'dawn', 'dusk', 'recently', 'ago',
    'january', 'february', 'march', 'april', 'may', 'june',
    'july', 'august', 'september', 'october', 'november', 'december',
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday',
    'saturday', 'sunday',
    # Hindi
    'कल', 'आज', 'सुबह', 'शाम', 'रात', 'दोपहर',
    'परसों', 'सोमवार', 'जनवरी',
    # Tamil
    'நேற்று', 'இன்று', 'நாளை', 'காலை', 'மாலை',
    'இரவு', 'நண்பகல்', 'ஜனவரி',
    # Assamese
    'কালি', 'আজি', 'পুৱা', 'আবেলি', 'ৰাতি',
    # Chinese
    '昨天', '今天', '明天', '早上', '晚上', '中午',
}

# Extended cause markers — covers all 5 languages
_CAUSE_MARKERS = {
    # English
    'because', 'since', 'as', 'therefore', 'hence', 'due',
    # Hindi
    'क्योंकि', 'इसलिए', 'कारण', 'वजह',
    # Tamil
    'ஏனெனில்', 'காரணமாக', 'பொருட்டு', 'நிமித்தம்',
    # Assamese
    'কাৰণ', 'বাবে', 'হেতু',
    # Chinese
    '因为', '由于', '所以', '因此',
}

# Purpose / infinitive markers — covers all 5 languages
_PURPOSE_MARKERS = {
    # English
    'to', 'in order to', 'so as to',
    # Hindi
    'के लिए', 'ताकि',
    # Tamil
    'க்காக', 'என்பதற்காக', 'வேண்டும்',
    # Assamese
    'বাবে', 'কৰিবলৈ',
    # Chinese
    '为了', '以便',
}

# Recipient / dative prepositions
_RECIP_PREPS = {'to', 'for'}


# ─────────────────────────────────────────────
#  Heuristic positional fallback
#  (used when SRL returns no tokens for target)
# ─────────────────────────────────────────────

def _find_verb_idx(words: list) -> int | None:
    """Return index of first main verb (skips auxiliaries at position 0)."""
    for i, w in enumerate(words):
        wl = w.lower().rstrip('.,;:')
        if wl in ('is', 'are', 'was', 'were') and i + 1 < len(words):
            return i
        if (wl in CONTINUOUS_MAP
                or (wl.endswith('ed') and len(wl) > 3)
                or (wl.endswith('s')  and len(wl) > 3)):
            if i > 0:
                return i
    return None


def extract_answer_heuristic(sentence: str, target: str) -> str:
    words = sentence.split()
    verb_idx = _find_verb_idx(words)

    # ── ARG0: agent — words before the verb ──────────────────────
    if target == "ARG0":
        if verb_idx is not None:
            candidates = [w.rstrip('.,;:') for w in words[:verb_idx]
                          if w.lower().rstrip('.,;:') not in _STOP_WORDS]
        else:
            candidates = [words[0].rstrip('.,;:')] if words else []
        return ' '.join(candidates) if candidates else "Not found"

    # ── ARG1: patient — words after verb, before prep/cause ──────
    if target == "ARG1":
        if verb_idx is not None:
            after = words[verb_idx + 1:]
            candidates = []
            for w in after:
                wl = w.lower().rstrip('.,;:')
                if wl in _LOC_PREPS or wl in _CAUSE_MARKERS:
                    break
                if wl not in _STOP_WORDS:
                    candidates.append(w.rstrip('.,;:'))
            return ' '.join(candidates) if candidates else "Not found"
        return "Not found"

    # ── ARG2: recipient — "to/for + NP" phrase ───────────────────
    if target == "ARG2":
        for i, w in enumerate(words):
            wl = w.lower().rstrip('.,;:')
            if wl in _RECIP_PREPS and i + 1 < len(words):
                rec_words = []
                for x in words[i + 1:]:
                    xl = x.lower().rstrip('.,;:')
                    if xl in _LOC_PREPS or xl in _CAUSE_MARKERS:
                        break
                    if xl not in _STOP_WORDS:
                        rec_words.append(x.rstrip('.,;:'))
                if rec_words:
                    return ' '.join(rec_words)
        return "Not found"

    # ── ARGM-LOC: location — phrase after locative preposition ───
    if target == "ARGM-LOC":
        for i, w in enumerate(words):
            wl = w.lower().rstrip('.,;:')
            if wl in _LOC_PREPS and i + 1 < len(words):
                loc_words = []
                for x in words[i + 1:]:
                    xl = x.lower().rstrip('.,;:')
                    if xl in _LOC_PREPS or xl in _TIME_WORDS or xl in _CAUSE_MARKERS:
                        break
                    if xl not in _STOP_WORDS:
                        loc_words.append(x.rstrip('.,;:'))
                if loc_words:
                    return ' '.join(loc_words)
        return "Not found"

    # ── ARGM-TMP: time — known time words ────────────────────────
    if target == "ARGM-TMP":
        for w in words:
            if w.lower().rstrip('.,;:') in _TIME_WORDS or w in _TIME_WORDS:
                return w.rstrip('.,;:')
        # Fallback: look for a year (4-digit number)
        for w in words:
            if re.fullmatch(r'\d{4}', w.rstrip('.,;:')):
                return w.rstrip('.,;:')
        return "Not found"

    # ── ARGM-MNR: manner — "by/with/using + NP" ─────────────────
    if target == "ARGM-MNR":
        manner_preps = {'by', 'with', 'using', 'via', 'through'}
        for i, w in enumerate(words):
            wl = w.lower().rstrip('.,;:')
            if wl in manner_preps and i + 1 < len(words):
                manner_words = []
                for x in words[i + 1:]:
                    xl = x.lower().rstrip('.,;:')
                    if xl in _LOC_PREPS or xl in _CAUSE_MARKERS:
                        break
                    if xl not in _STOP_WORDS:
                        manner_words.append(x.rstrip('.,;:'))
                if manner_words:
                    return ' '.join(manner_words)
        return "Not found"

    # ── ARGM-CAU: cause — clause after cause marker ──────────────
    if target == "ARGM-CAU":
        for i, w in enumerate(words):
            wl = w.lower().rstrip('.,;:')
            if wl in _CAUSE_MARKERS and i + 1 < len(words):
                cause_words = [x.rstrip('.,;:') for x in words[i + 1:]]
                return ' '.join(cause_words) if cause_words else "Not found"
        return "Not found"

    # ── ARGM-PRP: purpose — infinitive / purpose marker ──────────
    if target == "ARGM-PRP":
        # Check multi-word markers first
        sentence_lower = sentence.lower()
        for marker in ('in order to', 'so as to', 'के लिए', '为了', 'বাবে'):
            idx = sentence_lower.find(marker)
            if idx != -1:
                after = sentence[idx + len(marker):].strip()
                purp_words = [x.rstrip('.,;:') for x in after.split()
                              if x.lower().rstrip('.,;:') not in _STOP_WORDS]
                return ' '.join(purp_words) if purp_words else "Not found"
        # Single-word purpose prepositions
        for i, w in enumerate(words):
            wl = w.lower().rstrip('.,;:')
            if wl in _PURPOSE_MARKERS and i + 1 < len(words):
                purp_words = []
                for x in words[i + 1:]:
                    xl = x.lower().rstrip('.,;:')
                    if xl in _LOC_PREPS or xl in _CAUSE_MARKERS:
                        break
                    if xl not in _STOP_WORDS:
                        purp_words.append(x.rstrip('.,;:'))
                if purp_words:
                    return ' '.join(purp_words)
        return "Not found"

    return "Not found"


# ─────────────────────────────────────────────
#  Postprocessing
# ─────────────────────────────────────────────

_ASSAMESE_MARKERS   = ['এ', 'ক', 'ৰ', 'লৈ', 'ত']
_TAMIL_PARTICLES    = ['ஐ', 'இல்', 'உக்கு', 'ஆல்']
_HINDI_POSTPOSITIONS = ['ने', 'को', 'का', 'की', 'के', 'में', 'पर', 'से']
_CHINESE_PARTICLES  = ['了', '的', '地', '得']

_ALL_MARKERS = (
    _ASSAMESE_MARKERS
    + _TAMIL_PARTICLES
    + _HINDI_POSTPOSITIONS
    + _CHINESE_PARTICLES
)


def postprocess_answer(answer: str, question: str) -> str:
    # Attached case markers are part of the answer span and are kept (see demo_few_shot.py).
    return ' '.join(answer.split()).strip()


# ─────────────────────────────────────────────
#  Main answer function
# ─────────────────────────────────────────────

def answer_question(paragraph: str, question: str) -> str:
    sentence = select_best_sentence(paragraph, question)
    target   = detect_question_type(question)

    # ── Attempt 1: direct SRL inference ──────────────────────────
    merged = run_srl(sentence)
    answer_tokens = [t['word'] for t in merged if target in t['entity_group']]

    # ── Attempt 2: rewrite continuous tense, retry SRL ───────────
    if not answer_tokens:
        rewritten = rewrite_continuous(sentence)
        if rewritten != sentence:
            merged2 = run_srl(rewritten)
            answer_tokens = [t['word'] for t in merged2
                             if target in t['entity_group']]

    # ── Attempt 3: heuristic positional fallback ─────────────────
    if not answer_tokens:
        answer = extract_answer_heuristic(sentence, target)
    else:
        # Join: CJK → no space; others → space
        if any(ord(c) > 0x2E80 for c in answer_tokens[0]):
            raw_answer = ''.join(answer_tokens)
        else:
            raw_answer = ' '.join(answer_tokens)
        answer = postprocess_answer(raw_answer, question)

    print(f"\n📝 Paragraph : {paragraph}")
    if sentence != paragraph:
        print(f"🔎 Sentence  : {sentence}")
    print(f"❓ Question  : {question}")
    print(f"✅ Answer    : {answer}")
    print(f"🔍 Role Used : {target}")
    print()
    return answer


# ─────────────────────────────────────────────
#  Interactive demo
# ─────────────────────────────────────────────

def interactive_demo():
    print("=" * 60)
    print("  Cross-Lingual SRL Question Answering")
    print("  Paragraph and Question can be in ANY language")
    print("  Type 'next' to change paragraph, 'quit' to exit")
    print("=" * 60)

    while True:
        paragraph = input("\n📄 Enter paragraph : ").strip()
        if paragraph.lower() == "quit":
            break

        print("  (Ask as many questions as you want about this paragraph)")
        print("  (Type 'next' for new paragraph, 'quit' to exit)\n")

        while True:
            question = input("❓ Enter question  : ").strip()
            if question.lower() == "quit":
                return
            if question.lower() == "next":
                break
            answer_question(paragraph, question)
            print("-" * 60)


# ─────────────────────────────────────────────
#  Built-in smoke tests
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=== CROSS-LINGUAL SRL DEMO (v3 — fixed ARG2 / CAU / PRP) ===\n")

    # ── Basic ARG0 / ARG1 / LOC across all 5 languages ───────────
    para1 = "Ram is playing football in the park"
    answer_question(para1, "Who is playing?")
    answer_question(para1, "किसने खेला?")
    answer_question(para1, "யார் விளையாடுகிறான்?")
    answer_question(para1, "কোনে খেলিছে?")
    answer_question(para1, "谁在踢球?")
    answer_question(para1, "What is Ram playing?")
    answer_question(para1, "क्या खेल रहा है?")
    answer_question(para1, "என்ன விளையாடுகிறான்?")
    answer_question(para1, "Where is Ram playing?")
    answer_question(para1, "कहाँ खेल रहा है?")
    answer_question(para1, "எங்கே விளையாடுகிறான்?")
    answer_question(para1, "ক'ত খেলিছে?")
    answer_question(para1, "哪里踢球?")

    # ── ARG2: indirect object / recipient ────────────────────────
    print("\n--- ARG2 (recipient) tests ---")
    para2 = "The doctor gave medicine to the patient"
    answer_question(para2, "To whom did the doctor give medicine?")
    answer_question(para2, "किसे दवाई दी?")           # Hindi दative
    answer_question(para2, "யாருக்கு மருந்து கொடுத்தார்?")  # Tamil dative
    answer_question(para2, "কাক ঔষধ দিলে?")            # Assamese dative
    answer_question(para2, "给谁开了药?")                # Chinese

    para3 = "She sent a letter to her friend"
    answer_question(para3, "To whom did she send the letter?")
    answer_question(para3, "For whom did she write?")

    # ── ARGM-CAU: cause ──────────────────────────────────────────
    print("\n--- ARGM-CAU (cause) tests ---")
    para4 = "He fell because he slipped on the ice"
    answer_question(para4, "Why did he fall?")

    para5 = "बारिश के कारण मैच रद्द हुआ"
    answer_question(para5, "मैच क्यों रद्द हुआ?")

    para6 = "மழையால் போட்டி ரத்தாயிற்று"
    answer_question(para6, "ஏன் ரத்தாயிற்று?")

    para7 = "比赛因为下雨取消了"
    answer_question(para7, "为什么取消?")

    # ── ARGM-PRP: purpose ────────────────────────────────────────
    print("\n--- ARGM-PRP (purpose) tests ---")
    para8 = "She studied hard to pass the exam"
    answer_question(para8, "Why did she study?")

    para9 = "He ran to catch the bus"
    answer_question(para9, "Why did he run?")

    para10 = "उसने परीक्षा पास करने के लिए मेहनत की"
    answer_question(para10, "उसने मेहनत क्यों की?")

    para11 = "அவள் தேர்வில் தேர்ச்சி பெற கடினமாக படித்தாள்"
    answer_question(para11, "ஏன் படித்தாள்?")

    # ── Multi-sentence paragraph ──────────────────────────────────
    print("\n--- Multi-sentence test ---")
    para12 = ("Meena donated clothes to the flood victims. "
              "She went to the relief camp yesterday. "
              "The volunteers helped her carry the bags.")
    answer_question(para12, "Who donated clothes?")
    answer_question(para12, "किसने कपड़े दान किए?")
    answer_question(para12, "When did she go?")
    answer_question(para12, "Where did she go?")
    answer_question(para12, "To whom did Meena donate?")
    answer_question(para12, "Who helped her?")

    # ── Cause + manner + time in one sentence ────────────────────
    print("\n--- Cause / manner / time combo test ---")
    para13 = ("Ravi bought a new laptop from the store yesterday "
              "because his old one stopped working.")
    answer_question(para13, "Who bought the laptop?")
    answer_question(para13, "What did Ravi buy?")
    answer_question(para13, "When did he buy it?")
    answer_question(para13, "Where did he buy it from?")
    answer_question(para13, "Why did he buy it?")

    para14 = ("After finishing his exam, Arjun met his friends "
              "at a cafe and then went home by bus.")
    answer_question(para14, "How did he go home?")
    answer_question(para14, "Where did he meet his friends?")
    answer_question(para14, "Who did Arjun meet?")

    # ── Tamil ─────────────────────────────────────────────────────
    print("\n--- Tamil paragraph tests ---")
    para15 = "ராஜன் பூங்காவில் பந்தை உதைத்தான்"
    answer_question(para15, "யார் உதைத்தான்?")
    answer_question(para15, "என்ன உதைத்தான்?")
    answer_question(para15, "எங்கே உதைத்தான்?")

    # ── Assamese ─────────────────────────────────────────────────
    print("\n--- Assamese paragraph tests ---")
    para16 = "ৰামে কালি বিদ্যালয়ত গীত গালে"
    answer_question(para16, "কোনে গালে?")
    answer_question(para16, "কি গালে?")
    answer_question(para16, "ক'ত গালে?")
    answer_question(para16, "কেতিয়া গালে?")

    # ── Hindi ────────────────────────────────────────────────────
    print("\n--- Hindi paragraph tests ---")
    para17 = "राजन ने कल पार्क में गेंद को लात मारी"
    answer_question(para17, "किसने लात मारी?")
    answer_question(para17, "क्या मारी?")
    answer_question(para17, "कहाँ मारी?")
    answer_question(para17, "कब मारी?")

    # ── Chinese ──────────────────────────────────────────────────
    print("\n--- Chinese paragraph tests ---")
    para18 = "拉詹昨天在公园踢了球"
    answer_question(para18, "谁踢了球?")
    answer_question(para18, "踢了什么?")
    answer_question(para18, "哪里踢球?")
    answer_question(para18, "什么时候踢球?")

    print("\n=== NOW TRY YOUR OWN ===")
    interactive_demo()