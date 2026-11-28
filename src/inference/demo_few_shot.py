from transformers import pipeline, AutoModelForTokenClassification, AutoTokenizer
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from span_utils import offset_merge

# ─────────────────────────────────────────────
#  Load v3 model
# ─────────────────────────────────────────────
model_name = "cheralathan-m/cross-lingual-srl-v3"
tokenizer  = AutoTokenizer.from_pretrained(model_name)
model      = AutoModelForTokenClassification.from_pretrained(model_name)

pipe = pipeline(
    "token-classification",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple"
)

# Set DEBUG=True to print raw model labels for every token
DEBUG = False

# Offset-based span reconstruction (span_utils.py); False = legacy script rules
USE_OFFSETS = True

# ─────────────────────────────────────────────
#  Language detection helpers
# ─────────────────────────────────────────────

def _is_chinese(text):
    return any('\u4e00' <= c <= '\u9fff' for c in text)

def _is_tamil(text):
    return any('\u0b80' <= c <= '\u0bff' for c in text)

def _is_hindi(text):
    return any('\u0900' <= c <= '\u097f' for c in text)

def _is_assamese(text):
    return any('\u0980' <= c <= '\u09ff' for c in text)


# ─────────────────────────────────────────────
#  Question → Role mapping
# ─────────────────────────────────────────────
QUESTION_MAP = {
    "ARG2": [
        "to whom", "for whom",
        "किसे", "किसको", "किसके लिए",
        "யாருக்கு", "எதற்கு", "யாரிடம்",
        "কাক", "কাৰ", "কাৰ বাবে",
        "给谁", "向谁", "为谁", "谁被",
    ],
    "ARGM-PRP": [
        "what for", "in order to",
        "किसलिए", "किस लिए", "किस उद्देश्य से",
        "எதற்காக", "என்ன நோக்கத்திற்காக",
        "কিহেতু", "কি উদ্দেশ্যে",
        "为了什么", "为何",
    ],
    "ARG0": [
        "who", "किसने", "कौन", "யார்", "கோனே", "কোনে", "谁",
    ],
    "ARG1": [
        "what", "क्या", "என்ன", "எதை", "কি", "什么",
    ],
    "ARGM-LOC": [
        "where", "कहाँ", "कहां", "எங்கே", "எங்கு",
        "ক'ত", "কত", "哪里", "在哪",
    ],
    "ARGM-TMP": [
        "when", "कब", "எப்போது", "கேடியா", "கேட்டியா", "কেতিয়া", "什么时候", "何时",
    ],
    "ARGM-MNR": [
        "how", "कैसे", "कैसा", "எப்படி", "கேனேகை", "கெனெகை", "কেনেকৈ", "怎么", "如何",
    ],
    "ARGM-CAU": [
        "why", "क्यों", "ஏன்", "கியோ", "কিয়", "为什么",
    ],
}

_ROLE_CHECK_ORDER = [
    "ARG2", "ARGM-PRP", "ARGM-LOC", "ARGM-TMP",
    "ARGM-MNR", "ARGM-CAU", "ARG0", "ARG1",
]

_PURPOSE_PARAGRAPH_SIGNALS = [
    ' to ', 'in order to', 'so as to',
    'के लिए', 'ताकि',
    'க்காக', 'வேண்டும்',
    'படிக்க ', 'பிடிக்க ', 'பார்க்க ', 'வாங்க ',
    'செய்ய ', 'போக ', 'கொடுக்க ', 'கேட்க ',
    'தொடங்க ', 'முடிக்க ', 'அடைய ',
    'பெற ', 'பெறவே', 'பெறுவதற்கு',
    'வேலை பெற', 'தேர்ச்சி பெற',
    # FIX: expanded Tamil infinitive signals
    'இருக்க ', 'கிடைக்க ', 'தவிர்க்க ', 'வளர்க்க ',
    'காக்க ', 'மேம்படுத்த ', 'முகாமிட', 'அனுபவிக்க ',
    'குடிக்க ', 'தொடங்க ', 'ஏற்ற ',
    'বলৈ', 'বলি', 'ৰ বাবে', 'কৰিবলৈ',
    '为了', '以便',
]


def detect_question_type(question, paragraph=""):
    q_lower = question.lower()
    p_lower = paragraph.lower()
    for role in _ROLE_CHECK_ORDER:
        if role in ("ARGM-CAU", "ARGM-PRP"):
            continue
        for keyword in QUESTION_MAP[role]:
            if keyword in q_lower:
                return role
    is_why = any(kw in q_lower for kw in
                 QUESTION_MAP["ARGM-CAU"] + QUESTION_MAP["ARGM-PRP"])
    if is_why:
        for signal in _PURPOSE_PARAGRAPH_SIGNALS:
            if signal in p_lower:
                return "ARGM-PRP"
        return "ARGM-CAU"
    return "ARG1"


# ─────────────────────────────────────────────
#  Sentence selection
# ─────────────────────────────────────────────

def extract_verb_keywords(question):
    skip = {
        'who','what','where','when','why','how','which',
        'did','do','does','is','are','was','were',
        'has','have','had','will','would','can','could',
        'should','may','might','to','for','whom',
        'the','a','an','he','she','they','it',
        'his','her','their','him','them','i','we','you',
        'யார்','என்ன','எங்கே','எப்போது','ஏன்','எப்படி',
        'எதை','யாருக்கு','எதற்காக',
        'कौन','क्या','कहाँ','कब','क्यों','कैसे',
        'किसने','किसे','किसको','किसके','किसलिए',
        'কোনে','কি',"ক'ত",'কেতিয়া','কিয়','কাক','কেনেকৈ',
        '谁','什么','哪里','什么时候','为什么','怎么',
    }
    return [w.lower() for w in question.split()
            if w.lower() not in skip and len(w) > 1]


def select_best_sentence(paragraph, question):
    sentences = re.split(r'(?<=[.।。!?])\s+', paragraph)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) <= 1:
        return paragraph
    verb_keywords = extract_verb_keywords(question)
    q_words       = set(question.lower().split())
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
            best_score    = score
            best_sentence = sentence
    return best_sentence


# ─────────────────────────────────────────────
#  SRL inference + token merging
#  FIX: improved Assamese/Bengali conjunct handling
# ─────────────────────────────────────────────

# Unicode ranges that require character-level (no-space) merging
_CHINESE_RANGE   = ('\u4e00', '\u9fff')
_HINDI_RANGE     = ('\u0900', '\u097f')
_ASSAMESE_RANGE  = ('\u0980', '\u09ff')
_TAMIL_RANGE     = ('\u0b80', '\u0bff')

# Zero-width and combining characters to skip entirely
_SKIP_CHARS = {'্', '়', '঺', '‍', '\u200d', '\u200c', '\u200b'}

# Assamese/Bengali virama and combining marks that should always attach to prev token
_BENGALI_COMBINING = {
    '\u09bc',  # nukta
    '\u09be','\u09bf','\u09c0','\u09c1','\u09c2','\u09c3','\u09c4',  # vowel signs
    '\u09c7','\u09c8','\u09cb','\u09cc',  # more vowel signs
    '\u09cd',  # virama (hasanta)
    '\u09d7',  # au length mark
}


def _is_script(char, lo, hi):
    return lo <= char <= hi


def _needs_space(prev_word, curr_word):
    """Decide whether to insert a space between two same-label tokens."""
    if not prev_word or not curr_word:
        return False
    p_last = prev_word[-1]
    c_first = curr_word[0]
    # Chinese: never space
    if _is_script(p_last, *_CHINESE_RANGE) or _is_script(c_first, *_CHINESE_RANGE):
        return False
    # Indic: never space
    for lo, hi in [_HINDI_RANGE, _ASSAMESE_RANGE, _TAMIL_RANGE]:
        if _is_script(p_last, lo, hi) or _is_script(c_first, lo, hi):
            return False
    # Bengali/Assamese combining marks attach without space
    if c_first in _BENGALI_COMBINING:
        return False
    # Punctuation attaches without space
    if not curr_word[0].isalpha():
        return False
    return True


def run_srl(sentence):
    if USE_OFFSETS:
        return offset_merge(pipe, sentence)
    results = pipe(sentence)
    merged  = []
    for token in results:
        word  = token['word'].strip()
        label = token['entity_group']
        score = token['score']

        # Strip SentencePiece leading space marker
        if word.startswith('▁'):
            word = word[1:]

        # Skip empty or pure combining/ZWJ fragments
        if not word or word in _SKIP_CHARS:
            continue
        # Skip tokens that are *only* combining chars
        if all(c in _BENGALI_COMBINING or c in _SKIP_CHARS for c in word):
            continue

        if merged and merged[-1]['entity_group'] == label:
            prev = merged[-1]['word']
            if _needs_space(prev, word):
                merged[-1]['word'] += ' ' + word
            else:
                merged[-1]['word'] += word
        else:
            merged.append({'word': word, 'entity_group': label, 'score': score})
    return merged


# ─────────────────────────────────────────────
#  Continuous tense rewriter
# ─────────────────────────────────────────────

CONTINUOUS_MAP = {
    'playing':'played','running':'ran','eating':'ate','going':'went',
    'coming':'came','reading':'read','writing':'wrote','singing':'sang',
    'dancing':'danced','working':'worked','studying':'studied',
    'teaching':'taught','helping':'helped','giving':'gave','taking':'took',
    'making':'made','doing':'did','saying':'said','seeing':'saw',
    'looking':'looked','walking':'walked','talking':'talked','sitting':'sat',
    'standing':'stood','buying':'bought','selling':'sold','building':'built',
    'kicking':'kicked','throwing':'threw','catching':'caught',
    'donating':'donated','finishing':'finished','cooking':'cooked',
    'cleaning':'cleaned','meeting':'met','attending':'attended',
    'driving':'drove','flying':'flew','swimming':'swam','fighting':'fought',
    'drinking':'drank','speaking':'spoke','drawing':'drew','sleeping':'slept',
    'climbing':'climbed','jumping':'jumped','lifting':'lifted',
    'carrying':'carried','painting':'painted','planting':'planted',
    'watering':'watered','guarding':'guarded','designing':'designed',
    'repairing':'repaired','publishing':'published','organizing':'organized',
    'jogging':'jogged','meditating':'meditated','borrowing':'borrowed',
    'lending':'lent',
}


def rewrite_continuous(sentence):
    words = sentence.split()
    result = []
    i = 0
    while i < len(words):
        if (words[i].lower() in ('is','are','was','were') and i+1 < len(words)):
            nxt = words[i+1].lower()
            if nxt in CONTINUOUS_MAP:
                result.append(CONTINUOUS_MAP[nxt]); i += 2; continue
            elif nxt.endswith('ing') and len(nxt) > 4:
                result.append(nxt[:-3]+'ed'); i += 2; continue
        result.append(words[i]); i += 1
    return ' '.join(result)


# ─────────────────────────────────────────────
#  Shared word-sets
# ─────────────────────────────────────────────

_STOP_WORDS = {
    'is','are','was','were','has','have','had',
    'do','does','did','will','would','can','could','the','a','an',
}
_LOC_PREPS = {
    'in','on','at','near','inside','outside','under','over',
    'behind','beside','into','from','above','below','across',
    'along','around','through',
}
_TIME_WORDS = {
    'yesterday','today','tomorrow','now','soon','morning','evening',
    'night','afternoon','later','midnight','noon','dawn','dusk',
    'recently','ago','january','february','march','april','may','june',
    'july','august','september','october','november','december',
    'monday','tuesday','wednesday','thursday','friday','saturday','sunday',
    'spring','summer','autumn','winter','weekly','daily','monthly','yearly',
    'कल','आज','सुबह','शाम','रात','दोपहर','परसों','सोमवार','जनवरी',
    'वसंत','बसंत','मध्यरात्रि',
    'நேற்று','இன்று','நாளை','காலை','மாலை','இரவு','நண்பகல்',
    'ஜனவரி','வசந்தகாலத்தில்','அதிகாலையில்','கடந்த',
    'கালி','আজি','পুৱা','আবেলি','ৰাতি','পুৱাতে','ৰাতিপুৱা',
    'বসন্তত','বিয়লি','আহিলগৈ','যোৱামাহত','যোৱাবছৰ','মাজনিশাত',
    'শুকুৰবাৰে','সোমবাৰে','জানুৱাৰীত','আগত','পিছত',
    '昨天','今天','明天','早上','晚上','中午','春天','夏天','秋天',
    '冬天','清晨','深夜','上周','上周一','去年','上个月','两年前',
    '一月','下午','周五',
}
_CAUSE_MARKERS = {
    'because','since','as','therefore','hence','due',
    'क्योंकि','इसलिए','कारण','वजह',
    'ஏனெனில்','காரணமாக','பொருட்டு','நிமித்தம்','காரணம்',
    'কাৰণ','বাবে','হেতু',
    '因为','由于','所以','因此',
}
_SOV_CAUSE_MARKERS = [
    'के कारण','की वजह से','की वजह',
    'ৰ বাবে','ৰ কাৰণত','কাৰণত',
]
_TAMIL_CAUSAL_SUFFIXES = ['ால்','தால்','யால்','னால்']
_RECIP_PREPS = {'to','for'}
_HINDI_LOC_POSTPOSITIONS = ['में','पर','के पास','के अंदर','के बाहर','के ऊपर']
_ASSAMESE_LOC_SUFFIXES   = ['ত','তে']
_TAMIL_DATIVE_SUFFIXES   = ['க்கு','உக்கு','கு','யிடம்','இடம்','ஐ']
_ASSAMESE_DATIVE_SUFFIXES= ['লৈ','ক']
_ASSAMESE_VERB_ENDS = {
    'কৰিলে','দিলে','গালে','ললে','পালে','কৰক','হৈছিল',
    'আহিল','গল','কলে','মাৰিলে','পঢ়িলে',
}

# ─────────────────────────────────────────────
#  FIX: expanded Tamil infinitive list for PRP
# ─────────────────────────────────────────────
_TAMIL_INFINITIVES = {
    'பெற','படிக்க','பிடிக்க','பார்க்க','வாங்க',
    'செய்ய','போக','கொடுக்க','கேட்க','தொடங்க',
    'முடிக்க','அடைய','உண்ண','குடிக்க','கட்ட','ஓட','தேர்ச்சி',
    # expanded
    'இருக்க','கிடைக்க','தவிர்க்க','வளர்க்க',
    'காக்க','மேம்படுத்த','அனுபவிக்க','ஏற்ற',
    'விளக்க','மகிழ்விக்க','மேம்படுத்த','சொல்ல',
    'நிறுத்த','பெறவே','பெறுவதற்கு',
}

# Tamil verb suffixes that mark infinitive/purpose forms
_TAMIL_INF_SUFFIXES = ['க்க','க்கு','ட்க','ல','ல்']


# ─────────────────────────────────────────────
#  Model label → target label remap
# ─────────────────────────────────────────────

_CAU_LABEL_ALIASES = {
    'ARGM-CAU', 'B-ARGM-CAU', 'I-ARGM-CAU',
    'CAU', 'CAUSE', 'ARGM_CAU',
}

_PRP_LABEL_ALIASES = {
    'ARGM-PRP', 'B-ARGM-PRP', 'I-ARGM-PRP',
    'PRP', 'PURPOSE', 'ARGM_PRP',
}


def _model_has_role(merged, target):
    if target == "ARGM-CAU":
        return any(t['entity_group'] in _CAU_LABEL_ALIASES for t in merged)
    if target == "ARGM-PRP":
        return any(t['entity_group'] in _PRP_LABEL_ALIASES for t in merged)
    return any(target in t['entity_group'] for t in merged)


def _tokens_for_role(merged, target):
    if target == "ARGM-CAU":
        return [t['word'] for t in merged if t['entity_group'] in _CAU_LABEL_ALIASES]
    if target == "ARGM-PRP":
        return [t['word'] for t in merged if t['entity_group'] in _PRP_LABEL_ALIASES]
    return [t['word'] for t in merged if target in t['entity_group']]


# ─────────────────────────────────────────────
#  FIX: Chinese CAU/PRP extraction helpers
# ─────────────────────────────────────────────

# Result verbs / particles that terminate the cause span in Chinese
_ZH_RESULT_VERBS = re.compile(
    r'(取消|倒塌|延误|关闭|堵塞|失败|死亡|摔跤|害怕|哭|赢|离开|停下|康复|'
    r'发抖|被|所以|因此|就|才|而|也|了$)'
)

def _zh_extract_cau(sentence):
    """
    Extract the cause span from a Chinese causal sentence.
    Handles: 因为X...、由于X...、X因为...、X的/ால்/因...了 patterns.
    """
    # Pattern 1: explicit 因为/由于 marker — take content until result verb or end
    for marker in ['因为','由于']:
        idx = sentence.find(marker)
        if idx != -1:
            after = sentence[idx + len(marker):]
            # Split on result verbs or 了 followed by non-cause content
            # But keep 了 if it's mid-cause (e.g. 下雨了 → 下雨)
            parts = re.split(r'(?:，|,|。|；|所以|因此|就|才|而且)', after)
            cause = parts[0].strip().rstrip('了的地得')
            if cause:
                return cause
    # Pattern 2: sentence-initial subject + cause before 让/使/导致/造成
    for trigger in ['导致','造成','让','使']:
        idx = sentence.find(trigger)
        if idx > 0:
            candidate = sentence[:idx].strip()
            # Remove the subject (first 1-2 chars typically)
            subj_match = re.match(r'^.{1,3}', candidate)
            if subj_match:
                cause = candidate[subj_match.end():].strip().rstrip('的了')
                if cause:
                    return cause
    # Pattern 3: X + 而 + result → X is cause
    idx_er = sentence.find('而')
    if idx_er > 1:
        candidate = sentence[:idx_er].strip()
        # Skip subject (first 1-3 chars)
        if len(candidate) > 3:
            return candidate[2:].rstrip('了的')
    # Pattern 4: fallback — grab content before the result verb (了 marker)
    idx_le = sentence.rfind('了')
    if idx_le > 2:
        candidate = sentence[2:idx_le]  # skip subject
        candidate = _ZH_RESULT_VERBS.sub('', candidate)
        candidate = candidate.rstrip('了的地得，,')
        if candidate:
            return candidate
    return "Not found"


def _zh_extract_prp(sentence):
    """
    Extract the purpose span from a Chinese purpose sentence.
    Handles: 为了X...、X为了...、V + 为了/以便 patterns.
    """
    for marker in ['为了','以便']:
        idx = sentence.find(marker)
        if idx != -1:
            after = sentence[idx + len(marker):]
            # Grab until sentence-final particle or end
            clean = re.split(r'[了的地得，,。；]', after)[0].strip()
            if clean:
                return clean
    return "Not found"


# ─────────────────────────────────────────────
#  FIX: Hindi CAU extraction — return noun before marker, not marker itself
# ─────────────────────────────────────────────

def _hi_extract_cau(sentence):
    """
    Extract cause from Hindi causal sentences.
    Key fix: 'की वजह से' / 'के कारण' — return the word BEFORE the marker.
    """
    sentence_lower = sentence.lower()
    words = sentence.split()

    # Ordered longest-first so 'की वजह से' matches before 'वजह से'
    sov_markers = [
        'के कारण', 'की वजह से', 'की वजह',
        'के वजह से', 'के चलते', 'की वजह',
    ]
    for marker in sov_markers:
        idx = sentence_lower.find(marker)
        if idx > 0:
            before = sentence[:idx].strip()
            cw = [w.rstrip('.,;:') for w in before.split()
                  if w.lower().rstrip('.,;:') not in _STOP_WORDS]
            if cw:
                # Return the full noun phrase before the marker (skip subject pronoun)
                # If only one word before, return it; if multiple, return last noun
                return cw[-1] if len(cw) == 1 else ' '.join(cw[1:]) if len(cw) > 1 else cw[0]

    # इसलिए / क्योंकि patterns: cause follows or precedes
    for i, w in enumerate(words):
        wl = w.lower().rstrip('.,;:')
        if wl == 'इसलिए' and i > 0:
            # Cause is before इसलिए
            cw = [x.rstrip('.,;:') for x in words[:i]
                  if x.lower().rstrip('.,;:') not in _STOP_WORDS]
            if cw:
                return cw[-1]
        if wl == 'क्योंकि' and i + 1 < len(words):
            cw = [x.rstrip('.,;:') for x in words[i+1:]
                  if x.lower().rstrip('.,;:') not in _STOP_WORDS]
            if cw:
                return ' '.join(cw)

    # से suffix indicating cause (ठंड से, बाढ़ से, etc.)
    for w in words:
        if w.endswith('से') and len(w) > 3 and w not in ('से','जिससे','इससे','उससे','कारण से'):
            return w[:-2]

    return "Not found"


# ─────────────────────────────────────────────
#  Heuristic positional fallback
# ─────────────────────────────────────────────

def _find_verb_idx(words):
    for i, w in enumerate(words):
        wl = w.lower().rstrip('.,;:')
        if wl in ('is','are','was','were') and i+1 < len(words):
            return i
        if (wl in CONTINUOUS_MAP
                or (wl.endswith('ed') and len(wl) > 3)
                or (wl.endswith('s')  and len(wl) > 3)):
            if i > 0:
                return i
    return None


def extract_answer_heuristic(sentence, target):
    words          = sentence.split()
    verb_idx       = _find_verb_idx(words)
    sentence_lower = sentence.lower()

    if target == "ARG0":
        if verb_idx is not None:
            candidates = [w.rstrip('.,;:') for w in words[:verb_idx]
                          if w.lower().rstrip('.,;:') not in _STOP_WORDS]
        else:
            candidates = [words[0].rstrip('.,;:')] if words else []
        return ' '.join(candidates) if candidates else "Not found"

    if target == "ARG1":
        if verb_idx is not None:
            candidates = []
            for w in words[verb_idx+1:]:
                wl = w.lower().rstrip('.,;:')
                if wl in _LOC_PREPS or wl in _CAUSE_MARKERS: break
                if wl not in _STOP_WORDS:
                    candidates.append(w.rstrip('.,;:'))
            return ' '.join(candidates) if candidates else "Not found"
        return "Not found"

    if target == "ARG2":
        if _is_tamil(sentence):
            for word in words:
                for suf in _TAMIL_DATIVE_SUFFIXES:
                    if word.endswith(suf) and len(word) > len(suf)+1:
                        return word[:-len(suf)]
        if _is_assamese(sentence):
            for word in words:
                if word in _ASSAMESE_VERB_ENDS: continue
                for suf in _ASSAMESE_DATIVE_SUFFIXES:
                    if word.endswith(suf) and len(word) > len(suf)+1:
                        return word[:-len(suf)]
        if _is_chinese(sentence):
            for marker in ['给','向','对','为']:
                idx = sentence.find(marker)
                if idx != -1 and idx+1 < len(sentence):
                    chunk = ''
                    for c in sentence[idx+1:]:
                        if c in '了的地得': break
                        chunk += c
                        if len(chunk) >= 3: break
                    if chunk: return chunk
        for i, w in enumerate(words):
            if w.lower().rstrip('.,;:') in _RECIP_PREPS and i+1 < len(words):
                rec = [x.rstrip('.,;:') for x in words[i+1:]
                       if x.lower().rstrip('.,;:') not in _STOP_WORDS
                       and x.lower().rstrip('.,;:') not in _LOC_PREPS]
                if rec: return ' '.join(rec)
        return "Not found"

    if target == "ARGM-LOC":
        if _is_hindi(sentence):
            for marker in _HINDI_LOC_POSTPOSITIONS:
                idx = sentence_lower.find(marker)
                if idx > 0:
                    before = sentence[:idx].strip()
                    loc_words = [w.rstrip('.,;:') for w in before.split()
                                 if w.lower().rstrip('.,;:') not in _STOP_WORDS]
                    if loc_words: return loc_words[-1]
        if _is_assamese(sentence):
            for word in words:
                for suf in _ASSAMESE_LOC_SUFFIXES:
                    if word.endswith(suf) and len(word) > len(suf)+2:
                        c = word[:-len(suf)]
                        if c not in _STOP_WORDS: return c
        if _is_chinese(sentence):
            for marker in ['在','到','从','于']:
                idx = sentence.find(marker)
                if idx != -1:
                    chunk = ''
                    for c in sentence[idx+1:]:
                        if c in '了的地得': break
                        chunk += c
                        if len(chunk) >= 4: break
                    if chunk: return chunk.rstrip('降落了')
        if _is_tamil(sentence):
            for word in words:
                for suf in ['வில்','இல்','யில்','ல்','கில்']:
                    if word.endswith(suf) and len(word) > len(suf)+2:
                        return word[:-len(suf)]
        for i, w in enumerate(words):
            if w.lower().rstrip('.,;:') in _LOC_PREPS and i+1 < len(words):
                loc = []
                for x in words[i+1:]:
                    xl = x.lower().rstrip('.,;:')
                    if xl in _LOC_PREPS or xl in _TIME_WORDS or xl in _CAUSE_MARKERS: break
                    if xl not in _STOP_WORDS: loc.append(x.rstrip('.,;:'))
                if loc: return ' '.join(loc)
        return "Not found"

    if target == "ARGM-TMP":
        if _is_assamese(sentence):
            time_roots = [
                'কালি','আজি','পুৱা','আবেলি','ৰাতি','পুৱাতে','ৰাতিপুৱা',
                'বিয়লি','মাজনিশা','যোৱামাহ','যোৱাবছৰ','আহিলগৈ',
                'সোমবাৰ','শুকুৰবাৰ','জানুৱাৰী','বসন্ত',
            ]
            for word in words:
                wl = word.rstrip('.,;:')
                if wl in _TIME_WORDS: return wl
                for root in time_roots:
                    if wl.startswith(root): return wl
        for w in words:
            wl = w.lower().rstrip('.,;:')
            if wl in _TIME_WORDS or w in _TIME_WORDS: return w.rstrip('.,;:')
        for w in words:
            if re.fullmatch(r'\d{4}', w.rstrip('.,;:')): return w.rstrip('.,;:')
        time_units = {'am','pm',"o'clock",'baje','बजे','மணிக்கு','বজাত','বজা'}
        for i, w in enumerate(words):
            if re.fullmatch(r'\d{1,2}', w.rstrip('.,;:')) and i+1 < len(words):
                if words[i+1].lower().rstrip('.,;:') in time_units:
                    return f"{w} {words[i+1]}".rstrip('.,;:')
        if _is_chinese(sentence):
            for tw in ['昨天','今天','明天','早上','晚上','中午','清晨','深夜',
                       '春天','夏天','秋天','冬天','上周','去年','上个月',
                       '两年前','一月','下午','周五','上周一']:
                if tw in sentence: return tw
            for i, w in enumerate(words):
                if w in ('点','时','号') and i > 0: return words[i-1]+w
        return "Not found"

    if target == "ARGM-MNR":
        if not (_is_hindi(sentence) or _is_tamil(sentence)
                or _is_assamese(sentence) or _is_chinese(sentence)):
            for w in words:
                wl = w.lower().rstrip('.,;:')
                if wl.endswith('ly') and len(wl) > 3: return w.rstrip('.,;:')
        if _is_hindi(sentence):
            for word in words:
                if (word.endswith('से') and len(word) > 3
                        and word not in ('से','जिससे','इससे','उससे')):
                    return word
        if _is_assamese(sentence):
            for word in words:
                for suf in ['েৰে','কৈ']:
                    if word.endswith(suf) and len(word) > len(suf)+1: return word
        if _is_tamil(sentence):
            for word in words:
                for suf in ['ஆக','மாக','காக']:
                    if word.endswith(suf) and len(word) > len(suf)+1: return word
        if _is_chinese(sentence):
            idx = sentence.find('地')
            if idx > 0: return sentence[max(0,idx-3):idx]
        manner_preps = {'by','with','using','via','through'}
        for i, w in enumerate(words):
            if w.lower().rstrip('.,;:') in manner_preps and i+1 < len(words):
                mn = [x.rstrip('.,;:') for x in words[i+1:]
                      if x.lower().rstrip('.,;:') not in _STOP_WORDS
                      and x.lower().rstrip('.,;:') not in _LOC_PREPS]
                if mn: return ' '.join(mn)
        return "Not found"

    # ── ARGM-CAU ─────────────────────────────────────────────────
    if target == "ARGM-CAU":
        # FIX: delegate Chinese to dedicated extractor
        if _is_chinese(sentence):
            return _zh_extract_cau(sentence)

        # FIX: delegate Hindi to dedicated extractor (handles वजह correctly)
        if _is_hindi(sentence):
            result = _hi_extract_cau(sentence)
            if result != "Not found":
                return result

        if _is_tamil(sentence):
            for word in words:
                for suf in _TAMIL_CAUSAL_SUFFIXES:
                    if word.endswith(suf) and len(word) > len(suf)+1:
                        return word[:-len(suf)]

        # Generic SOV markers
        for marker in _SOV_CAUSE_MARKERS:
            idx = sentence_lower.find(marker)
            if idx > 0:
                before = sentence[:idx].strip()
                cw = [w.rstrip('.,;:') for w in before.split()
                      if w.lower().rstrip('.,;:') not in _STOP_WORDS]
                if cw: return cw[-1]

        for i, w in enumerate(words):
            if w.lower().rstrip('.,;:') in _CAUSE_MARKERS and i+1 < len(words):
                cw = [x.rstrip('.,;:') for x in words[i+1:]
                      if x.lower().rstrip('.,;:') not in _STOP_WORDS]
                return ' '.join(cw) if cw else "Not found"
        return "Not found"

    # ── ARGM-PRP ─────────────────────────────────────────────────
    if target == "ARGM-PRP":
        # FIX: delegate Chinese to dedicated extractor
        if _is_chinese(sentence):
            return _zh_extract_prp(sentence)

        if _is_hindi(sentence):
            for marker in ['के लिए','ताकि']:
                idx = sentence_lower.find(marker)
                if idx > 0:
                    before = sentence[:idx].strip()
                    bw = [w.rstrip('.,;:') for w in before.split()
                          if w.lower().rstrip('.,;:') not in _STOP_WORDS]
                    if bw:
                        return ' '.join(bw[1:] if len(bw) > 1 else bw)

        if _is_tamil(sentence):
            # FIX: use expanded infinitive set + suffix-based detection
            for i, word in enumerate(words):
                wc = word.rstrip('.,;: ')
                # Check exact match in expanded infinitive list
                if wc in _TAMIL_INFINITIVES or any(wc.endswith(v) for v in _TAMIL_INFINITIVES):
                    chunk = [w.rstrip('.,;:') for w in words[1:i+1]
                             if w.lower().rstrip('.,;:') not in _STOP_WORDS]
                    if chunk: return ' '.join(chunk)
                # FIX: also check for verb+க pattern (infinitive suffix)
                if (wc.endswith('க') or wc.endswith('க்க')) and len(wc) > 3:
                    chunk = [w.rstrip('.,;:') for w in words[1:i+1]
                             if w.lower().rstrip('.,;:') not in _STOP_WORDS]
                    if chunk: return ' '.join(chunk)

        if _is_assamese(sentence):
            for marker in ['বলৈ','কৰিবলৈ','বলি','ৰ বাবে','বাবলৈ']:
                idx = sentence_lower.find(marker)
                if idx > 0:
                    before = sentence[:idx].strip()
                    bw = [w.rstrip('.,;:') for w in before.split()
                          if w.lower().rstrip('.,;:') not in _STOP_WORDS]
                    if bw:
                        return ' '.join(bw[1:] if len(bw) > 1 else bw)

        for marker in ['in order to','so as to','以便']:
            idx = sentence_lower.find(marker)
            if idx != -1:
                after = sentence[idx+len(marker):].strip()
                pw = [x.rstrip('.,;:') for x in after.split()
                      if x.lower().rstrip('.,;:') not in _STOP_WORDS]
                if pw: return ' '.join(pw)
        for i, w in enumerate(words):
            if w.lower().rstrip('.,;:') == 'to' and i+1 < len(words):
                pw = []
                for x in words[i+1:]:
                    xl = x.lower().rstrip('.,;:')
                    if xl in _LOC_PREPS or xl in _CAUSE_MARKERS: break
                    if xl not in _STOP_WORDS: pw.append(x.rstrip('.,;:'))
                if pw: return ' '.join(pw)
        return "Not found"

    return "Not found"


# ─────────────────────────────────────────────
#  Postprocessing
# ─────────────────────────────────────────────

_ASSAMESE_MARKERS    = ['এ','ক','ৰ','লৈ','ত']
_TAMIL_PARTICLES     = ['ஐ','இல்','உக்கு','ஆல்']
_HINDI_POSTPOSITIONS = ['ने','को','का','की','के','में','पर','से']
_CHINESE_PARTICLES   = ['了','的','地','得']
_ALL_MARKERS = (_ASSAMESE_MARKERS + _TAMIL_PARTICLES
                + _HINDI_POSTPOSITIONS + _CHINESE_PARTICLES)
_STRIP_TOKENS = {'को','ने','की','का','के','में','पर','से'}


def postprocess_answer(answer, question):
    # Attached case markers (Assamese -ক/-ৰ/-ত, Tamil -ஐ, ...) are part of the answer span
    # and are kept: stripping them by character also cut stems ending in the same letters
    # (সুৰ -> সু, ভাত -> ভা). Only stand-alone Hindi postpositions are dropped.
    return ' '.join(w for w in answer.split() if w not in _STRIP_TOKENS).strip()


# ─────────────────────────────────────────────
#  Token-level F1 (SQuAD-style)
# ─────────────────────────────────────────────

def token_f1(prediction, ground_truth):
    if _is_chinese(prediction) or _is_chinese(ground_truth):
        pred_tokens = list(prediction.strip())
        gt_tokens   = list(ground_truth.strip())
    else:
        pred_tokens = prediction.lower().split()
        gt_tokens   = ground_truth.lower().split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    from collections import Counter
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_common = sum(common.values())
    if num_common == 0: return 0.0
    precision = num_common / len(pred_tokens)
    recall    = num_common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


# ─────────────────────────────────────────────
#  Main answer function
# ─────────────────────────────────────────────

def answer_question(paragraph, question):
    sentence = select_best_sentence(paragraph, question)
    target   = detect_question_type(question, paragraph)

    merged = run_srl(sentence)

    if DEBUG:
        print(f"\n  [DEBUG] sentence : {sentence}")
        print(f"  [DEBUG] target   : {target}")
        for t in merged:
            print(f"  [DEBUG] token    : {t['word']!r:20}  label={t['entity_group']!r:20}  score={t['score']:.3f}")

    # For CAU/PRP: only trust the model if it produced a genuine label
    if target in ("ARGM-CAU", "ARGM-PRP"):
        if _model_has_role(merged, target):
            answer_tokens = _tokens_for_role(merged, target)
        else:
            answer_tokens = []
    else:
        answer_tokens = _tokens_for_role(merged, target)

    # Attempt 2: rewrite continuous tense, retry SRL
    if not answer_tokens:
        rewritten = rewrite_continuous(sentence)
        if rewritten != sentence:
            merged2 = run_srl(rewritten)
            if DEBUG:
                print(f"  [DEBUG] rewritten: {rewritten}")
                for t in merged2:
                    print(f"  [DEBUG] token2   : {t['word']!r:20}  label={t['entity_group']!r:20}")
            if target in ("ARGM-CAU", "ARGM-PRP"):
                if _model_has_role(merged2, target):
                    answer_tokens = _tokens_for_role(merged2, target)
            else:
                answer_tokens = _tokens_for_role(merged2, target)

    # Attempt 3: heuristic positional fallback
    if not answer_tokens:
        answer = extract_answer_heuristic(sentence, target)
    else:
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
    print("  Cross-Lingual SRL  |  type 'next' or 'quit'")
    print("=" * 60)
    while True:
        paragraph = input("\n📄 Paragraph : ").strip()
        if paragraph.lower() == "quit": break
        while True:
            question = input("❓ Question  : ").strip()
            if question.lower() == "quit": return
            if question.lower() == "next": break
            answer_question(paragraph, question)
            print("-" * 60)


# ─────────────────────────────────────────────
#  Smoke tests
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=== CROSS-LINGUAL SRL DEMO (v6 — targeted fixes) ===\n")
    print("Tip: set DEBUG=True at the top of this file to inspect raw model labels.\n")

    # Core roles
    para1 = "Ram is playing football in the park"
    answer_question(para1, "Who is playing?")
    answer_question(para1, "What is Ram playing?")
    answer_question(para1, "Where is Ram playing?")

    # ARGM-CAU — all 5 languages
    print("\n--- ARGM-CAU ---")
    answer_question("He fell because he slipped",            "Why did he fall?")
    answer_question("She cried because of the bad news",     "Why did she cry?")
    answer_question("बारिश के कारण मैच रद्द हुआ",            "मैच क्यों रद्द हुआ?")
    answer_question("वह बीमार था इसलिए घर रहा",              "वह घर क्यों रहा?")
    answer_question("कोहरे की वजह से फ्लाइट देरी से आई",      "फ्लाइट क्यों देरी से आई?")
    answer_question("ठंड से वह कांप रहा था",                  "वह क्यों कांप रहा था?")
    answer_question("மழையால் போட்டி ரத்தாயிற்று",            "ஏன் ரத்தாயிற்று?")
    answer_question("பசியால் குழந்தை அழுதது",                "ஏன் அழுதது?")
    answer_question("बारिश के कारण मैच रद्द हुआ",            "मैच क्यों रद्द हुआ?")
    answer_question("比赛因为下雨取消了",                       "为什么取消?")
    answer_question("她因为坏消息哭了",                        "为什么哭?")
    answer_question("他因为生病留在家里",                       "为什么留在家里?")
    answer_question("航班因为大雾延误了",                       "为什么延误?")
    answer_question("道路因为事故堵塞了",                       "为什么堵塞?")

    # ARGM-PRP — all 5 languages
    print("\n--- ARGM-PRP ---")
    answer_question("She studied hard to pass the exam",     "Why did she study?")
    answer_question("He ran to catch the bus",               "Why did he run?")
    answer_question("उसने परीक्षा पास करने के लिए मेहनत की", "उसने मेहनत क्यों की?")
    answer_question("வேலை பெற நேர்காணலுக்கு சென்றான்",       "ஏன் நேர்காணலுக்கு சென்றான்?")
    answer_question("அவன் பேருந்து பிடிக்க ஓடினான்",        "ஏன் ஓடினான்?")
    answer_question("அவன் ஆரோக்கியமாக இருக்க உடற்பயிற்சி செய்தான்",
                    "ஏன் உடற்பயிற்சி செய்தான்?")
    answer_question("她为了通过考试刻苦学习",                  "为什么学习?")
    answer_question("他为了赶上公共汽车跑步",                   "为什么跑步?")
    answer_question("她为了道歉打电话了",                       "为什么打电话?")
    answer_question("他贷款为了创业",                          "为什么贷款?")

    # CAU vs PRP disambiguation
    print("\n--- CAU vs PRP disambiguation ---")
    answer_question("He stayed home because he was sick",    "Why did he stay home?")
    answer_question("He stayed home to rest",                "Why did he stay home?")
    answer_question("वह बीमार होने के कारण घर पर रहा",       "वह घर क्यों रहा?")   # CAU
    answer_question("वह आराम करने के लिए घर पर रहा",         "वह घर क्यों रहा?")   # PRP

    # ARG2 — Tamil, Assamese, Chinese
    print("\n--- ARG2 ---")
    answer_question("நோயாளிக்கு மருந்து கொடுத்தார்",        "யாருக்கு மருந்து கொடுத்தார்?")
    answer_question("ডাক্তৰে ৰোগীক ঔষধ দিলে",               "কাক ঔষধ দিলে?")
    answer_question("她给了朋友钱",                            "给谁了钱?")

    # Assamese tokenizer regression tests
    print("\n--- Assamese tokenizer ---")
    answer_question("বৰষুণৰ বাবে খেল বাতিল হ'ল",             "খেল কিয় বাতিল হ'ল?")
    answer_question("তাই পৰীক্ষাত পাছ কৰিবলৈ কঠিনকৈ পঢ়িলে","তাই কিয় কঠিনকৈ পঢ়িলে?")

    print("\n=== NOW TRY YOUR OWN ===")
    interactive_demo()