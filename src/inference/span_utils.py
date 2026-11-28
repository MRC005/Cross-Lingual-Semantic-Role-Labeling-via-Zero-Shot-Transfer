"""
span_utils.py — Offset-based span reconstruction for token-classification output.

Replaces script-specific subword merging rules: consecutive pieces with the same
role are merged when only whitespace separates them in the original sentence,
and the span text is read back from the sentence itself. For whitespace-delimited
scripts the span is widened to whole words; CJK spans are kept as predicted.
"""


def _is_cjk(ch):
    return 0x2E80 <= ord(ch) <= 0x9FFF


def offset_merge(pipe, sentence):
    """Run `pipe` (aggregation_strategy='simple') and return merged role spans."""
    groups = []
    for tok in pipe(sentence):
        start, end, label = tok["start"], tok["end"], tok["entity_group"]
        if start is None or end is None or end <= start:
            continue
        if (groups and groups[-1]["entity_group"] == label
                and not sentence[groups[-1]["end"]:start].strip()):
            groups[-1]["end"] = end
        else:
            groups.append({"start": start, "end": end, "entity_group": label,
                           "score": float(tok["score"])})

    merged = []
    for g in groups:
        s, e = g["start"], g["end"]
        while s < len(sentence) and sentence[s].isspace():
            s += 1
        if s >= e:
            continue
        if not _is_cjk(sentence[s]):
            while s > 0 and not sentence[s - 1].isspace():
                s -= 1
            while e < len(sentence) and not sentence[e].isspace():
                e += 1
        word = sentence[s:e].strip()
        # whole-word widening can make neighbouring groups identical: keep one
        if merged and merged[-1]["word"] == word:
            continue
        merged.append({"word": word, "entity_group": g["entity_group"], "score": g["score"]})
    return merged
