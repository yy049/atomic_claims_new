"""Dependency-free sentence segmentation.

Deliberately conservative: when unsure it does NOT split, because an over-long
unit is still decomposed correctly, while a sentence cut in half is not.
"""
import functools
import re

# Abbreviations that never end a sentence when followed by a capitalised word.
_ABBR = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "e.g", "i.e",
    "gen", "col", "lt", "sgt", "capt", "rev", "gov", "sen", "rep", "mt",
    "maj", "brig", "cmdr", "adm", "cpl", "pvt", "hon", "supt", "fr", "msgr",
    "cf", "al", "inc", "ltd", "corp", "bros", "u.s", "u.k", "u.n", "ph.d",
}
# Abbreviations that only block a split when a number follows ("No. 5", "Dec. 7").
_ABBR_BEFORE_DIGIT = {
    "no", "nos", "vol", "fig", "pp", "ca", "approx", "ch", "sec", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}


@functools.lru_cache(maxsize=None)
def _boundary(terminators):
    chars = re.escape(terminators)
    return re.compile(rf"([{chars}]+[\"')\]”’]*)\s+(?=[\"'(\[“‘]?[A-Z0-9])")


_DOTTED = re.compile(r"(?:[a-z]\.)+[a-z]?")
_BULLET = re.compile(r"^\s*(?:[-*•]+|\(?\d+[.)]+)\s+")
_BARE_MARKER = re.compile(r"\(\d{1,2}[.):]*|\d{1,2}\.?[):]+")   # "(3)", "3.)", "3:" but not "42."


_ROMAN = re.compile(r"[IVXLC]+\b")


def _is_false_boundary(before, punct, after):
    if not punct.startswith(".") or punct.startswith(".."):
        return False
    tokens = before.split()
    if not tokens:
        return True
    token = tokens[-1].lstrip("\"'([“‘")
    if len(token) == 1 and token.isalpha() and token != "I":
        return True  # initials: "J. K. Rowling", "Thomas A. Morris"; "World War I." ends a sentence
    token = token.lower()
    if token in _ABBR or _DOTTED.fullmatch(token):
        return True
    if token in _ABBR_BEFORE_DIGIT and (after[:1].isdigit() or _ROMAN.match(after)):
        return True  # "No. 5", "Vol. II"
    return False


def _inside_brackets(sentence, rest):
    """True if a "(" or "[" opened in `sentence` is only closed later: "(Up! Tour)"."""
    for opener, closer in ("()", "[]"):
        if sentence.count(opener) > sentence.count(closer) and closer in rest:
            return True
    return False


def _split_paragraph(text, terminators):
    sentences, start = [], 0
    for match in _boundary(terminators).finditer(text):
        if _is_false_boundary(text[start:match.start(1)], match.group(1), text[match.end():]):
            continue
        if _inside_brackets(text[start:match.end(1)], text[match.end():]):
            continue
        sentences.append(text[start:match.end(1)])
        start = match.end()
    sentences.append(text[start:])
    return sentences


def split_sentences(text, terminators=".!?"):
    """Split an answer into sentence units. Paragraph / list breaks always split.

    `terminators` are the characters that may end a sentence. Encyclopedic text
    (ASQA) should leave out "!", which there mostly belongs to titles ("Up! Tour").
    """
    sentences = []
    for line in re.split(r"[\r\n]+", text or ""):
        line = _BULLET.sub("", line)
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        for sentence in _split_paragraph(line, terminators):
            sentence = sentence.strip()
            if any(ch.isalnum() for ch in sentence) and not _BARE_MARKER.fullmatch(sentence):
                sentences.append(sentence)
    return sentences


def locate_spans(text, sentences):
    """Character span (start, end) of every sentence in `text`; None when not found.

    The sentences come from split_sentences(text): same tokens in the same order,
    but whitespace is collapsed and list markers are dropped, hence the tolerant search.
    """
    spans, pos = [], 0
    for sentence in sentences:
        pattern = r"\s+".join(re.escape(token) for token in sentence.split())
        match = re.compile(pattern).search(text, pos) if pattern else None
        if match:
            spans.append((match.start(), match.end()))
            pos = match.end()
        else:
            spans.append(None)
    return spans


def window(sentences, idx, budget, head=1):
    """Context around sentences[idx] within a char budget.

    Always keeps the opening sentence(s) (where entities are introduced) and the
    target, then grows outwards, preferring preceding context (antecedents).
    """
    if sum(len(s) + 1 for s in sentences) <= budget:
        return " ".join(sentences)
    chosen = set(range(min(head, len(sentences)))) | {idx}
    used = sum(len(sentences[i]) + 1 for i in chosen)
    lo, hi = idx - 1, idx + 1
    while lo >= 0 or hi < len(sentences):
        for pos in (lo, hi):
            if 0 <= pos < len(sentences) and pos not in chosen:
                if used + len(sentences[pos]) + 1 <= budget:
                    chosen.add(pos)
                    used += len(sentences[pos]) + 1
        lo, hi = lo - 1, hi + 1
    return " ".join(sentences[i] for i in sorted(chosen))
