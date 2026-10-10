"""Cheap deterministic checks that run before / alongside the NLI models."""
import re

_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_PRONOUN = re.compile(
    r"\b(?:he|she|they|him|them|his|her|hers|their|theirs|it|its|this|these|those"
    r"|the former|the latter)\b",
    re.IGNORECASE,
)
_CONJUNCTION = re.compile(
    r"\b(?:and|but|while|whereas|although|though|as well as|in addition|also)\b|;",
    re.IGNORECASE,
)
_DEFINITE_SUBJECT = re.compile(r"(?:The|This|That|These|Those)\s+[a-z]")
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an the of in on at to for by with from as is are was were be been being and or but "
    "that which who whom whose this these those it its he she they his her their has have had "
    "do does did not no than then so such into over under about after before during while".split()
)


def normalize(text):
    """SQuAD-style normalisation: lower-case, drop punctuation and articles."""
    text = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.lower())
    return " ".join(_ARTICLES.sub(" ", text).split())


def contains_term(text, term):
    term = normalize(term)
    return bool(term) and f" {term} " in f" {normalize(text)} "


def numbers(text):
    return {m.group().replace(",", "") for m in _NUMBER.finditer(text)}


def content_tokens(text):
    return {t for t in _WORD.findall(text.lower()) if t not in _STOPWORDS}


def jaccard(a, b):
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def form_flags(claim, max_words):
    """Reasons why a claim *might* be non-atomic or not self-contained."""
    flags = set()
    if len(claim.split()) > max_words:
        flags.add("long")
    if _CONJUNCTION.search(claim):
        flags.add("conjunction")
    if _PRONOUN.search(claim):
        flags.add("pronoun")
    if _DEFINITE_SUBJECT.match(claim):
        flags.add("definite_subject")  # "The film was ..." - which film?
    return flags


def term_groups_in(sentence, groups):
    """Alias groups (e.g. ASQA short answers) with at least one alias in `sentence`.

    Returns [(matched_alias, all_aliases), ...].
    """
    found = []
    for group in groups:
        for alias in group:
            if contains_term(sentence, alias):
                found.append((alias, list(group)))
                break
    return found
