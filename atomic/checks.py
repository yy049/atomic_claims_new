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


# ---------------------------------------------------------------- numbers
#
# The number check compares digits literally, so the ways a faithful rewrite may
# legitimately re-spell a number are normalised here, deterministically:
#   "1839-42" = "1839 to 1842"      "5 counties" = "five counties"
#   "1/4 of"  = "a quarter of"      "12/19/1998" = "December 19, 1998"
# List markers ("1: ...", "2) ...") and footnote marks ("libel.^1") are not numbers.

_YEAR_RANGE = re.compile(r"(?<![\d.,/-])(\d{4})\s?[-\u2013\u2014]\s?(\d{2})(?![.,]?\d|\s?[-\u2013\u2014/]\s?\d)")
_FRACTION = re.compile(r"(?<![\d/.,])(\d{1,2})/(\d{1,2})(?![\d/]|[.,]\d)")
_LIST_MARKER = re.compile(r"^\s*\(?\d{1,2}[.):]\s+(?=\S)")
_FOOTNOTE = re.compile(r"\^\d+")

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
_ORDINALS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
_FRACTION_WORDS = (
    (re.compile(r"\bthree[- ]quarters?\b"), "3/4"), (re.compile(r"\btwo[- ]thirds?\b"), "2/3"),
    (re.compile(r"\bquarters?\b"), "1/4"), (re.compile(r"\bhal(?:f|ves)\b"), "1/2"),
    (re.compile(r"\bthirds?\b"), "1/3"),
)
_MONTH_NAMES = ("january february march april may june july august september october november "
                "december").split()
_MONTHS = {name: i for i, name in enumerate(_MONTH_NAMES, 1)}
_MONTHS.update({name[:3]: i for name, i in list(_MONTHS.items())}, sept=9)
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
# A month only counts next to a day or year, so the verb "may" is never read as 5.
_MONTH_DATE = re.compile(
    rf"\b({_MONTH})\b\.?,?\s+\d|\d(?:st|nd|rd|th)?,?\s+(?:of\s+)?({_MONTH})\b")


def numbers(text):
    """Numbers written in digits, in canonical form."""
    text = _FOOTNOTE.sub(" ", _LIST_MARKER.sub("", text))
    found = set()

    def year_range(match):
        first, short = match.group(1), match.group(2)
        if int(short) <= int(first[2:]):       # "2019-12" is a month, not a range of years
            return match.group()
        found.update((first, first[:2] + short))
        return " "

    def fraction(match):
        found.add(f"{int(match.group(1))}/{int(match.group(2))}")
        return " "

    text = _FRACTION.sub(fraction, _YEAR_RANGE.sub(year_range, text))
    found.update(m.group().replace(",", "") for m in _NUMBER.finditer(text))
    return found


def spelled_numbers(text):
    """Numbers written in words, as the tokens numbers() would give for their digit form.

    Deliberately generous ("one of them" yields 1): it is only used to decide that a
    number is present, never to demand one.
    """
    text = text.lower()
    found = {value for pattern, value in _FRACTION_WORDS if pattern.search(text)}
    for match in _MONTH_DATE.finditer(text):
        found.add(str(_MONTHS[match.group(1) or match.group(2)]))
    words = re.findall(r"[a-z]+", text)
    i = 0
    while i < len(words):
        word, step = words[i], 1
        if word in _ORDINALS:
            found.add(str(_ORDINALS[word]))
        value = _TENS.get(word, _UNITS.get(word))
        if value is not None:
            if word in _TENS and i + 1 < len(words) and 0 < _UNITS.get(words[i + 1], 0) < 10:
                value, step = value + _UNITS[words[i + 1]], 2
            found.add(str(value))
            if i + step < len(words) and words[i + step] in _SCALES:
                found.add(str(value * _SCALES[words[i + step]]))
        i += step
    return found


def missing_numbers(sentence, claims_text):
    """Numbers of `sentence` that the claims state neither in digits nor in words."""
    return sorted(numbers(sentence) - numbers(claims_text) - spelled_numbers(claims_text))


def unsupported_numbers(claim, source):
    """Numbers of `claim` that `source` states neither in digits nor in words."""
    return sorted(numbers(claim) - numbers(source) - spelled_numbers(source))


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
