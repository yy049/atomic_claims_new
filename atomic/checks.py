"""Cheap deterministic checks that run before / alongside the NLI models."""
import re

_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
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


_BROKEN_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}")


def broken_escape(text, source=""):
    """A literal "\\u0161" left in a claim: the model garbled a non-ASCII character.

    Not an error when the source itself contains such a sequence."""
    match = _BROKEN_ESCAPE.search(text)
    return bool(match) and not _BROKEN_ESCAPE.search(source)


def contains_term(text, term):
    term = normalize(term)
    return bool(term) and f" {term} " in f" {normalize(text)} "


def _stem(token):
    for suffix in ("ing", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[:-len(suffix)]
            break
    return token.rstrip("e") if len(token) > 3 else token


def term_present(text, term):
    """Is a term that must be kept (an ASQA short answer) still in `text`?

    A name must appear as written. A bare number may be re-spelled ("47th", "eleven").
    A longer phrase need not stay in one piece or keep its inflection - atomic claims
    split "the 1980s and 1990s", and "connecting" becomes "connects" - but every
    content word of it must still be there.
    """
    if contains_term(text, term):
        return True
    tokens = normalize(term).split()
    if len(tokens) == 1 and tokens[0].isdigit():
        return tokens[0] in numbers(text) | spelled_numbers(text)
    if len(tokens) >= 3:
        have = {_stem(token) for token in normalize(text).split()}
        return all(_stem(token) in have for token in tokens if token not in _STOPWORDS)
    return False


# ---------------------------------------------------------------- numbers
#
# The number check compares digits literally, so the ways a faithful rewrite may
# legitimately re-spell a number are normalised here, deterministically:
#   "1839-42" = "1839 to 1842"      "5 counties" = "five counties"
#   "1/4 of"  = "a quarter of"      "12/19/1998" = "December 19, 1998"
#   "the 60s" = "the 1960s"         "10k years"  = "10,000 years"
# Not numbers at all: list markers ("1: ...", "2.) ..."), footnote marks ("libel.^1")
# and digits inside names ("ELI5", "H2O", "CO2", "B12").

_LIST_MARKER = re.compile(r"^\s*\(?\d{1,2}[.):]+\s+(?=\S)")
_FOOTNOTE = re.compile(r"\^\d+")
_IN_NAME = re.compile(r"(?<=[^\W\d_])\d[\d.,]*")
_THOUSANDS_K = re.compile(r"(?<!\w)(?<!\d[.,])(\d+(?:\.\d+)?)[kK]\b")
_ROUND_PLURAL = re.compile(r"(?<!\w)(?<!\d[.,])(\d*0)'?s\b")          # 60s, 1960's, 1000s
_YEAR_RANGE = re.compile(
    r"(?<![\d.,/-])(\d{4})[-\u2013\u2014](\d{2})(?![\w^]|[.,]\d|[-\u2013\u2014/]\d)")
_FRACTION = re.compile(r"(?<![\d/.,])(\d{1,2})/(\d{1,2})(?![\d/]|[.,]\d)")
# "50,000" is one number; "November 10,1982" and "3,5" are two
_PLAIN_NUMBER = re.compile(
    r"(?<![\w.])\.\d+|\d{1,3}(?:,\d{3})+(?!\d|,\d)(?:\.\d+)?|\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<![\d,.])\d{1,3}(?:,\s?\d{3})+(?!\d|,\d)")     # also "11, 872"

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
_ORDINALS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
_DECADE_WORDS = {w[:-1] + "ies": f"{v}s" for w, v in _TENS.items()}       # thirties -> 30s
_PLURAL_SCALES = {w + "s": f"{v}s" for w, v in _SCALES.items()}           # thousands -> 1000s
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


def _decade_forms(token):
    """Other spellings of a decade: "1960s" -> {"60s"}, "60s" -> {"1960s", "2060s"}."""
    base = token[:-1]
    if len(base) == 4:
        return {base[2:] + "s"}
    if len(base) == 2:
        return {"19" + token, "20" + token}
    return set()


def numbers(text):
    """Numbers written in digits, in canonical form."""
    text = _IN_NAME.sub(" ", _FOOTNOTE.sub(" ", _LIST_MARKER.sub("", text)))
    found = set()

    def thousands(match):
        found.add(f"{float(match.group(1)) * 1000:g}")
        return " "

    def round_plural(match):
        found.add(match.group(1) + "s")
        return " "

    def year_range(match):
        first, short = match.group(1), match.group(2)
        if int(short) <= int(first[2:]):       # "2019-12" is a month, not a range of years
            return match.group()
        found.update((first, first[:2] + short))
        return " "

    def fraction(match):
        found.add(f"{int(match.group(1))}/{int(match.group(2))}")
        return " "

    for pattern, handler in ((_THOUSANDS_K, thousands), (_ROUND_PLURAL, round_plural),
                             (_YEAR_RANGE, year_range), (_FRACTION, fraction)):
        text = pattern.sub(handler, text)
    for match in _PLAIN_NUMBER.finditer(text):
        token = match.group().replace(",", "")
        found.add("0" + token if token.startswith(".") else token)
    return found


def spelled_numbers(text):
    """Numbers the text states in another spelling than numbers() reports: in words
    ("five", "thirties", "a quarter", "December 19"), as the other form of a decade,
    or inside a name ("TF37").

    Deliberately generous ("one of them" yields 1): it is only used to decide that a
    number is present, never to demand one.
    """
    found = {match.group().rstrip(".,").replace(",", "") for match in _IN_NAME.finditer(text)}
    for match in _THOUSANDS.finditer(text):     # "11, 872 mm" backs up "11,872 mm" and vice versa
        groups = re.findall(r"\d+", match.group())
        found |= {"".join(groups), *groups}
    for token in numbers(text):       # "TF37" backs up "Task Force 37", "the 60s" "the 1960s"
        if token.endswith("s"):
            found |= _decade_forms(token)
    text = text.lower()
    found |= {value for pattern, value in _FRACTION_WORDS if pattern.search(text)}
    for match in _MONTH_DATE.finditer(text):
        found.add(str(_MONTHS[match.group(1) or match.group(2)]))
    words = re.findall(r"[a-z]+", text)
    i = 0
    while i < len(words):
        word, step = words[i], 1
        if word in _ORDINALS:
            found.add(str(_ORDINALS[word]))
        if word in _DECADE_WORDS:
            found |= {_DECADE_WORDS[word]} | _decade_forms(_DECADE_WORDS[word])
        if word in _PLURAL_SCALES:
            found.add(_PLURAL_SCALES[word])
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


def overlap(a, b):
    """Share of the content words of the shorter text that the other text has too."""
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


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
