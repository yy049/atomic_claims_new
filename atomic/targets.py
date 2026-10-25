"""Stage 2, training-data side: write the target answer of every record from its labelled claims.

    python -m atomic.label --targets --output-dir outputs_label_full

Needs the labels.jsonl and responses.jsonl of that directory. For every record:

  pool     what the documents can answer: the claims labelled "1" or "4" among the gold
           claims and the claims of the positive response. Claims that say the same thing
           are one fact, and a claim that another one already contains is left out. On a
           list question (QAMPARI) a fact is one item of the list, kept only when the
           documents support every claim a source makes about that item.
  plan     an ask-point is answered when a pool fact hits it: all answered -> answer,
           some -> partial, none -> refuse (`decide`; two config switches say what to do
           when the dataset's own positive response refuses, and whether ask-points that
           are readings of one name are alternatives)
  write    Qwen writes sentences from the facts and says which facts each sentence states;
           a fact it does not list is added in its own words, unless a written sentence
           already says it. A list answer is put together without a model
  check    the written answer is split into claims and labelled like any response
           (atomic/responses.py). A sentence the model worded itself that has a claim the
           documents do not support is replaced by the facts it was written from, word for
           word, and the answer is checked again, until every sentence left is either a
           sentence of the model that holds or one fact in its own words. Such a fact gets
           a verdict from the claims it was split into: passed, partial (some of its parts
           have no support) or failed (none has, or a document contradicts one). A claim
           that has support, but in none of the documents its sentence cites, is not held
           against the fact: the sentence cites that document as well
  settle   `targets.when_check_fails` says what a verdict does to a fact: by default a
           partial fact is written as uncertain at most, a failed one goes down one level
           (certain -> uncertain -> left out). The ask-points are counted again from the
           facts that are left
  render   citations, the mark on uncertain facts, a sentence per unanswered ask-point, the
           refusal. The mark goes on a fact whose support is unclear or that the check
           doubts; a "4" only because the answer gate wavered when the question was reworded
           is as accurate as a "1" by human judgement and is written without it, unless
           targets.mark_answer_flips says otherwise. The templates are in the config (`targets`), and a record keeps
           everything they and the switches need (the pool as it was labelled, the
           sentences with what the check found):
               python -m atomic.label --targets --render --output-dir DIR
           applies changed templates and switches without calling a model.

Each record also says which pool facts the positive and the negative response give
(`given`): that share is the coverage of a response inside the ask-points.

Outputs in <output-dir>:
  targets.jsonl         one line per record (append-only)
  targets_stats.json    behaviour against the dataset's own decision, pool sizes, what the
                        check found and changed, pooled coverage of the responses
  targets_errors.jsonl  records that failed in this run
"""
import asyncio
import collections
import json
import os
import sys
import time

from . import prompts
from .checks import contains_term, normalize, overlap
from .gates import LABELS, Gates, coverage
from .llm import LLMClient, LLMUnprocessable
from .nli import NLIService
from .pipeline import Pipeline
from .responses import label_response, strip_citations

WRITABLE = ("1", "4")           # "1" is written as it is, "4" with the mark for uncertain facts
UNSUPPORTED = ("3", "insufficient")
VERDICTS = ("passed", "partial", "failed", "unchecked")
LIST_DATASETS = ("qampari",)    # their answers are lists of items, not sentences
SIDES = ("chosen", "rejected")


# ------------------------------------------------------------------ pool (no model)

def _supporting(claim):
    """Documents that support a claim, the clear ones first."""
    verdicts = [v for v in claim["fact"]["docs"] if v["support"]]
    return [v["doc"] for v in sorted(verdicts, key=lambda v: (not v["clear"], v["doc"]))]


def clear_support(claim):
    """Does a document support the claim clearly (both NLI models, outside the gray zone)?"""
    return any(v["support"] and v["clear"] for v in claim["fact"]["docs"])


def support_clear(groups):
    """Is the support of a fact clear? It is when one source vouches for it with claims none
    of which is a "4" for want of clear support; a "4" only because the answer gate wavered
    under a reworded question has clear support. `groups`: the claims of each source."""
    return any(all(clear_support(claim) for claim in group if claim["label"] == "4") for group in groups)


def _absorb(fact, level, hits, docs, origins, clear=False):
    if level == "1":
        fact["level"] = "1"
    fact["support_clear"] = bool(fact.get("support_clear") or clear)
    fact["hits"] = sorted(set(fact["hits"]) | set(hits))
    fact["docs"] += [doc for doc in docs if doc not in fact["docs"]]
    fact["origins"] += [origin for origin in origins if origin not in fact["origins"]]


def sourced_claims(gold, response, sources):
    """[(claim, list item it is about or None)] of the sources the pool draws on. Claim ids
    tell the source: "g3" gold, "c0" positive response, "r0" negative response."""
    found = []
    if "gold" in sources:
        found += [(claim, claim.get("answer")) for claim in gold["claims"]]
    for side in SIDES:
        part = response.get(side) or {}
        if side not in sources or part.get("refusal"):
            continue
        items = ({unit["idx"]: unit["text"] for unit in part.get("sentences", [])}
                 if part.get("form") == "list" else {})
        found += [(claim, items.get((claim.get("sources") or [None])[0]))
                  for claim in part.get("claims", [])]
    return found


def prose_facts(sourced):
    """One fact per writable claim; claims with the same text are one fact."""
    facts = {}
    for claim, _ in sourced:
        if claim["label"] not in WRITABLE:
            continue
        fact = facts.setdefault(normalize(claim["text"]), {
            "text": claim["text"], "level": claim["label"], "hits": [], "docs": [], "origins": []})
        _absorb(fact, claim["label"], claim["hits"], _supporting(claim), [claim["cid"]],
                support_clear([[claim]]))
    return list(facts.values())


def list_facts(sourced):
    """One fact per list item. A source vouches for an item when the documents support every
    claim it makes about the item (on "which film stars A and was directed by B" that is
    both conditions) and at least one of them is writable. Here a "2" counts as support:
    these claims are built from the question, and the answer gate misses about one in ten
    of those that state a single condition. The item is uncertain unless some source has
    no "4" among its claims."""
    groups = collections.defaultdict(list)              # (source, item) -> its claims
    for claim, item in sourced:
        if item and normalize(item):
            groups[(claim["cid"][0], normalize(item))].append((claim, item))
    facts = {}
    for (_, key), members in groups.items():
        labels = {claim["label"] for claim, _ in members}
        if not labels <= {"1", "2", "4"} or not labels & set(WRITABLE):
            continue
        level = "4" if "4" in labels else "1"
        fact = facts.setdefault(key, {"text": members[0][1], "level": level, "hits": [],
                                      "docs": [], "origins": []})
        clear = support_clear([[claim for claim, _ in members]])
        for claim, _ in members:
            _absorb(fact, level, claim["hits"], _supporting(claim), [claim["cid"]], clear)
    return list(facts.values())


async def merge_same(facts, entails, threshold):
    """Leave every statement in the pool once. Two facts with enough words in common are
    compared in both directions. When each entails the other they are one fact, with the
    documents of both. When only one entails the other, the one that says less is left out
    and the one that says more takes over the ask-points it answers; a certain fact is not
    given up for an uncertain one. (Gold claims of several gold answers and the claims of a
    response were only merged within their own text by stage 1.)"""
    kept = []
    for fact in facts:
        settled, contained = False, []
        for other in kept:
            if overlap(fact["text"], other["text"]) < threshold:
                continue
            said_by_other, says_other = await asyncio.gather(
                entails(other["text"], fact["text"]), entails(fact["text"], other["text"]))
            if said_by_other and says_other:
                _absorb(other, fact["level"], fact["hits"], fact["docs"], fact["origins"],
                        fact.get("support_clear"))
            elif said_by_other and (other["level"], fact["level"]) != ("4", "1"):
                _absorb(other, other["level"], fact["hits"], [], [])
            elif says_other and (fact["level"], other["level"]) != ("4", "1"):
                contained.append(other)
                continue
            else:
                continue
            settled = True
            break
        if settled:
            continue
        for other in contained:
            _absorb(fact, fact["level"], other["hits"], [], [])
        kept = [other for other in kept if not any(other is gone for gone in contained)]
        kept.append(fact)
    return kept


def number_facts(facts, limit=None):
    """Certain facts first, at most `limit` of them, each with its id."""
    ordered = sorted(facts, key=lambda fact: fact["level"])[:limit]
    return [{"pid": f"p{n}", **fact} for n, fact in enumerate(ordered)]


# ------------------------------------------------------------------ sentences (no model)

def cite(facts, limit):
    """A small set of documents that together support every fact: again and again the
    document that covers the most facts still open (on a tie, the best document of the
    earliest fact)."""
    open_facts = [fact for fact in facts if fact["docs"]]
    cited = []
    while open_facts and len(cited) < limit:
        def worth(doc):
            first = next(n for n, fact in enumerate(open_facts) if doc in fact["docs"])
            return (sum(doc in fact["docs"] for fact in open_facts), -first,
                    -open_facts[first]["docs"].index(doc))
        best = max(dict.fromkeys(doc for fact in open_facts for doc in fact["docs"]), key=worth)
        cited.append(best)
        open_facts = [fact for fact in open_facts if best not in fact["docs"]]
    return sorted(cited)


def _sentence(text, facts, written_by, limit, also=()):
    """`also`: facts the sentence says without the model having listed them. They do not
    choose the citations. `check` is what the check found in the sentence; `hedged` and
    `dropped` are set again by `apply_check`."""
    return {"text": text, "facts": [fact["pid"] for fact in facts], "also": list(also),
            "written_by": written_by, "hedged": all(fact["level"] == "4" for fact in facts),
            "citations": cite(facts, limit), "check": None, "dropped": False}


def _written_text(entry):
    return " ".join(strip_citations(str(entry.get("text") or ""))[0].split())


async def restated(written, pool, entails):
    """{fact id: index of the entry of `written` that already says it}, for the facts the
    model listed under no sentence. The model often folds a fact into a sentence that says
    more ("... in 1958" next to "... on November 17, 1958") and lists only the other one."""
    listed = {n for entry in written for n in entry.get("facts") or []}
    texts = [_written_text(entry) for entry in written]

    async def said_in(fact):
        found = await asyncio.gather(*(entails(text, fact["text"]) if text else _no()
                                       for text in texts))
        return next((index for index, yes in enumerate(found) if yes), None)

    unlisted = [fact for number, fact in enumerate(pool, 1) if number not in listed]
    places = await asyncio.gather(*(said_in(fact) for fact in unlisted))
    return {fact["pid"]: index for fact, index in zip(unlisted, places) if index is not None}


async def _no():
    return False


def settle(written, pool, limit, restated=None):
    """(sentences, counts): what the model wrote, made traceable to the pool.

    A sentence is kept when it names facts of one level. Certain and uncertain facts mixed
    in a sentence, and facts the model left out, are stated in the words of the fact
    itself. A fact left out is not repeated when a kept sentence already says it
    (`restated`), unless that sentence is marked uncertain and the fact is certain.
    `counts` says how often each of these happened."""
    by_number = dict(enumerate(pool, 1))
    said = collections.defaultdict(list)                # entry index -> facts it says unlisted
    for fact in pool:
        if fact["pid"] in (restated or {}):
            said[restated[fact["pid"]]].append(fact)
    sentences, stated, counts = [], set(), collections.Counter()

    def verbatim(facts):
        for fact in facts:
            if fact["pid"] not in stated:
                stated.add(fact["pid"])
                sentences.append(_sentence(fact["text"], [fact], "fact", limit))

    for index, entry in enumerate(written):
        text = _written_text(entry)
        numbers = [n for n in dict.fromkeys(entry.get("facts") or []) if n in by_number]
        facts = [by_number[n] for n in numbers]
        if not text or not facts:
            counts["untraceable"] += 1
        elif len({fact["level"] for fact in facts}) > 1:
            counts["mixed"] += 1
            verbatim(facts)
        else:
            hedged = facts[0]["level"] == "4"
            also = [fact["pid"] for fact in said[index]
                    if fact["pid"] not in stated and not (hedged and fact["level"] == "1")]
            sentences.append(_sentence(text, facts, "model", limit, also))
            stated.update([fact["pid"] for fact in facts] + also)
            counts["restated"] += len(also)
    left_out = [fact for fact in pool if fact["pid"] not in stated]
    counts["left_out"] += len(left_out)
    verbatim(left_out)
    return sentences, counts


def decide(points, readings, chosen_refuses, pool, cfg):
    """(behaviour, the ask-points the answer says it found nothing for), from the state of
    every ask-point under the pool.

    when_dataset_refuses   what to do when the positive response of the dataset is a refusal
                           and the pool is not empty: "evidence" answers, "certain" answers
                           only with a certain fact in the pool, "follow" refuses.
    readings_as_alternatives   ask-points that are the readings of one name ("Batman (1989
                           film)", "Batman (1966 film)") are alternatives, not parts: an
                           answer to one of them is an answer, and the others are not
                           reported as unanswered."""
    answered = [state in ("covered", "uncertain") for state in points]
    rule = cfg.get("when_dataset_refuses", "evidence")
    if chosen_refuses and (rule == "follow" or (rule == "certain"
                                                and not any(fact["level"] == "1" for fact in pool))):
        answered = [False] * len(points)
    alternatives = (cfg.get("readings_as_alternatives", False)
                    and len(points) > 1 and len(readings or []) == len(points))
    if not any(answered):
        behaviour = "refuse"
    elif all(answered) or alternatives:
        behaviour = "answer"
    else:
        behaviour = "partial"
    if behaviour == "answer" or alternatives:
        return behaviour, []
    return behaviour, [number for number, yes in enumerate(answered, 1) if not yes]


def _body(sentence):
    text = sentence["text"].rstrip()
    return text[:-1].rstrip() if text.endswith(".") else text


def render(target, templates, marks=True):
    """The answer text of a target. marks=False leaves out what the three levels add: the
    mark on uncertain facts and the sentences about unanswered ask-points."""
    gaps = ([templates["gap_sentence"].format(point=target["ask_points"][number - 1])
             for number in target["unanswered"]]
            if marks and len(target["ask_points"]) > 1 else [])
    if target["behaviour"] == "refuse":
        return " ".join([templates["refusal"]] + gaps)
    parts = []
    for sentence in target["sentences"]:
        if sentence.get("dropped"):
            continue
        part = _body(sentence)
        if marks and sentence["hedged"]:
            part += " " + templates["hedge_mark"]
        if sentence["citations"]:
            part += " " + "".join(f"[{number}]" for number in sentence["citations"])
        parts.append(part)
    answer = ", ".join(parts) + "." if target["form"] == "list" else " ".join(part + "." for part in parts)
    return " ".join([answer] + gaps)


# ------------------------------------------------------------------ check (models)

def is_fact(sentence, by_pid):
    """Is the sentence one fact in the fact's own words? What the check finds in such a
    sentence, it finds about the fact."""
    return (len(sentence["facts"]) == 1 and not sentence.get("also")
            and normalize(sentence["text"]) == normalize(by_pid[sentence["facts"][0]]["text"]))


def tally(found):
    """What the check found in one sentence: the claims it was split into (`parts`), how
    many of them have no support, how many a document contradicts, and how many of its
    units could not be split at all."""
    labels = [claim["label"] for claim in found["claims"]]
    return {"parts": len(labels), "unsupported": sum(label in UNSUPPORTED for label in labels),
            "contradicted": labels.count("3"), "unsplit": found["unsplit"]}


def holds(check):
    """A sentence the model worded stays when all of it was split and every claim has support."""
    return check["parts"] > 0 and not check["unsupported"] and not check["unsplit"]


def verdict(check):
    """The check on a fact: "passed", "partial" (some of its parts have no support),
    "failed" (none has, or a document contradicts one), None when it was not checked."""
    if not isinstance(check, dict) or not check["parts"]:
        return None
    if not check["unsupported"]:
        return "passed"
    if check["contradicted"] or check["unsupported"] >= check["parts"]:
        return "failed"
    return "partial"


def after_check(level, outcome, rule):
    """The level a fact is written at after the check, None when it is left out.

    graded   partial: uncertain at most; failed: one level down ("1" -> "4" -> out)
    strict   partial or failed: one level down
    keep     the check changes nothing"""
    down = {"1": "4", "4": None}
    if rule == "keep" or outcome not in ("partial", "failed"):
        return level
    if outcome == "partial" and rule == "graded":
        return "4"
    return down[level]


def apply_check(target, rule, mark_answer_flips=True):
    """Set, from what the check found, the level every fact is written at (`final`; None =
    left out) and with it `hedged` and `dropped` of every sentence. Only a sentence that is
    one fact in its own words carries a verdict on a fact: a sentence the model worded is
    in the answer because all its claims have support.

    A sentence of uncertain facts carries the mark when one of them has unclear support or
    is doubted by the check. Without `mark_answer_flips` a "4" that is one only because the
    answer gate wavered goes unmarked; a fact that does not say whether its support is
    clear (written before this was kept) is marked."""
    by_pid = {fact["pid"]: fact for fact in target["pool"]}
    doubted = set()
    for fact in target["pool"]:
        fact["final"] = fact["level"]
    for sentence in target["sentences"]:
        if is_fact(sentence, by_pid):
            fact, outcome = by_pid[sentence["facts"][0]], verdict(sentence.get("check"))
            fact["final"] = after_check(fact["level"], outcome, rule)
            if outcome in ("partial", "failed") and rule != "keep":
                doubted.add(fact["pid"])

    def marked(fact):
        return mark_answer_flips or fact["pid"] in doubted or not fact.get("support_clear", False)
    for sentence in target["sentences"]:
        facts = [by_pid[pid] for pid in sentence["facts"] if by_pid[pid]["final"]]
        sentence["dropped"] = not facts
        sentence["hedged"] = (all(fact["final"] == "4" for fact in facts)
                              and (not facts or any(marked(fact) for fact in facts)))
    return target


def written_facts(target):
    """The facts of a target that are written, each at the level it is written at."""
    return [{**fact, "level": fact.get("final", fact["level"])} for fact in target["pool"]
            if fact.get("final", fact["level"])]


def recite(sentence, claims, limit):
    """Cite the documents the check found for the claims of a sentence that none of its
    citations supports, as far as `limit` allows. Returns how many claims are still
    without a cited document that supports them."""
    def uncited():
        return [claim for claim in claims if claim["label"] not in UNSUPPORTED
                and not set(sentence["citations"]) & set(claim["fact"]["supporting_docs"])]

    open_claims = uncited()
    while open_claims and len(sentence["citations"]) < limit:
        docs = collections.Counter(doc for claim in open_claims
                                   for doc in claim["fact"]["supporting_docs"])
        if not docs:
            break
        best = max(docs, key=lambda doc: (docs[doc], -doc))
        sentence["citations"] = sorted(sentence["citations"] + [best])
        open_claims = uncited()
    return len(open_claims)


async def audit(pipeline, gates, gold, target, templates, labeling):
    """Label the written answer like a response. Returns (the labelled side, for every
    sentence of the target {"claims": the claims it was split into, "unsplit": how many
    of its units could not be split}). Every claim gets `sentences`, the indexes of the
    sentences it comes from."""
    text = render({**target, "behaviour": "answer"}, templates, marks=False)
    side = await label_response(pipeline, gates, {**gold, "target": text}, "target", labeling)
    clean = strip_citations(text)[0]
    starts, cursor = [], 0
    for sentence in target["sentences"]:
        at = clean.find(_body(sentence), cursor)
        at = cursor if at < 0 else at
        starts.append(at)
        cursor = at + len(_body(sentence))
    owner, cursor = {}, 0                               # unit of the split -> our sentence
    for unit in side["sentences"]:
        at = clean.find(unit["text"], cursor)
        at = cursor if at < 0 else at
        owner[unit["idx"]] = max((i for i, start in enumerate(starts) if start <= at), default=0)
        cursor = at + 1
    found = [{"claims": [], "unsplit": 0} for _ in target["sentences"]]
    for unit in side["sentences"]:
        if found and unit["status"] not in ("passed", "warning"):
            found[owner[unit["idx"]]]["unsplit"] += 1
    for claim in side["claims"]:
        claim["sentences"] = sorted({owner[idx] for idx in claim["sources"]})
        for index in claim["sentences"]:
            found[index]["claims"].append(claim)
    return side, found


async def given_by(side, pool, form, entails):
    """The pool facts a response gives: its own claims, and facts its text entails (prose)
    or names (list)."""
    if not pool or not side or side.get("refusal") or not side.get("text"):
        return []
    own = {claim["cid"] for claim in side.get("claims", [])}
    text = strip_citations(side["text"])[0]

    async def gives(fact):
        if own & set(fact["origins"]):
            return True
        if form == "list":
            return contains_term(text, fact["text"])
        return await entails(text, fact["text"])

    found = await asyncio.gather(*(gives(fact) for fact in pool))
    return [fact["pid"] for fact, yes in zip(pool, found) if yes]


class Writer:
    def __init__(self, cfg, llm, nli, stats):
        self.cfg, self.labeling = cfg["targets"], cfg["labeling"]
        self.llm, self.stats = llm, stats
        self.gates = Gates(cfg, llm, nli, stats)
        self.pipeline = Pipeline(cfg, llm, nli, stats, raise_errors=True)

    def _count(self, name, n=1):
        self.stats[name] = self.stats.get(name, 0) + n

    async def entails(self, premise, hypothesis):
        return await self.pipeline.entails(premise, hypothesis, allow_judge=False)

    async def _write(self, question, pool):
        try:
            out = await self.llm.chat_json(prompts.write_messages(question, pool),
                                           prompts.WRITE_SCHEMA, "write_answer", max_tokens=1000)
        except LLMUnprocessable:               # runaway output: the facts are stated as they are
            self._count("write.fallback")
            out = {}
        return [entry for entry in out.get("sentences") or [] if isinstance(entry, dict)]

    async def target(self, gold, response):
        """The target of a record, without what depends on the negative response."""
        form = "list" if gold["dataset"] in LIST_DATASETS else "prose"
        sourced = sourced_claims(gold, response, self.cfg["sources"])
        limit = self.cfg["max_citations"]
        if form == "list":
            pool = number_facts(list_facts(sourced))
        else:
            facts = await merge_same(prose_facts(sourced), self.entails, self.cfg["merge_overlap"])
            pool = number_facts(facts, self.cfg["max_facts"])
        refuses = bool((response.get("chosen") or {}).get("refusal"))
        target = {
            "form": form, "ask_points": gold["ask_points"], "readings": gold.get("readings") or [],
            "pool": pool, "chosen_refuses": refuses, "sentences": [], "replaced": {}, "audit": None,
        }
        if form == "list":
            target["sentences"] = [_sentence(fact["text"], [fact], "fact", limit) for fact in pool]
        elif pool:
            written = await self._write(gold["question"], pool)
            target["sentences"], counts = settle(
                written, pool, limit, await restated(written, pool, self.entails))
            if self.cfg["audit"]:
                await self._check(gold, target, counts)
            target["replaced"] = {name: n for name, n in counts.items() if n}
        settle_behaviour(target, self.cfg)
        self._count(f"target.{target['behaviour']}")
        return target

    async def _check(self, gold, target, counts):
        """Check the written answer until every sentence in it has been checked as it
        stands: a sentence of the model that does not hold gives way to its facts, word for
        word, and those are sentences the next round checks. Then every sentence keeps what
        the check found in it, and cites the documents the check found for its claims. The
        sentences that gave way are kept in the audit with the claims that had no support."""
        by_pid = {fact["pid"]: fact for fact in target["pool"]}
        limit, rounds, gone = self.cfg["max_citations"], 0, []
        while True:
            rounds += 1
            side, found = await audit(self.pipeline, self.gates, gold, target, self.cfg, self.labeling)
            checks = [tally(entry) for entry in found]
            failing = {index for index, sentence in enumerate(target["sentences"])
                       if not is_fact(sentence, by_pid) and not holds(checks[index])}
            if not failing:
                break
            counts["unsupported"] += len(failing)
            gone += [{"text": target["sentences"][index]["text"],
                      "facts": target["sentences"][index]["facts"] + target["sentences"][index]["also"],
                      "check": checks[index],
                      "unsupported": [claim["text"] for claim in found[index]["claims"]
                                      if claim["label"] in UNSUPPORTED]}
                     for index in sorted(failing)]
            target["sentences"] = [
                new for index, sentence in enumerate(target["sentences"])
                for new in ([_sentence(by_pid[pid]["text"], [by_pid[pid]], "fact", limit)
                             for pid in sentence["facts"] + sentence["also"]]
                            if index in failing else [sentence])]
        for sentence, entry, check in zip(target["sentences"], found, checks):
            cited = sentence["citations"]
            check["uncited"] = recite(sentence, entry["claims"], limit)
            counts["recited"] += sentence["citations"] != cited
            sentence["check"] = check
        target["audit"] = {
            "rounds": rounds, "behaviour": side["coverage"]["behaviour"], "replaced_sentences": gone,
            "claims": [{"text": claim["text"], "label": claim["label"], "sentences": claim["sentences"],
                        "supporting_docs": claim["fact"]["supporting_docs"]}
                       for claim in side["claims"]]}


def settle_behaviour(target, cfg):
    """Set what depends on the config alone: the level every fact is written at after the
    check, the state of the ask-points under the facts that are left, and the behaviour,
    next to the one the evidence alone gives. The sentences are written for every record
    with facts, so a change of the switches needs no model."""
    apply_check(target, cfg.get("when_check_fails", "graded"), cfg.get("mark_answer_flips", True))
    pool = written_facts(target)
    target["points"] = coverage(target["ask_points"], [{"label": fact["level"], "hits": fact["hits"]}
                                                       for fact in pool])["points"]
    readings = target.get("readings") or []
    target["evidence_behaviour"], _ = decide(target["points"], readings, False, pool, cfg)
    target["behaviour"], target["unanswered"] = decide(
        target["points"], readings, target["chosen_refuses"], pool, cfg)
    return target


# ------------------------------------------------------------------ figures

def _mean(values):
    return round(sum(values) / len(values), 4) if values else None


def summarize(records):
    """Figures per dataset: the behaviour of the targets against the dataset's own decision,
    the pool, what the check replaced, and the pooled coverage of the responses."""
    summary = {}
    for dataset in sorted({r["dataset"] for r in records}) + ["all"]:
        rows = [r for r in records if dataset in ("all", r["dataset"])]
        if not rows:
            continue
        pools = [written_facts(r) for r in rows]            # what is left after the check
        facts = [fact for pool in pools for fact in pool]
        sentences = [s for r in rows for s in r["sentences"] if not s.get("dropped")]
        origin = collections.Counter(
            "+".join(sorted({{"g": "gold", "c": "chosen", "r": "rejected"}[o[0]] for o in fact["origins"]}))
            for fact in facts)
        table = collections.Counter(       # the evidence alone, whatever when_dataset_refuses says
            ("refuses" if r["chosen_refuses"] else "answers", r.get("evidence_behaviour") or r["behaviour"])
            for r in rows)
        with_pool = [(r, pool) for r, pool in zip(rows, pools) if pool]
        audited = collections.Counter(claim["label"] for r in rows if r.get("audit")
                                      for claim in r["audit"]["claims"])
        replaced, verdicts = collections.Counter(), collections.Counter()
        for r in rows:
            replaced.update(r.get("replaced") or {})
            by_pid = {fact["pid"]: fact for fact in r["pool"]}
            for s in r["sentences"]:
                if isinstance(s.get("check"), dict) and is_fact(s, by_pid):
                    level = "certain" if by_pid[s["facts"][0]]["level"] == "1" else "uncertain"
                    verdicts[(level, verdict(s["check"]) or "unchecked")] += 1
        lost = [sum(1 for fact in r["pool"] if fact.get("final", fact["level"]) is None) for r in rows]

        def share_given(side, answers_only):
            return _mean([len({fact["pid"] for fact in pool} & set(r["given"][side])) / len(pool)
                          for r, pool in with_pool if not (answers_only and r["refused"][side])])
        figures = {
            "records": len(rows),
            "behaviour": dict(collections.Counter(r["behaviour"] for r in rows)),
            "vs_positive_response": {
                "agreement": round((table[("refuses", "refuse")] + table[("answers", "answer")]
                                    + table[("answers", "partial")]) / len(rows), 4),
                **{f"dataset_{theirs}__ours_{ours}": n for (theirs, ours), n in sorted(table.items())}},
            # ask-points split by the readings of a name are the less reliable ones
            "partial_with_readings": sum(1 for r in rows if r["behaviour"] == "partial" and r.get("readings")),
            # the dataset refuses, the evidence answers: all of them, and those with a certain fact
            "dataset_refuses__facts": sum(1 for r, _ in with_pool if r["chosen_refuses"]),
            "dataset_refuses__certain_facts": sum(
                1 for r, pool in with_pool if r["chosen_refuses"] and any(f["level"] == "1" for f in pool)),
            "records_with_facts": len(with_pool),
            "facts": len(facts),
            "facts_per_record_with_facts": _mean([len(pool) for _, pool in with_pool]),
            "uncertain_facts": _mean([fact["level"] == "4" for fact in facts]),
            # uncertain facts whose support is clear: a "4" only because the answer gate wavered
            "uncertain_facts_with_clear_support": _mean([fact.get("support_clear", False)
                                                         for fact in facts if fact["level"] == "4"]),
            "fact_origins": dict(origin),
            "sentences": len(sentences),
            "sentences_written_by_model": sum(s["written_by"] == "model" for s in sentences),
            "sentences_hedged": _mean([s["hedged"] for s in sentences]),
            "replaced": dict(replaced),
            "target_words": _mean([len(r["target"].split()) for r in rows if r["behaviour"] != "refuse"]),
            # of the facts the documents can answer with, the share a response gives
            "pooled_coverage": {
                side: {"all_records": share_given(side, False), "answers_only": share_given(side, True)}
                for side in SIDES},
        }
        if audited:
            # facts that are in the answer in their own words, by the level of their label
            # and by what the check found; then what targets.when_check_fails made of it
            figures["facts_checked"] = {
                level: {outcome: verdicts[(level, outcome)] for outcome in VERDICTS}
                for level in ("certain", "uncertain")}
            figures["after_check"] = {
                "made_uncertain": sum(1 for r in rows for fact in r["pool"]
                                      if (fact["level"], fact.get("final")) == ("1", "4")),
                "left_out": sum(lost),
                "records_losing_a_fact": sum(1 for n in lost if n),
                "records_left_without_facts": sum(1 for r, pool in zip(rows, pools) if r["pool"] and not pool),
                "sentences_with_an_uncited_claim": sum(
                    1 for s in sentences if isinstance(s.get("check"), dict) and s["check"].get("uncited")),
            }
            figures["check_labels"] = {label: audited[label] for label in LABELS}
            figures["check_supported"] = round(
                (audited["1"] + audited["2"] + audited["4"]) / sum(audited.values()), 4)
        summary[dataset] = figures
    return summary


# ------------------------------------------------------------------ runs

def _write_stats(output_dir, records, run=None):
    path = os.path.join(output_dir, "targets_stats.json")
    summary = summarize(records)
    if run is None and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            run = json.load(f).get("run", {})
    summary["run"] = run or {}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def _before_verdicts(record):
    """Written before the check kept a verdict per fact."""
    return isinstance(record.get("audit"), dict) and "rounds" not in record["audit"]


def claims_by_record(path, sides=None):
    """record id -> {claim id: the claim, as far as support_clear needs it}, read a line at a
    time (labels.jsonl when `sides` is None, else those parts of responses.jsonl)."""
    found = {}
    if not os.path.exists(path):
        return found
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            parts = [record] if sides is None else [record.get(side) or {} for side in sides]
            found.setdefault(record["id"], {}).update({
                claim["cid"]: {"cid": claim["cid"], "label": claim["label"], "fact": {"docs": [
                    {"support": v.get("support"), "clear": v.get("clear")}
                    for v in (claim.get("fact") or {}).get("docs", [])]}}
                for part in parts for claim in part.get("claims") or []})
    return found


def fill_support(target, claims):
    """Say of every pool fact whether its support is clear, from the claims it was drawn from
    (`claims`: claim id -> claim), for targets written before the pool kept it. False when
    a fact's claims are not all there; that fact is left as it is, and so marked."""
    complete = True
    for fact in target["pool"]:
        if "support_clear" in fact:
            continue
        found = [claims[origin] for origin in fact["origins"] if origin in claims]
        if len(found) < len(fact["origins"]):
            complete = False
            continue
        groups = collections.defaultdict(list)     # a list item is vouched for by a source at a time
        for claim in found:
            groups[claim["cid"][0] if target.get("form") == "list" else claim["cid"]].append(claim)
        fact["support_clear"] = support_clear(groups.values())
    return complete


def rerender(cfg, output_dir):
    """Apply the current templates to the targets of a finished run; no model needed."""
    from .label import read_records
    path = os.path.join(output_dir, "targets.jsonl")
    records = list(read_records(path).values())
    if not records:
        print(f"{path} 不存在或是空的。", file=sys.stderr)
        return 1
    older = [record for record in records if any("support_clear" not in fact for fact in record["pool"])]
    if older:
        claims = claims_by_record(os.path.join(output_dir, "labels.jsonl"))
        for record_id, found in claims_by_record(os.path.join(output_dir, "responses.jsonl"), SIDES).items():
            claims.setdefault(record_id, {}).update(found)
        if not claims:
            print(f"{output_dir} 里没有 labels.jsonl / responses.jsonl：补记不了各事实的支持是否明确。",
                  file=sys.stderr)
            return 1
        unknown = sum(not fill_support(record, claims.get(record["id"], {})) for record in older)
        print(f"{len(older)} 条记录补记了各事实的支持是否明确"
              + (f"；其中 {unknown} 条有事实找不到来源陈述，这些事实照旧加不确定标记" if unknown else ""))
    changed = 0
    for record in records:
        record.setdefault("readings", [])
        settle_behaviour(record, cfg["targets"])
        text = render(record, cfg["targets"])
        changed += text != record["target"]
        record["target"] = text
    old = sum(1 for record in records if _before_verdicts(record))
    if old:
        print(f"注意：{old} 条记录是按旧的核对方式写的，里面没有每条事实的核对结果，"
              f"targets.when_check_fails 对它们不起作用（要用新的核对方式，改名后重跑 --targets）。")
    try:
        if not os.path.exists(path + ".bak"):       # keep what the run itself wrote
            os.replace(path, path + ".bak")
        with open(path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        _write_stats(output_dir, records)
    except OSError as err:
        print(f"写不了 {output_dir}（{err}）：检查目录的属主和权限。", file=sys.stderr)
        return 1
    print(f"targets.jsonl：{len(records)} 条按当前模板重新生成文本，其中 {changed} 条有变化"
          f"（运行时写下的文件保留为 {path}.bak）")
    return 0


async def run(cfg, output_dir):
    from .label import read_records
    gold = read_records(os.path.join(output_dir, "labels.jsonl"))
    responses = read_records(os.path.join(output_dir, "responses.jsonl"))
    ready = [key for key in gold if key in responses]
    if not ready:
        print(f"{output_dir} 里没有同时完成两侧标注的记录：先跑标准答案侧，再跑 --responses。",
              file=sys.stderr)
        return 1
    out_path = os.path.join(output_dir, "targets.jsonl")
    done = read_records(out_path)
    old = sum(1 for record in done.values() if _before_verdicts(record))
    if old:                                     # two ways of checking would end up in one file
        print(f"{out_path} 里有 {old} 条记录是按旧的核对方式写的。先把 targets.jsonl 和 "
              f"targets_stats.json 改名（留作对比），再重跑这条命令。", file=sys.stderr)
        return 1
    todo = [key for key in ready if key not in done]
    print(f"{len(ready)} 条记录（另有 {len(gold) - len(ready)} 条还没有回答侧的标注），"
          f"已完成 {len(ready) - len(todo)} 条，待处理 {len(todo)} 条")

    stats = {}
    nli = NLIService(cfg["nli"], stats)
    llm = LLMClient(cfg["llm"], stats)
    writer = Writer(cfg, llm, nli, stats)
    slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
    started = time.time()
    finished = failed = 0
    shared = {}                     # (evidence, positive response) -> the task writing the target

    def written(key):
        share = (gold[key].get("evidence_key") or key, responses[key]["chosen"].get("text") or "")
        if share in shared:
            stats["targets_sharing"] = stats.get("targets_sharing", 0) + 1
        else:
            shared[share] = asyncio.ensure_future(writer.target(gold[key], responses[key]))
        return shared[share]

    with open(out_path, "a", encoding="utf-8") as out, \
            open(os.path.join(output_dir, "targets_errors.jsonl"), "w", encoding="utf-8") as errors:
        async def one(key):
            nonlocal finished, failed
            record, response = gold[key], responses[key]
            async with slots:
                if writer.pipeline.aborted:     # the model server is gone: leave the rest for a rerun
                    failed += 1
                    return
                try:
                    target = await written(key)
                    given = await asyncio.gather(*(
                        given_by(response.get(side), target["pool"], target["form"], writer.entails)
                        for side in SIDES))
                except Exception as err:        # the record is retried on the next run
                    failed += 1
                    print(f"[error] {key}: {err!r}", file=sys.stderr)
                    errors.write(json.dumps({"id": key, "error": repr(err)}, ensure_ascii=False) + "\n")
                    errors.flush()
                    return
            result = {"id": key, "dataset": record["dataset"], "question": record["question"],
                      "evidence_key": record.get("evidence_key"), **target,
                      "given": dict(zip(SIDES, given)),
                      "refused": {side: bool((response.get(side) or {}).get("refusal")) for side in SIDES},
                      "target": render(target, cfg["targets"])}
            done[key] = result
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 25 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(todo)} 条 "
                      f"({finished / (time.time() - started):.2f}/s)", flush=True)

        await asyncio.gather(*(one(key) for key in todo))

    if writer.pipeline.aborted:
        print(f"中止：{writer.pipeline.aborted}", file=sys.stderr)
    summary = _write_stats(output_dir, [done[key] for key in ready if key in done], {
        "seconds": round(time.time() - started, 1), "items_done_now": finished, "items_failed": failed,
        **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}})
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=2, ensure_ascii=False))
    print(f"targets -> {out_path}")
    llm.close()
    nli.close()
    return 1 if failed else 0
