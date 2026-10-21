"""Stage 2: label each atomic claim of a question against the evidence a model would see.

Three gates, in this order:

  fact gate       claim vs each retrieved document. NLI models score entailment and
                  contradiction; the LLM settles disagreements and confirms conflicts.
                  -> supported / contradicted / insufficient (the evidence is silent)
  answer gate     claim vs the question's ask-points: does it give (part of) an answer?
  stability gate  the same judgement under a reworded question and reshuffled evidence,
                  plus how clear-cut the NLI scores were.

The answer gate can be asked a second time, from the question alone, wherever it found no hit
for a supported claim (`look_again`; run by atomic/second_look.py on a finished run).

Label of a claim:
  "3"             contradicted by the evidence
  "insufficient"  no document supports or contradicts it
  "2"             supported, but answers no ask-point
  "4"             supported and answers an ask-point, but the judgement is not stable
  "1"             supported, answers an ask-point, stable
"""
import asyncio
import hashlib
import random

from . import prompts
from .checks import content_tokens
from .evidence import Doc
from .llm import LLMUnprocessable

LABELS = ("1", "2", "3", "4", "insufficient")


def assign_label(fact_status, fact_unstable, hit, flipped):
    """The decision rule, kept free of I/O so it can be tested and reported exactly."""
    if fact_status == "contradicted":
        return "3"
    if fact_status == "insufficient":
        return "insufficient"
    if not hit:                 # background is never written, however shaky its support is
        return "2"
    return "4" if fact_unstable or flipped else "1"


def fact_summary(verdicts):
    """Fact-gate outcome of a claim from its per-document verdicts."""
    supporting = [v for v in verdicts if v["support"]]
    contradicting = [v for v in verdicts if v.get("contradicts")]
    status = "supported" if supporting else "contradicted" if contradicting else "insufficient"
    # Support is unstable when no document supports the claim clearly. A document flagged as
    # contradicting does not unsettle it: against human judgement those flags were wrong for
    # every supported claim checked (13 of 13), and for 94% of the claims labelled "3".
    unstable = status == "supported" and not any(v["clear"] for v in supporting)
    return {
        "status": status, "unstable": unstable,
        "supporting_docs": [v["doc"] for v in supporting],
        "contradicting_docs": [v["doc"] for v in contradicting],
        "docs": verdicts,
    }


def combine_looks(claim):
    """The answer-gate outcome of a claim the answer gate was asked about twice (atomic/
    second_look.py): a judgement hits when the first or the second look hits. `first_look`
    keeps what the answer gate found the first time; `second_look` what the second look
    found where it was asked (None where it was not). A claim without both is left alone."""
    first, second = claim.get("first_look"), claim.get("second_look")
    if not first or not second:
        return claim
    claim["hits"] = sorted(set(first["hits"]) | set(second.get("hits") or []))
    claim["variant_hits"] = [bool(before) or bool(again) for before, again
                             in zip(first["variant_hits"], second["variant_hits"])]
    claim["flipped"] = any(hit != bool(claim["hits"]) for hit in claim["variant_hits"])
    return claim


def relabel_claims(claims):
    for claim in claims:
        combine_looks(claim)
        claim["fact"] = fact_summary(claim["fact"]["docs"])
        claim["label"] = assign_label(claim["fact"]["status"], claim["fact"]["unstable"],
                                      bool(claim["hits"]), claim["flipped"])
    return claims


def relabel(record):
    """Recompute the labels and the coverage of a stored record from the gate outcomes it
    keeps, so a change of the rule needs no new model calls. Works for a gold-side record
    and for a response-side one (with its "chosen" / "rejected" parts)."""
    if "claims" in record:
        relabel_claims(record["claims"])
        record["coverage"] = coverage(record["ask_points"], record["claims"])
    for side in ("chosen", "rejected"):
        part = record.get(side)
        if isinstance(part, dict) and "claims" in part:
            relabel_claims(part["claims"])
            part["coverage"] = coverage(record["ask_points"], part["claims"])
    return record


def coverage(ask_points, claims):
    """State of every ask-point given the labelled claims that hit it.

    covered      at least one "1" claim answers it
    uncertain    only "4" claims answer it
    no_evidence  claims answer it, but none of them is backed by the evidence
    unaddressed  no claim answers it at all
    """
    states = []
    for number in range(1, len(ask_points) + 1):
        labels = {claim["label"] for claim in claims if number in claim["hits"]}
        states.append("covered" if "1" in labels else "uncertain" if "4" in labels
                      else "no_evidence" if labels else "unaddressed")
    total = len(states) or 1
    strict = states.count("covered") / total
    loose = (states.count("covered") + states.count("uncertain")) / total
    behaviour = "refuse" if loose == 0 else "answer" if loose == 1 else "partial"
    return {"points": states, "strict": round(strict, 4), "loose": round(loose, 4),
            "behaviour": behaviour}


def valid_readings(question, kind, expression, readings):
    """The readings that really are several things going by one name used in the question.

    Left alone, the model also lists possible answers as readings (the albums of a band, the
    holders of an office), which turns one list question into an ask-point per item. Three
    checks keep those out: a list question has no readings, the ambiguous name must come from
    the question, and every reading must carry part of that name. Fewer than two readings
    are no ambiguity."""
    name = content_tokens(expression)
    if kind == "list" or not name or not name <= content_tokens(question):
        return []
    kept = [reading for reading in readings if name & content_tokens(reading)]
    return kept if len(kept) >= 2 else []


class Gates:
    def __init__(self, cfg, llm, nli, stats):
        self.cfg = cfg["labeling"]
        self.llm, self.nli, self.stats = llm, nli, stats
        self._shared = {}

    def _count(self, name, n=1):
        self.stats[name] = self.stats.get(name, 0) + n

    async def _once(self, kind, text, call):
        """One request per (kind, text); concurrent askers share the running task."""
        key = (kind, hashlib.md5(text.encode("utf-8")).digest())
        task = self._shared.get(key)
        if task is None:
            if len(self._shared) > 200_000:
                self._shared.clear()
            task = self._shared[key] = asyncio.ensure_future(call())
        try:
            return await asyncio.shield(task)
        except Exception:
            if self._shared.get(key) is task:
                del self._shared[key]
            raise

    # ---------------------------------------------------------- LLM calls

    async def readings(self, question, docs):
        """Step 1 of the decomposition: does a name in the question stand for several things
        in the evidence? {"kind", "expression", "readings", "rejected"} - `readings` holds the
        ones that passed `valid_readings`, `rejected` what the model listed otherwise."""
        async def call():
            try:
                out = await self.llm.chat_json(prompts.readings_messages(question, docs),
                                               prompts.READINGS_SCHEMA, "readings", max_tokens=300)
            except LLMUnprocessable:           # runaway output: treat the question as unambiguous
                self._count("readings.fallback")
                out = {}
            kind = str(out.get("kind") or "")
            expression = " ".join(str(out.get("expression") or "").split())
            listed = [" ".join(str(r).split()) for r in out.get("readings") or []]
            listed = list(dict.fromkeys(r for r in listed if r))
            kept = valid_readings(question, kind, expression, listed)[:self.cfg["max_ask_points"]]
            self._count(f"readings.kind.{kind or 'none'}")
            if kept:
                self._count("readings.found")
            elif len(listed) >= 2:
                self._count("readings.rejected")
            return {"kind": kind, "expression": expression if kept else "", "readings": kept,
                    "rejected": [] if kept else listed}

        return await self._once("readings", prompts.readings_user(question, docs), call)

    async def ask_points(self, question, readings=()):
        """Step 2: the ask-points, written from the question and its readings alone."""
        limit = self.cfg["max_ask_points"]

        async def call():
            try:
                out = await self.llm.chat_json(
                    prompts.ask_points_messages(question, readings, limit),
                    prompts.ASK_POINTS_SCHEMA, "ask_points", max_tokens=600)
            except LLMUnprocessable:           # runaway output: fall back to the question itself
                self._count("ask_points.fallback")
                out = {}
            points = [" ".join(str(p).split()) for p in out.get("ask_points") or []]
            points = list(dict.fromkeys(p for p in points if p))[:limit]
            return points or [question]        # never leave a question without an ask-point

        return await self._once("ask_points", prompts.ask_points_user(question, readings), call)

    async def decompose(self, question, docs):
        """{"points", "kind", "expression", "readings", "rejected"} for a question and the
        evidence a model would see. With labeling.readings off, the ask-points come from the
        question alone: only what the question itself asks is told apart."""
        if not self.cfg.get("readings", True):
            found = {"kind": "", "expression": "", "readings": [], "rejected": []}
            return {**found, "points": await self.ask_points(question)}
        found = await self.readings(question, docs)
        return {**found, "points": await self.ask_points(question, found["readings"])}

    async def paraphrases(self, question, n):
        if n <= 0:
            return []

        async def call():
            try:
                out = await self.llm.chat_json(prompts.paraphrase_messages(question, n),
                                               prompts.PARAPHRASE_SCHEMA, "paraphrase",
                                               max_tokens=600)
            except LLMUnprocessable:           # the variants then reuse the original wording
                self._count("paraphrase.fallback")
                out = {}
            found = [" ".join(str(p).split()) for p in out.get("paraphrases") or []]
            return [p for p in dict.fromkeys(found) if p and p != question][:n]

        return await self._once("paraphrase", f"{n}\x00{question}", call)

    async def answer(self, question, ask_points, claim):
        async def call():
            try:
                out = await self.llm.chat_json(
                    prompts.answer_gate_messages(question, ask_points, claim),
                    prompts.ANSWER_GATE_SCHEMA, "answer_gate", max_tokens=200)
            except LLMUnprocessable:           # runaway output: counted, and read as "no hit"
                self._count("answer_gate.fallback")
                out = {"reason": "(the judge gave no usable output)"}
            hits = sorted({h for h in out.get("hits") or []
                           if isinstance(h, int) and 1 <= h <= len(ask_points)})
            return {"hits": hits, "reason": str(out.get("reason", ""))}

        key = "\x00".join([question, *ask_points, claim])
        return await self._once("answer_gate", key, call)

    async def second_look(self, question, claim):
        """The answer gate asked again from the question alone, without the ask-points: the
        category of the claim (prompts.SECOND_LOOK_SYSTEM). {"category", "reason", "answers"}."""
        async def call():
            try:
                out = await self.llm.chat_json(prompts.second_look_messages(question, claim),
                                               prompts.SECOND_LOOK_SCHEMA, "second_look", max_tokens=200)
            except LLMUnprocessable as err:    # runaway output: counted, and read as "no hit"
                if err.code != "output_truncated":
                    raise                      # a rejected request says nothing about the claim
                self._count("second_look.fallback")
                out = {"reason": "(the judge gave no usable output)"}
            category = str(out.get("category") or "")
            return {"category": category, "reason": str(out.get("reason", "")),
                    "answers": category in prompts.SECOND_LOOK_ANSWERS}

        return await self._once("second_look", "\x00".join([question, claim]), call)

    async def closest_point(self, question, ask_points, claim):
        """The ask-point a claim the second look found answering is put on: the only one there
        is, or the one Qwen finds closest (the first one when its answer is unusable)."""
        if len(ask_points) < 2:
            return [1] if ask_points else []

        async def call():
            try:
                out = await self.llm.chat_json(prompts.closest_point_messages(question, ask_points, claim),
                                               prompts.CLOSEST_POINT_SCHEMA, "closest_ask_point", max_tokens=20)
            except LLMUnprocessable as err:
                if err.code != "output_truncated":
                    raise
                out = {}
            number = out.get("ask_point")
            if not isinstance(number, int) or not 1 <= number <= len(ask_points):
                self._count("closest_ask_point.fallback")
                number = 1
            return [number]

        return await self._once("closest_ask_point", "\x00".join([question, *ask_points, claim]), call)

    async def look_again(self, question, ask_points, variants, claim):
        """A labelled claim with the answer gate's second look wherever its first look found no
        hit although the documents support the claim: on the question, and on every reworded
        variant ([{"question", "ask_points"}]). The claim keeps its first look (`first_look`),
        the second one (`second_look`: hits, reason and category on the question, hit and
        category per variant), and gets the combined outcome and label. A claim the documents
        do not support, or that every first look found hitting, comes back as it was."""
        if claim["fact"]["status"] != "supported":
            return claim
        first = claim.get("first_look") or {"hits": claim["hits"], "reason": claim.get("reason", ""),
                                            "variant_hits": list(claim["variant_hits"]),
                                            "flipped": claim["flipped"]}
        asks = [] if first["hits"] else [(None, question)]
        asks += [(n, variant["question"])
                 for n, (variant, hit) in enumerate(zip(variants, first["variant_hits"])) if not hit]
        if not asks:
            return claim
        found = await asyncio.gather(*(self.second_look(q, claim["text"]) for _, q in asks))
        width = len(first["variant_hits"])
        second = {"hits": None, "reason": None, "category": None,
                  "variant_hits": [None] * width, "variant_categories": [None] * width}
        for (where, _), out in zip(asks, found):
            self._count("second_look.asked")
            self._count("second_look.hit", out["answers"])
            self._count(f"second_look.category.{out['category'] or 'none'}")
            if where is None:
                second["hits"] = await self.closest_point(question, ask_points, claim["text"]) if out["answers"] else []
                second["reason"], second["category"] = out["reason"], out["category"]
            else:
                second["variant_hits"][where] = out["answers"]
                second["variant_categories"][where] = out["category"]
        again = combine_looks({**claim, "first_look": first, "second_look": second})
        again["label"] = assign_label(again["fact"]["status"], again["fact"]["unstable"],
                                      bool(again["hits"]), again["flipped"])
        return again

    # ---------------------------------------------------------- fact gate

    async def _support(self, premise, claim):
        """(support, unclear, arbitrated, NLI scores): both NLI models, and Qwen when they
        disagree; support is unclear when Qwen decided it or a score is in the gray zone."""
        scores = await self.nli.score(premise, claim)
        votes = [verdict["entail"] for verdict in scores.values()]
        arbitrated = not votes or (any(votes) and not all(votes))
        if arbitrated:
            self._count("fact.arbitrated")

            async def call():
                out = await self.llm.chat_json(prompts.entail_messages(premise, claim),
                                               prompts.ENTAIL_SCHEMA, "entail_judge", max_tokens=32)
                return bool(out.get("entailed"))

            support = await self._once("entail", f"{premise}\x00{claim}", call)
        else:
            support = bool(votes) and all(votes)
        low, high = self.cfg["gray_zone"]
        unclear = arbitrated or any(low <= verdict["score"] <= high for verdict in scores.values())
        return support, unclear, arbitrated, scores

    async def gives(self, answer, claim):
        """Does an answer state a claim? The fact gate's judgement with the answer, as plain
        text, in place of a document."""
        support, _, _, _ = await self._support(answer, claim)
        return support

    async def _doc_verdict(self, claim, doc):
        premise = prompts.format_passage(doc)
        support, unclear, arbitrated, scores = await self._support(premise, claim)
        verdict = {
            "doc": doc.idx, "support": support, "clear": support and not unclear,
            "scores": {name: {"entail": round(v["score"], 4),
                              "contradiction": None if v["contradiction"] is None
                              else round(v["contradiction"], 4)}
                       for name, v in scores.items()},
        }
        if arbitrated:
            verdict["arbitrated"] = True
        clash = max((v["contradiction"] or 0.0 for v in scores.values()), default=0.0)
        if not support and clash >= self.cfg["contradiction_threshold"]:
            self._count("fact.conflict_checked")

            async def call():
                return await self.llm.chat_json(prompts.conflict_messages(doc, claim),
                                                prompts.CONFLICT_SCHEMA, "conflict_judge",
                                                max_tokens=300)

            out = await self._once("conflict", f"{premise}\x00{claim}", call)
            # A contradiction needs the document to speak about the very thing the claim is about.
            if out.get("contradicts") and out.get("same_thing", True):
                self._count("fact.conflict_confirmed")
                verdict.update(contradicts=True, conflict_type=out.get("type", "other"),
                               conflict_evidence=str(out.get("document_says", "")))
        return verdict

    async def fact(self, claim, docs):
        verdicts = await asyncio.gather(*(self._doc_verdict(claim, doc) for doc in docs))
        return fact_summary(list(verdicts))

    # ---------------------------------------------------------- per item

    async def _variants(self, item):
        """Reworded question + reshuffled evidence, each with its own ask-points."""
        count = self.cfg["perturbations"]
        if count <= 0:
            return []
        reworded = await self.paraphrases(item["question"], count)
        variants = []
        for i in range(count):
            order = list(item["docs"])
            random.Random(f"{item['id']}:{i}").shuffle(order)
            docs = [Doc(position, doc.title, doc.text) for position, doc in enumerate(order, 1)]
            variants.append({"question": reworded[i] if i < len(reworded) else item["question"],
                             "doc_order": [doc.idx for doc in order], "docs": docs})
        found = await asyncio.gather(*(self.decompose(v["question"], v["docs"]) for v in variants))
        for variant, decomposition in zip(variants, found):
            variant["ask_points"] = decomposition["points"]
            variant["readings"] = decomposition["readings"]
        return variants

    async def label_claims(self, question, docs, ask_points, variants, claims):
        """Send claims through the three gates. `variants` are the reworded questions with
        their own ask-points: [{"question", "ask_points"}, ...]."""
        async def one(claim):
            fact, base, *others = await asyncio.gather(
                self.fact(claim["text"], docs),
                self.answer(question, ask_points, claim["text"]),
                *(self.answer(v["question"], v["ask_points"], claim["text"]) for v in variants))
            hit = bool(base["hits"])
            variant_hits = [bool(other["hits"]) for other in others]
            flipped = any(other != hit for other in variant_hits)
            label = assign_label(fact["status"], fact["unstable"], hit, flipped)
            self._count(f"label.{label}")
            return {**claim, "label": label, "hits": base["hits"], "reason": base["reason"],
                    "variant_hits": variant_hits, "flipped": flipped, "fact": fact}

        return list(await asyncio.gather(*(one(claim) for claim in claims)))

    async def label_item(self, item):
        """item: {"id", "dataset", "question", "docs": [Doc], "claims": [{"cid", "text", ...}]}"""
        question, docs = item["question"], item["docs"]
        decomposition, variants = await asyncio.gather(self.decompose(question, docs),
                                                       self._variants(item))
        ask_points = decomposition["points"]
        claims = await self.label_claims(question, docs, ask_points, variants, item["claims"])
        record = {
            "id": item["id"], "dataset": item["dataset"], "question": question,
            "ask_points": ask_points,
            "kind": decomposition["kind"],
            "expression": decomposition["expression"],
            "readings": decomposition["readings"],
            "rejected_readings": decomposition["rejected"],
            "variants": [{"question": v["question"], "doc_order": v["doc_order"],
                          "ask_points": v["ask_points"], "readings": v["readings"]}
                         for v in variants],
            "claims": claims,
            "coverage": coverage(ask_points, claims),
            "docs": [{"idx": doc.idx, "title": doc.title, "text": doc.text} for doc in docs],
        }
        for key in ("chosen", "rejected", "gold_ids", "truncated_claims", "evidence_key", "trust_score"):
            if item.get(key) not in (None, "", [], False):
                record[key] = item[key]
        references = item.get("reference_points") or []
        if references:
            record["reference"] = await self._match(question, references, ask_points,
                                                    item.get("reference_in_docs"))
        self._count("items")
        return record

    async def match(self, question, references, ask_points):
        """For every reference sub-question, the number of the ask-point that asks the same
        thing, 0 for none."""
        out = await self.llm.chat_json(prompts.match_messages(question, references, ask_points),
                                       prompts.MATCH_SCHEMA, "match_judge", max_tokens=120)
        raw = list(out.get("matches") or [])[:len(references)]
        raw += [0] * (len(references) - len(raw))
        return [m if isinstance(m, int) and 1 <= m <= len(ask_points) else 0 for m in raw]

    async def _match(self, question, references, ask_points, in_docs=None):
        """How many of the dataset's own sub-questions the ask-points recover (ASQA).

        `in_docs` flags the sub-questions whose short answer occurs in the evidence: only
        those can be found by a decomposition that reads nothing but the evidence."""
        matches = await self.match(question, references, ask_points)
        result = {"points": references, "matches": matches,
                  "recall": round(sum(1 for m in matches if m) / len(references), 4),
                  "unmatched_ask_points": len(ask_points) - len({m for m in matches if m})}
        if in_docs and len(in_docs) == len(references):
            visible = [m for m, seen in zip(matches, in_docs) if seen]
            result["in_docs"] = [bool(seen) for seen in in_docs]
            result["recall_in_docs"] = (round(sum(1 for m in visible if m) / len(visible), 4)
                                        if visible else None)
        return result
