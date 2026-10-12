"""Stage 2: label each atomic claim of a question against the evidence a model would see.

Three gates, in this order:

  fact gate       claim vs each retrieved document. NLI models score entailment and
                  contradiction; the LLM settles disagreements and confirms conflicts.
                  -> supported / contradicted / insufficient (the evidence is silent)
  answer gate     claim vs the question's ask-points: does it give (part of) an answer?
  stability gate  the same judgement under a reworded question and reshuffled evidence,
                  plus how clear-cut the NLI scores were.

Label of a claim:
  "3"             contradicted by the evidence
  "insufficient"  no document supports or contradicts it
  "2"             supported, but answers no ask-point
  "4"             supported, but the judgement is not stable
  "1"             supported, answers an ask-point, stable
"""
import asyncio
import hashlib
import random

from . import prompts
from .evidence import Doc
from .llm import LLMUnprocessable

LABELS = ("1", "2", "3", "4", "insufficient")


def assign_label(fact_status, fact_unstable, hit, flipped):
    """The decision rule, kept free of I/O so it can be tested and reported exactly."""
    if fact_status == "contradicted":
        return "3"
    if fact_status == "insufficient":
        return "insufficient"
    if fact_unstable or flipped:
        return "4"
    return "1" if hit else "2"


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

    async def decompose(self, question, docs):
        """{"points": [...], "readings": [...]}: the ask-points and the distinct referents the
        model found in the evidence for an ambiguous expression of the question."""
        limit = self.cfg["max_ask_points"]

        async def call():
            try:
                out = await self.llm.chat_json(
                    prompts.ask_points_messages(question, docs, limit),
                    prompts.ASK_POINTS_SCHEMA, "ask_points", max_tokens=600)
            except LLMUnprocessable:           # runaway output: fall back to the question itself
                self._count("ask_points.fallback")
                out = {}
            points = [" ".join(str(p).split()) for p in out.get("ask_points") or []]
            points = list(dict.fromkeys(p for p in points if p))[:limit]
            readings = [" ".join(str(r).split()) for r in out.get("readings") or []]
            # never leave a question without an ask-point
            return {"points": points or [question], "readings": [r for r in readings if r]}

        return await self._once("ask_points", prompts.ask_points_user(question, docs), call)

    async def ask_points(self, question, docs):
        return (await self.decompose(question, docs))["points"]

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
            out = await self.llm.chat_json(
                prompts.answer_gate_messages(question, ask_points, claim),
                prompts.ANSWER_GATE_SCHEMA, "answer_gate", max_tokens=160)
            hits = sorted({h for h in out.get("hits") or []
                           if isinstance(h, int) and 1 <= h <= len(ask_points)})
            return {"hits": hits, "reason": str(out.get("reason", ""))}

        key = "\x00".join([question, *ask_points, claim])
        return await self._once("answer_gate", key, call)

    # ---------------------------------------------------------- fact gate

    async def _doc_verdict(self, claim, doc):
        premise = prompts.format_passage(doc)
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
        supporting = [v for v in verdicts if v["support"]]
        contradicting = [v for v in verdicts if v.get("contradicts")]
        status = "supported" if supporting else "contradicted" if contradicting else "insufficient"
        # Support is unstable when no document supports it clearly, or the evidence disagrees.
        unstable = status == "supported" and (
            not any(v["clear"] for v in supporting) or bool(contradicting))
        return {
            "status": status, "unstable": unstable,
            "supporting_docs": [v["doc"] for v in supporting],
            "contradicting_docs": [v["doc"] for v in contradicting],
            "docs": verdicts,
        }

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

    async def label_item(self, item):
        """item: {"id", "dataset", "question", "docs": [Doc], "claims": [{"cid", "text", ...}]}"""
        question, docs = item["question"], item["docs"]
        decomposition, variants = await asyncio.gather(self.decompose(question, docs),
                                                       self._variants(item))
        ask_points = decomposition["points"]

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

        claims = await asyncio.gather(*(one(claim) for claim in item["claims"]))
        record = {
            "id": item["id"], "dataset": item["dataset"], "question": question,
            "ask_points": ask_points,
            "readings": decomposition["readings"],
            "variants": [{"question": v["question"], "doc_order": v["doc_order"],
                          "ask_points": v["ask_points"], "readings": v["readings"]}
                         for v in variants],
            "claims": claims,
            "coverage": coverage(ask_points, claims),
            "docs": [{"idx": doc.idx, "title": doc.title, "text": doc.text} for doc in docs],
        }
        for key in ("chosen", "rejected", "gold_ids", "truncated_claims"):
            if item.get(key) not in (None, "", [], False):
                record[key] = item[key]
        references = item.get("reference_points") or []
        if references:
            record["reference"] = await self._match(question, references, ask_points)
        self._count("items")
        return record

    async def _match(self, question, references, ask_points):
        """How many of the dataset's own sub-questions the ask-points recover (ASQA)."""
        out = await self.llm.chat_json(prompts.match_messages(question, references, ask_points),
                                       prompts.MATCH_SCHEMA, "match_judge", max_tokens=120)
        raw = list(out.get("matches") or [])[:len(references)]
        raw += [0] * (len(references) - len(raw))
        matches = [m if isinstance(m, int) and 1 <= m <= len(ask_points) else 0 for m in raw]
        return {"points": references, "matches": matches,
                "recall": round(sum(1 for m in matches if m) / len(references), 4),
                "unmatched_ask_points": len(ask_points) - len({m for m in matches if m})}
