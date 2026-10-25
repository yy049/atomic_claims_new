"""Decompose -> verify -> targeted repair, one unit (sentence / answer entity) at a time.

Hard checks guard meaning (nothing invented, nothing lost). Form checks
(atomic, self-contained) are soft: a unit that only fails those after all
repair rounds is kept with status "warning" instead of being discarded.
"""
import asyncio
import collections
import hashlib
import json
import re
from dataclasses import dataclass, field

from . import checks, prompts
from .llm import LLMUnprocessable
from .segment import locate_spans, split_sentences, window

HARD, SOFT = "hard", "soft"
UNIT_STATUSES = ("passed", "warning", "non_content", "failed", "error")
OK_STATUSES = ("passed", "non_content", "warning")


@dataclass
class Issue:
    code: str
    message: str
    severity: str = HARD
    detail: dict = None      # verifier votes, kept in the history for debugging
    claim: int = None        # 0-based index of the claim the issue is about, if any

    def as_record(self):
        record = {"code": self.code, "message": self.message}
        if self.claim is not None:
            record["claim"] = self.claim
        return record


@dataclass
class Unit:
    key: str
    sample_id: str
    dataset: str
    idx: int
    text: str                                       # target sentence, or QAMPARI answer
    question: str
    sentences: list = field(default_factory=list)   # all sentences of the answer
    must_keep: list = field(default_factory=list)   # [(matched_alias, [aliases])]
    aliases: list = field(default_factory=list)     # QAMPARI answer aliases


def build_units(sample, cfg, dataset_cfg=None):
    dataset_cfg = dataset_cfg or {}
    if sample.dataset == "qampari":
        return [
            Unit(f"{sample.id}::{i}", sample.id, sample.dataset, i, answer["text"],
                 sample.question, aliases=answer["aliases"])
            for i, answer in enumerate(sample.answers)
        ]
    sentences = split_sentences(sample.answer, dataset_cfg.get("sentence_terminators") or ".!?")
    units = []
    for i, sentence in enumerate(sentences):
        must_keep = []
        if cfg["check_short_answers"] and sample.short_answers:
            must_keep = checks.term_groups_in(sentence, sample.short_answers)
        units.append(Unit(f"{sample.id}::{i}", sample.id, sample.dataset, i, sentence,
                          sample.question, sentences=sentences, must_keep=must_keep))
    return units


def mask_answer(texts, names, question):
    """Replace the answer entity by a placeholder in every claim, or return None.

    The equivalence judge must not use what it believes about the entity, so it
    should not see it. Masking is skipped (None) when it is unsafe: the name also
    occurs in the question, or a claim does not contain the name literally.
    """
    names = sorted({name for name in names if name.strip()}, key=len, reverse=True)
    if any(checks.contains_term(question, name) for name in names):
        return None
    masked = []
    for text in texts:
        for name in names:
            flags = re.IGNORECASE if len(name) > 3 else 0   # "E", "Up": exact case only
            pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
            text, count = re.subn(pattern, prompts.ANSWER_PLACEHOLDER, text, flags=flags)
            if count:
                break
        if prompts.ANSWER_PLACEHOLDER not in text:
            return None
        masked.append(text)
    return masked


def _quote(n, text):
    return f'Claim {n} "{text}"'


class Pipeline:
    def __init__(self, cfg, llm, nli, stats, raise_errors=False):
        self.cfg = cfg["pipeline"]
        self.dataset_cfg = cfg.get("datasets", {})
        self.policy = cfg["nli"].get("policy", "arbitrate")
        self.retry_temperature = cfg["llm"]["retry_temperature"]
        self.llm, self.nli, self.stats = llm, nli, stats
        self._unit_slots = asyncio.Semaphore(self.cfg["unit_concurrency"])
        self._judge_cache = {}
        self._errors_in_a_row = 0
        self.aborted = None      # set to a message once the run should stop
        # Stage 1 keeps a unit that hit an error (status "error") and retries it on resume.
        # Stage 2 saves whole records and never splits them again, so there the error is
        # raised: the record fails, goes to the errors file, and a rerun redoes it.
        self.raise_errors = raise_errors

    def _count(self, name, n=1):
        self.stats[name] = self.stats.get(name, 0) + n

    # ------------------------------------------------------------- judges

    async def _cached_judge(self, kind, text, call):
        """Run `call` once per (kind, text). The cache holds the running task, so units
        that ask the same question at the same time share one request."""
        key = (kind, hashlib.md5(text.encode("utf-8")).digest())
        task = self._judge_cache.get(key)
        if task is None:
            if len(self._judge_cache) > 200_000:
                self._judge_cache.clear()
            task = self._judge_cache[key] = asyncio.ensure_future(call())
        try:
            return await asyncio.shield(task)
        except Exception:
            if self._judge_cache.get(key) is task:   # do not cache a failed request
                del self._judge_cache[key]
            raise

    async def entails(self, premise, hypothesis, allow_judge=True):
        return (await self.entails_detail(premise, hypothesis, allow_judge))[0]

    async def entails_detail(self, premise, hypothesis, allow_judge=True, arbiter=None):
        """(verdict, {"nli": {model: vote}, "judge": vote or absent}).

        `arbiter` = (name, messages, schema, key) replaces the generic entailment
        judge when the NLI models disagree.
        """
        votes = await self.nli.entail(premise, hypothesis)
        detail = {"nli": dict(zip(self.nli.names, votes))}
        if votes:
            if self.policy == "primary":
                return votes[0], detail
            if self.policy == "any":
                return any(votes), detail
            if self.policy == "all" or all(votes) or not any(votes):
                return all(votes), detail
        if not allow_judge:
            return False, detail
        self._count("nli_arbitrated")

        name, messages, schema, key = arbiter or (
            "entail_judge", prompts.entail_messages(premise, hypothesis),
            prompts.ENTAIL_SCHEMA, "entailed")

        async def call():
            out = await self.llm.chat_json(messages, schema, name, max_tokens=32)
            return bool(out.get(key))

        detail["judge"] = await self._cached_judge(name, f"{premise}\x00{hypothesis}", call)
        return detail["judge"], detail

    async def _form_issues(self, claims):
        """Soft issues for claims that are not atomic / not self-contained."""
        mode = self.cfg["form_judge"]
        if mode == "off":
            return []

        async def judge(text):
            async def call():
                return await self.llm.chat_json(prompts.form_messages(text), prompts.FORM_SCHEMA,
                                                "form_judge", max_tokens=32)
            return await self._cached_judge("form", text, call)

        targets = [
            (n, text) for n, text in enumerate(claims, 1)
            if mode == "all" or checks.form_flags(text, self.cfg["atomic_max_words"])
        ]
        verdicts = await asyncio.gather(*(judge(text) for _, text in targets))
        issues = []
        for (n, text), verdict in zip(targets, verdicts):
            if not verdict.get("atomic", True):
                issues.append(Issue(
                    "not_atomic",
                    f"{_quote(n, text)} is not atomic: split it into separate single-fact claims "
                    "(keep conditions, causes and comparisons intact).", SOFT, claim=n - 1))
            if not verdict.get("self_contained", True):
                issues.append(Issue(
                    "not_self_contained",
                    f"{_quote(n, text)} is not self-contained: replace pronouns or vague "
                    "references with the explicit entity.", SOFT, claim=n - 1))
        return issues

    # ------------------------------------------------------- verification

    @staticmethod
    def _escape_issues(texts, source):
        return [
            Issue("garbled_text",
                  f"{_quote(n, text)} contains a broken escape sequence (a backslash followed by "
                  "u and four digits). Write the actual characters, copied from the source.",
                  claim=n - 1)
            for n, text in enumerate(texts, 1) if checks.broken_escape(text, source)
        ]

    async def _verify_decomposition(self, unit, claims):
        texts = [c["text"] for c in claims]
        if not texts:
            return [Issue("empty", "No claims were returned for a sentence that has content. "
                                   "Decompose the target sentence.")]
        issues = []
        full_answer = " ".join(unit.sentences)
        joined = " ".join(texts)

        # Faithfulness: source => each claim.
        source = f"{unit.question} {window(unit.sentences, unit.idx, self.cfg['nli_premise_chars'])}"

        issues += self._escape_issues(texts, f"{unit.question} {full_answer}")
        if self.cfg["check_numbers"]:
            everything = f"{unit.question} {full_answer}"
            for n, text in enumerate(texts, 1):
                extra = checks.unsupported_numbers(text, everything)
                if extra:
                    issues.append(Issue(
                        "unsupported_number",
                        f"{_quote(n, text)} contains number(s) {', '.join(extra)} that do not "
                        "appear in the source. Use only numbers stated in the source.",
                        claim=n - 1))
            missing = checks.missing_numbers(unit.text, joined)
            if missing:
                issues.append(Issue(
                    "missing_number",
                    f"The number(s) {', '.join(missing)} from the target sentence do not appear "
                    "in any claim. Keep every number, including those in references."))

        for alias, group in unit.must_keep:
            if not any(checks.term_present(joined, a) for a in group):
                issues.append(Issue(
                    "missing_term",
                    f'The term "{alias}" from the target sentence must appear in the claims with '
                    "the same wording."))

        # Completeness: preceding context (to resolve references) + claims => target sentence.
        first = max(0, unit.idx - self.cfg["completeness_prev_sentences"])
        prefix = " ".join([unit.question] + unit.sentences[first:unit.idx])
        results = await asyncio.gather(
            asyncio.gather(*(self.entails_detail(source, text) for text in texts)),
            self.entails_detail(f"{prefix} {joined}", unit.text, arbiter=(
                "coverage_judge", prompts.coverage_messages(prefix, unit.text, texts),
                prompts.COVERAGE_SCHEMA, "covered")),
            self._form_issues(texts),
        )
        supported, (complete, complete_detail), form_issues = results
        for n, (text, (ok, detail)) in enumerate(zip(texts, supported), 1):
            if not ok:
                issues.append(Issue(
                    "unsupported",
                    f"{_quote(n, text)} is not fully supported by the source. If it adds or "
                    "changes information, correct or remove it. If the information is in the "
                    "target sentence, the claim is probably too vague: keep it and name every "
                    "entity explicitly (which game, which film, which person).",
                    detail={"claim_text": text, **detail}, claim=n - 1))
        if not complete:
            issues.append(Issue(
                "incomplete",
                "The claims do not cover all the information in the target sentence. Add claims "
                "for what is missing (check every name, number, date, qualifier and clause). Do "
                "not drop information that the target sentence states.",
                detail=complete_detail))
        return issues + form_issues

    async def _verify_qampari(self, unit, claims):
        texts = [c["text"] for c in claims]
        if not texts:
            return [Issue("empty", "No claims were returned. Write at least one claim.")]
        issues = []
        names = [unit.text] + unit.aliases
        given = " ".join([unit.question] + names)
        issues += self._escape_issues(texts, given)
        for n, text in enumerate(texts, 1):
            if not any(checks.contains_term(text, name) for name in names):
                issues.append(Issue(
                    "missing_answer",
                    f'{_quote(n, text)} must contain the answer "{unit.text}" verbatim.',
                    claim=n - 1))
            extra = checks.unsupported_numbers(text, given) if self.cfg["check_numbers"] else []
            if extra:
                issues.append(Issue(
                    "unsupported_number",
                    f"{_quote(n, text)} contains number(s) {', '.join(extra)} that are not in "
                    "the question or the answer.", claim=n - 1))

        # Judge with the entity hidden: the verdict then depends on the wording only, and
        # answers of one question that share a wording share one (cached) judge call.
        masked = mask_answer(texts, names, unit.question)
        shown_answer, shown_claims = unit.text, texts
        if masked:
            shown_answer, shown_claims = prompts.ANSWER_PLACEHOLDER, masked

        async def qa_judge():
            async def call():
                out = await self.llm.chat_json(
                    prompts.qa_judge_messages(unit.question, shown_answer, shown_claims),
                    prompts.QA_JUDGE_SCHEMA, "qampari_judge", max_tokens=32)
                return bool(out.get("correct"))
            key = "\x00".join([unit.question, shown_answer, *shown_claims])
            return await self._cached_judge("qampari_judge", key, call)

        correct, form_issues = await asyncio.gather(qa_judge(), self._form_issues(texts))
        if not correct:
            issues.append(Issue(
                "not_equivalent",
                "The claims are not an exact declarative rewrite of the question-answer pair: "
                "they must state every condition of the question and nothing else."))
        return issues + form_issues

    # -------------------------------------------------------- repair loop

    @staticmethod
    def _extract_claims(unit, out):
        raw = out.get("claims") or []
        claims, seen = [], set()
        for item in raw:
            if isinstance(item, str):
                item = {"text": item, "type": "factual"}
            text = " ".join(str(item.get("text", "")).split())
            norm = checks.normalize(text)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            claims.append({"text": text, "type": item.get("type", "factual")})
        return claims

    async def _confirm_non_content(self, unit):
        """Second opinion before a sentence is dropped as carrying no information."""
        out = await self.llm.chat_json(prompts.non_content_messages(unit.question, unit.text),
                                       prompts.NON_CONTENT_SCHEMA, "non_content_judge",
                                       max_tokens=32)
        return not out.get("has_information")

    async def _run_unit(self, unit):
        allow_non_content = self.dataset_cfg.get(unit.dataset, {}).get("allow_non_content", False)
        if unit.dataset == "qampari":
            messages = prompts.qampari_messages(unit.question, unit.text)
            schema, name, verify = prompts.QAMPARI_SCHEMA, "qampari", self._verify_qampari
        else:
            context = window(unit.sentences, unit.idx, self.cfg["llm_context_chars"])
            messages = prompts.decompose_messages(
                unit.dataset, unit.question, context, unit.text,
                must_keep=[alias for alias, _ in unit.must_keep],
                allow_non_content=allow_non_content)
            schema, name, verify = prompts.DECOMPOSE_SCHEMA, "decompose", self._verify_decomposition

        record = {"key": unit.key, "sample_id": unit.sample_id, "dataset": unit.dataset,
                  "idx": unit.idx, "text": unit.text}
        history, fallback = [], None
        max_rounds = self.cfg["max_repair_rounds"]
        out = await self.llm.chat_json(messages, schema, name)
        for round_no in range(max_rounds + 1):
            claims = self._extract_claims(unit, out)
            if out.get("sentence_type") == "non_content" and not claims:
                if (not allow_non_content or unit.must_keep
                        or not await self._confirm_non_content(unit)):
                    issues = [Issue("wrong_non_content",
                                    "The target sentence carries information about the topic, so "
                                    'it is not "non_content". Decompose it; if it is a fragment, '
                                    "use the full answer to work out what it states.")]
                else:
                    record.update(status="non_content", claims=[], rounds=round_no, issues=[])
                    break
            else:
                issues = await verify(unit, claims)
            if self.cfg["keep_history"]:
                history.append({"claims": claims, "issues": [
                    {"code": i.code, **(i.detail or {})} for i in issues]})
            if not issues:
                record.update(status="passed", claims=claims, rounds=round_no, issues=[])
                break
            for issue in issues:
                self._count(f"issue.{issue.code}")
            soft_only = all(issue.severity == SOFT for issue in issues)
            if soft_only:
                fallback = (claims, issues)
            # Form problems get fewer attempts: the judge is fuzzy and each round costs a call.
            if round_no == max_rounds or (
                    soft_only and round_no >= self.cfg["max_form_repair_rounds"]):
                status = "warning" if fallback else "failed"
                kept_claims, kept_issues = fallback or (claims, issues)
                record.update(
                    status=status, claims=kept_claims, rounds=round_no,
                    issues=[issue.as_record() for issue in kept_issues])
                break
            self._count("repair_rounds")
            # Keep every earlier attempt in the conversation, so the model does not
            # swing back to an output that was already rejected.
            messages = messages + [
                {"role": "assistant", "content": json.dumps(out, ensure_ascii=False)},
                {"role": "user", "content": prompts.repair_message([i.message for i in issues])},
            ]
            out = await self.llm.chat_json(messages, schema, name,
                                           temperature=self.retry_temperature)
        if history:
            record["history"] = history
        return record

    async def process_unit(self, unit):
        async with self._unit_slots:
            try:
                record = await self._run_unit(unit)
                self._errors_in_a_row = 0
            except LLMUnprocessable as err:   # deterministic: a failure, not an error to retry
                record = {"key": unit.key, "sample_id": unit.sample_id, "dataset": unit.dataset,
                          "idx": unit.idx, "text": unit.text, "status": "failed", "claims": [],
                          "rounds": 0, "issues": [{"code": err.code, "message": str(err)}]}
                self._count(f"issue.{err.code}")
            except Exception as err:
                # A dead model server fails every unit: stop instead of marking the whole
                # dataset as errors.
                self._errors_in_a_row += 1
                limit = self.cfg.get("max_consecutive_errors") or 0
                if limit and self._errors_in_a_row >= limit and not self.aborted:
                    self.aborted = f"{limit} units failed in a row, last error: {err!r}"
                    self.llm.aborted = True
                if self.raise_errors:
                    self._count("unit.error")
                    raise
                # keep the run alive; errored units are retried on resume
                record = {"key": unit.key, "sample_id": unit.sample_id, "dataset": unit.dataset,
                          "idx": unit.idx, "text": unit.text, "status": "error", "claims": [],
                          "rounds": 0, "issues": [{"code": "error", "message": repr(err)}]}
        self._count(f"unit.{record['status']}")
        return record

    # ---------------------------------------------------------- per sample

    async def _dedup(self, claims, use_nli=True):
        """Merge claims that say the same thing (same text, or mutual NLI entailment)."""
        kept = []
        for claim in claims:
            duplicate = None
            norm = checks.normalize(claim["text"])
            for other in kept:
                if norm == checks.normalize(other["text"]):
                    duplicate = other
                    break
                if (use_nli and self.cfg["dedup"] and self.nli.names
                        and not set(claim["sources"]) & set(other["sources"])
                        and checks.jaccard(claim["text"], other["text"]) >= self.cfg["dedup_jaccard"]):
                    forward, backward = await asyncio.gather(
                        self.entails(other["text"], claim["text"], allow_judge=False),
                        self.entails(claim["text"], other["text"], allow_judge=False))
                    if forward and backward:
                        duplicate = other
                        break
            if duplicate:
                duplicate["sources"] = sorted(set(duplicate["sources"]) | set(claim["sources"]))
                if duplicate.get("flags") and not claim.get("flags"):  # keep the cleaner wording
                    duplicate.update(text=claim["text"], type=claim["type"], flags=[])
                self._count("claims_deduplicated")
            else:
                kept.append(claim)
        return kept

    async def process_sample(self, sample, cached, on_unit_done):
        """Run every unit of a sample (reusing `cached` records) and merge the result.

        The sample record keeps verified and unverified material apart: `claims`
        only holds claims whose unit passed every hard check, while a failed unit
        keeps its last attempt under units[i]["unverified_claims"].
        """
        units = build_units(sample, self.cfg, self.dataset_cfg.get(sample.dataset))

        source = " ".join([sample.question, sample.answer] + [a["text"] for a in sample.answers])

        async def one(unit):
            record = cached.get(unit.key)
            if record is not None and record.get("text") == unit.text:
                # A verified record from an older version may hold text a newer check rejects.
                stale = record["status"] in ("passed", "warning") and any(
                    checks.broken_escape(claim["text"], source) for claim in record["claims"])
                if not stale:
                    self._count("unit.cached")
                    return record
                self._count("unit.revalidated")
            record = await self.process_unit(unit)
            on_unit_done(record)
            return record

        records = await asyncio.gather(*(one(unit) for unit in units))
        claims = []
        for record in records:
            if record["status"] not in ("passed", "warning"):
                continue
            flags = collections.defaultdict(set)   # claim index -> soft issue codes
            for issue in record.get("issues") or []:
                if issue.get("claim") is not None:
                    flags[issue["claim"]].add(issue["code"])
            for i, claim in enumerate(record["claims"]):
                claims.append({"text": claim["text"], "type": claim["type"],
                               "sources": [record["idx"]], "flags": sorted(flags[i])})
        # QAMPARI claims differ only in the answer entity: NLI merging is costly and unsafe there.
        claims = await self._dedup(claims, use_nli=sample.dataset != "qampari")
        claims = [{"id": n, **claim} for n, claim in enumerate(claims)]

        counts = collections.Counter(record["status"] for record in records)
        unresolved = counts["failed"] + counts["error"]
        if unresolved:
            status = "partial"
        elif counts["warning"]:
            status = "complete_with_warnings"
        else:
            status = "complete"
        coverage = {"units": len(units), **{name: counts[name] for name in UNIT_STATUSES},
                    "ratio": round(1 - unresolved / len(units), 4) if units else 1.0}

        spans = ([None] * len(units) if sample.dataset == "qampari"
                 else locate_spans(sample.answer, [unit.text for unit in units]))
        unit_view = []
        for record, span in zip(records, spans):
            entry = {"idx": record["idx"], "status": record["status"], "text": record["text"]}
            if span is not None:
                entry["span"] = list(span)
            entry["rounds"] = record.get("rounds", 0)
            codes = sorted({issue["code"] for issue in record.get("issues") or []})
            if codes:
                entry["issues"] = codes
            if record["status"] == "failed" and record.get("claims"):
                entry["unverified_claims"] = record["claims"]
            unit_view.append(entry)

        result = {"id": sample.id, "dataset": sample.dataset, **sample.meta,
                  "question": sample.question}
        if sample.dataset == "qampari":
            result["answers"] = [a["text"] for a in sample.answers]
        else:
            result["answer"] = sample.answer
        result.update(status=status, coverage=coverage, num_claims=len(claims),
                      claims=claims, units=unit_view)
        self._count(f"sample.{status}")
        return result, records
