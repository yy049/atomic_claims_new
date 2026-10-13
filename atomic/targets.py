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
           (atomic/responses.py); a sentence the model worded itself that has a claim the
           documents do not support is replaced by the facts it was written from, word for
           word. A sentence that is a fact word for word stays and is flagged (`check`)
  render   citations, the mark on uncertain facts, a sentence per unanswered ask-point, the
           refusal. The templates are in the config (`targets`), and a record keeps
           everything they need:
               python -m atomic.label --targets --render --output-dir DIR
           applies changed templates without calling a model.

Each record also says which pool facts the positive and the negative response give
(`given`): that share is the coverage of a response inside the ask-points.

Outputs in <output-dir>:
  targets.jsonl         one line per record (append-only)
  targets_stats.json    behaviour against the dataset's own decision, pool sizes, sentences
                        replaced or flagged by the check, pooled coverage of the responses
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
LIST_DATASETS = ("qampari",)    # their answers are lists of items, not sentences
SIDES = ("chosen", "rejected")


# ------------------------------------------------------------------ pool (no model)

def _supporting(claim):
    """Documents that support a claim, the clear ones first."""
    verdicts = [v for v in claim["fact"]["docs"] if v["support"]]
    return [v["doc"] for v in sorted(verdicts, key=lambda v: (not v["clear"], v["doc"]))]


def _absorb(fact, level, hits, docs, origins):
    if level == "1":
        fact["level"] = "1"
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
        _absorb(fact, claim["label"], claim["hits"], _supporting(claim), [claim["cid"]])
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
        for claim, _ in members:
            _absorb(fact, level, claim["hits"], _supporting(claim), [claim["cid"]])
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
                _absorb(other, fact["level"], fact["hits"], fact["docs"], fact["origins"])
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
    choose the citations; `check` is set later, when the check does not hold the sentence."""
    return {"text": text, "facts": [fact["pid"] for fact in facts], "also": list(also),
            "written_by": written_by, "hedged": all(fact["level"] == "4" for fact in facts),
            "citations": cite(facts, limit), "check": None}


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
        part = _body(sentence)
        if marks and sentence["hedged"]:
            part += " " + templates["hedge_mark"]
        if sentence["citations"]:
            part += " " + "".join(f"[{number}]" for number in sentence["citations"])
        parts.append(part)
    answer = ", ".join(parts) + "." if target["form"] == "list" else " ".join(part + "." for part in parts)
    return " ".join([answer] + gaps)


# ------------------------------------------------------------------ check (models)

async def audit(pipeline, gates, gold, target, templates, labeling):
    """Label the written answer like a response. Returns (the labelled side, {index of a
    sentence that did not hold: why}): "unsupported" for a claim without support or a
    sentence that could not be split, "citation" when the documents support every claim
    but the cited ones do not."""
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
    failed = {owner[unit["idx"]]: "unsupported" for unit in side["sentences"]
              if unit["status"] not in ("passed", "warning")}
    for claim in side["claims"]:
        if claim["label"] in ("3", "insufficient"):
            failed.update({owner[idx]: "unsupported" for idx in claim["sources"]})
        elif claim["cited_support"] is False:
            for idx in claim["sources"]:
                failed.setdefault(owner[idx], "citation")
    return side, dict(sorted(failed.items()))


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
        self.pipeline = Pipeline(cfg, llm, nli, stats)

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
        plan = coverage(gold["ask_points"], [{"label": fact["level"], "hits": fact["hits"]}
                                             for fact in pool])
        refuses = bool((response.get("chosen") or {}).get("refusal"))
        target = {
            "form": form, "ask_points": gold["ask_points"], "readings": gold.get("readings") or [],
            "pool": pool, "points": plan["points"], "chosen_refuses": refuses,
            "sentences": [], "replaced": {}, "audit": None,
        }
        settle_behaviour(target, self.cfg)
        if form == "list":
            target["sentences"] = [_sentence(fact["text"], [fact], "fact", limit) for fact in pool]
        elif pool:
            written = await self._write(gold["question"], pool)
            target["sentences"], counts = settle(
                written, pool, limit, await restated(written, pool, self.entails))
            if self.cfg["audit"]:
                side, failed = await audit(self.pipeline, self.gates, gold, target,
                                           self.cfg, self.labeling)
                by_pid = {fact["pid"]: fact for fact in pool}
                kept = []
                for index, sentence in enumerate(target["sentences"]):
                    own = [by_pid[pid] for pid in sentence["facts"] + sentence["also"]]
                    if index in failed and not _word_for_word(sentence, own):
                        counts["unsupported"] += 1
                        kept += [_sentence(fact["text"], [fact], "fact", limit) for fact in own]
                    else:                       # the fact itself fails: nothing to fall back on
                        if index in failed:
                            counts["check_disagrees_on_fact"] += 1
                            sentence["check"] = failed[index]
                        kept.append(sentence)
                target["sentences"] = kept
                target["audit"] = {
                    "failed_sentences": sorted(failed), "behaviour": side["coverage"]["behaviour"],
                    "claims": [{"text": claim["text"], "label": claim["label"],
                                "sources": claim["sources"], "cited_support": claim["cited_support"]}
                               for claim in side["claims"]]}
            target["replaced"] = {name: n for name, n in counts.items() if n}
        self._count(f"target.{target['behaviour']}")
        return target


def _word_for_word(sentence, facts):
    return len(facts) == 1 and normalize(sentence["text"]) == normalize(facts[0]["text"])


def settle_behaviour(target, cfg):
    """Set the behaviour of a target under the current config, next to the one the evidence
    alone gives. The sentences are written for every record with facts, so a change of the
    switches needs no model."""
    readings = target.get("readings") or []
    target["evidence_behaviour"], _ = decide(target["points"], readings, False, target["pool"], cfg)
    target["behaviour"], target["unanswered"] = decide(
        target["points"], readings, target["chosen_refuses"], target["pool"], cfg)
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
        facts = [fact for r in rows for fact in r["pool"]]
        sentences = [s for r in rows for s in r["sentences"]]
        origin = collections.Counter(
            "+".join(sorted({{"g": "gold", "c": "chosen", "r": "rejected"}[o[0]] for o in fact["origins"]}))
            for fact in facts)
        table = collections.Counter(       # the evidence alone, whatever when_dataset_refuses says
            ("refuses" if r["chosen_refuses"] else "answers", r.get("evidence_behaviour") or r["behaviour"])
            for r in rows)
        with_pool = [r for r in rows if r["pool"]]
        audited = collections.Counter(claim["label"] for r in rows if r.get("audit")
                                      for claim in r["audit"]["claims"])
        replaced = collections.Counter()
        for r in rows:
            replaced.update(r.get("replaced") or {})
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
            "dataset_refuses__facts": sum(1 for r in rows if r["chosen_refuses"] and r["pool"]),
            "dataset_refuses__certain_facts": sum(
                1 for r in rows if r["chosen_refuses"] and any(f["level"] == "1" for f in r["pool"])),
            "records_with_facts": len(with_pool),
            "facts": len(facts),
            "facts_per_record_with_facts": _mean([len(r["pool"]) for r in with_pool]),
            "uncertain_facts": _mean([fact["level"] == "4" for fact in facts]),
            "fact_origins": dict(origin),
            "sentences": len(sentences),
            "sentences_written_by_model": sum(s["written_by"] == "model" for s in sentences),
            "sentences_hedged": _mean([s["hedged"] for s in sentences]),
            "replaced": dict(replaced),
            # sentences that are a fact word for word and did not hold in the check
            "sentences_failing_check": dict(collections.Counter(
                s["check"] for s in sentences if s.get("check"))),
            "failing_check_share": {
                name: _mean([bool(s.get("check")) for s in sentences if s["hedged"] == hedged])
                for name, hedged in (("certain", False), ("uncertain", True))},
            "target_words": _mean([len(r["target"].split()) for r in rows if r["behaviour"] != "refuse"]),
            # of the facts the documents can answer with, the share a response gives
            "pooled_coverage": {
                side: {"all_records": _mean([len(r["given"][side]) / len(r["pool"]) for r in with_pool]),
                       "answers_only": _mean([len(r["given"][side]) / len(r["pool"]) for r in with_pool
                                              if not r["refused"][side]])}
                for side in SIDES},
        }
        if audited:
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


def rerender(cfg, output_dir):
    """Apply the current templates to the targets of a finished run; no model needed."""
    from .label import read_records
    path = os.path.join(output_dir, "targets.jsonl")
    records = list(read_records(path).values())
    if not records:
        print(f"{path} 不存在或是空的。", file=sys.stderr)
        return 1
    changed = 0
    for record in records:
        record.setdefault("readings", [])
        settle_behaviour(record, cfg["targets"])
        text = render(record, cfg["targets"])
        changed += text != record["target"]
        record["target"] = text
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
