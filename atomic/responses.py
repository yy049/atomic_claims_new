"""Stage 2, model-output side: label the claims of the responses that ship with a question.

    python -m atomic.label --responses --output-dir outputs_pilot_v3

For every record of a finished gold-side run (<output-dir>/labels.jsonl) the positive
response of the training data (`chosen`) and the negative one (`rejected`) are split into
atomic claims by the stage-1 pipeline and sent through the same three gates, against the
same documents, with the ask-points and question variants the gold-side run stored.
Refusals have no claims. Records that show the same response to the same question and
documents share one labelling. Citation markers ("[2]") are taken out before the split and
kept per sentence, so every claim knows which documents its sentence cited.

QAMPARI responses are bare lists ("Cast Away [2], Big [4]."), not sentences: each item
becomes a claim the way stage 1 treats a QAMPARI answer (question + item), and keeps its
own citations.

Outputs in <output-dir>:
  responses.jsonl        one line per question: {"chosen": {...}, "rejected": {...}}, each
                         with its sentences, labelled claims and coverage (append-only)
  responses_stats.json   label distribution of positive vs negative responses, citations
  responses_errors.jsonl questions that failed in this run
"""
import asyncio
import collections
import json
import os
import re
import sys
import time

from .data import Sample
from .evidence import Doc, is_refusal
from .gates import LABELS, Gates, coverage
from .llm import LLMClient
from .nli import NLIService
from .pipeline import Pipeline

SIDES = ("chosen", "rejected")
_MARK = re.compile(r"\s*\[(\d+)\]")
_MARKS = re.compile(r"((?:\s*\[\d+\])+)")
_SEPARATOR = re.compile(r"\s*[,;]\s*(?:and\s+)?")
_CUT_MARK = re.compile(r"\s*\[\d*$")          # a response that ends inside a citation marker
# Responses are decomposed like ELI5 answers: free prose in which a sentence may carry
# no information ("Based on the search results, ...") or an opinion.
PROSE = "eli5"


def strip_citations(text):
    """"A [1][2]. B [3]." -> ("A. B.", [(1, 1), (1, 2), (5, 3)]): the text without citation
    markers, and for every marker its position in that text and its document number."""
    pieces, marks, last, length = [], [], 0, 0
    for match in _MARK.finditer(text):
        piece = text[last:match.start()]
        pieces.append(piece)
        length += len(piece)
        marks.append((length, int(match.group(1))))
        last = match.end()
    pieces.append(text[last:])
    return "".join(pieces), marks


def sentence_citations(units, marks):
    """unit idx -> documents cited by that sentence. A marker belongs to the sentence it
    stands in or directly after."""
    cited = {unit["idx"]: [] for unit in units}
    starts = [(unit["span"][0], unit["idx"]) for unit in units if unit.get("span")]
    for position, number in marks:
        before = [idx for start, idx in starts if start < position]
        owner = before[-1] if before else starts[0][1] if starts else None
        if owner is not None and number not in cited[owner]:
            cited[owner].append(number)
    return cited


def list_items(text):
    """The items of a response written as a list, each with the documents it cites:
    "A [1], B [2][3]." -> [("A", [1]), ("B", [2, 3])].

    An item ends at its citation markers, so a name with a comma in it stays whole; what
    follows the last marker is split at commas, unless the response was cut off inside the
    marker of that last item. [] when the text is not such a list, that is, when something
    other than a comma follows a citation."""
    parts = _MARKS.split(text.strip())
    names, tail = parts[0:-1:2], parts[-1].strip()
    if any(not _SEPARATOR.match(name) for name in names[1:]):
        return []
    items = [[_SEPARATOR.sub("", name, count=1).strip() if n else name.strip(),
              [int(number) for number in _MARK.findall(marks)]]
             for n, (name, marks) in enumerate(zip(names, parts[1::2]))]
    tail = tail[:-1].strip() if tail.endswith(".") else tail
    cut = _CUT_MARK.search(tail)
    if cut and items:                           # "..., The Good, the Bad and the Ugly ["
        items.append([tail[:cut.start()].lstrip(",; ").strip(), []])
    elif any(ch.isalnum() for ch in tail):      # items without a citation
        items += [[name.strip(), []] for name in _SEPARATOR.split(tail.lstrip(",; "))]
    elif tail and items:                        # "Rock On [5]!", "Up (2009 film [2])"
        items[-1][0] += tail
    return [(name, cited) for name, cited in items if any(ch.isalnum() for ch in name)]


async def _decompose(pipeline, record, side, text, labeling):
    """(form, units, claims of the stage-1 pipeline, unit idx -> cited documents)."""
    known = range(1, len(record["docs"]) + 1)
    items = list_items(text) if record["dataset"] == "qampari" else []
    if len(items) > 1 or (items and len(items[0][0].split()) <= labeling["list_item_words"]):
        sample = Sample(f"{record['id']}#{side}", "qampari", record["question"],
                        answers=[{"text": name, "aliases": []} for name, _ in items])
        result, _ = await pipeline.process_sample(sample, {}, lambda unit: None)
        cited = {idx: [n for n in dict.fromkeys(numbers) if n in known]
                 for idx, (_, numbers) in enumerate(items)}
        return "list", result, cited
    clean, marks = strip_citations(text)
    sample = Sample(f"{record['id']}#{side}", PROSE, record["question"], answer=clean)
    result, _ = await pipeline.process_sample(sample, {}, lambda unit: None)
    return "prose", result, sentence_citations(result["units"],
                                               [(at, n) for at, n in marks if n in known])


async def label_response(pipeline, gates, record, side, labeling):
    text = record.get(side) or ""
    out = {"text": text, "refusal": is_refusal(text), "sentences": [], "claims": [],
           "opinions": 0, "claims_left_out": 0}
    if not text.strip() or out["refusal"]:
        return {**out, "coverage": coverage(record["ask_points"], [])}
    out["form"], result, cited = await _decompose(pipeline, record, side, text, labeling)
    # "sentences" are the units the response was split into: sentences, or list items
    out["sentences"] = [{"idx": unit["idx"], "text": unit["text"], "status": unit["status"],
                         "citations": cited[unit["idx"]]} for unit in result["units"]]
    claims = []
    for claim in result["claims"]:
        if labeling["factual_only"] and claim["type"] == "opinion":
            out["opinions"] += 1
            continue
        claims.append({"cid": f"{side[0]}{claim['id']}", "text": claim["text"],
                       "flags": claim["flags"], "sources": claim["sources"],
                       "citations": sorted({n for idx in claim["sources"] for n in cited[idx]})})
    out["claims_left_out"] = max(0, len(claims) - labeling["max_claims"])
    docs = [Doc(doc["idx"], doc["title"], doc["text"]) for doc in record["docs"]]
    out["claims"] = await gates.label_claims(record["question"], docs, record["ask_points"],
                                             record["variants"], claims[:labeling["max_claims"]])
    for claim in out["claims"]:                 # does a document the sentence cites support it?
        claim["cited_support"] = (bool(set(claim["citations"]) & set(claim["fact"]["supporting_docs"]))
                                  if claim["citations"] else None)
    return {**out, "coverage": coverage(record["ask_points"], out["claims"])}


def _share(part, whole):
    return round(part / whole, 4) if whole else None


def summarize(records):
    """Per dataset and side: how the responses decompose and how their claims are labelled."""
    summary = {}
    for dataset in sorted({r["dataset"] for r in records}) + ["all"]:
        rows = [r for r in records if dataset in ("all", r["dataset"])]
        if not rows:
            continue
        figures = {"questions": len(rows)}
        for side in SIDES:
            responses = [r[side] for r in rows if r[side]["text"].strip()]
            answered = [r for r in responses if not r["refusal"]]
            claims = [c for r in answered for c in r["claims"]]
            labels = collections.Counter(c["label"] for c in claims)
            cited = [c for c in claims if c["cited_support"] is not None]
            sentences = collections.Counter(s["status"] for r in answered for s in r["sentences"])
            figures[side] = {
                "responses": len(responses),
                "refusals": sum(r["refusal"] for r in responses),
                "answers_written_as_list": sum(1 for r in answered if r.get("form") == "list"),
                "sentences": dict(sentences),
                "opinions_left_out": sum(r["opinions"] for r in answered),
                "claims": len(claims),
                "claims_left_out": sum(r.get("claims_left_out", 0) for r in answered),
                "claims_per_answer": round(len(claims) / len(answered), 2) if answered else None,
                "labels": {label: labels[label] for label in LABELS},
                "label_share": {label: _share(labels[label], len(claims)) for label in LABELS},
                "answers_without_claims": sum(1 for r in answered if not r["claims"]),
                # what the response's own claims amount to: does anything supported answer the question?
                "behaviour_of_answers": dict(collections.Counter(
                    r["coverage"]["behaviour"] for r in answered)),
                "claims_with_citation": len(cited),
                "cited_document_supports": _share(sum(c["cited_support"] for c in cited), len(cited)),
                "supported_only_by_uncited": sum(
                    1 for c in cited if not c["cited_support"] and c["fact"]["status"] == "supported"),
                "conflict_types": dict(collections.Counter(
                    v["conflict_type"] for c in claims for v in c["fact"]["docs"]
                    if v.get("contradicts"))),
                "answer_gate_flip_rate": _share(sum(c["flipped"] for c in claims), len(claims)),
            }
        # Gold-side view of the same question next to what the positive response does.
        table = collections.Counter(
            ("refuses" if r["chosen"]["refusal"] else "answers", r["gold_behaviour"])
            for r in rows if r["chosen"]["text"].strip() and r.get("gold_behaviour"))
        figures["chosen_vs_gold_behaviour"] = {
            f"chosen_{theirs}__gold_{ours}": n for (theirs, ours), n in sorted(table.items())}
        summary[dataset] = figures
    return summary


async def run(cfg, output_dir):
    from .label import read_records
    gold = read_records(os.path.join(output_dir, "labels.jsonl"))
    if not gold:
        print(f"{output_dir}/labels.jsonl 不存在或是空的：先跑标准答案侧（不带 --responses）。",
              file=sys.stderr)
        return 1
    out_path = os.path.join(output_dir, "responses.jsonl")
    done = read_records(out_path)
    todo = [record for record in gold.values() if record["id"] not in done]
    print(f"{len(gold)} 题，已完成 {len(gold) - len(todo)} 题，待处理 {len(todo)} 题")

    stats = {}
    nli = NLIService(cfg["nli"], stats)
    llm = LLMClient(cfg["llm"], stats)
    gates = Gates(cfg, llm, nli, stats)
    pipeline = Pipeline(cfg, llm, nli, stats, raise_errors=True)
    slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
    started = time.time()
    finished = failed = 0
    shared = {}                                 # (evidence, side, text) -> the task labelling it

    def labelled(record, side):
        key = (record.get("evidence_key") or record["id"], side, record.get(side) or "")
        if key in shared:
            stats["responses_sharing_labels"] = stats.get("responses_sharing_labels", 0) + 1
        else:
            shared[key] = asyncio.ensure_future(
                label_response(pipeline, gates, record, side, cfg["labeling"]))
        return shared[key]

    with open(out_path, "a", encoding="utf-8") as out, \
            open(os.path.join(output_dir, "responses_errors.jsonl"), "w", encoding="utf-8") as errors:
        async def one(record):
            nonlocal finished, failed
            async with slots:
                if pipeline.aborted:            # the model server is gone: leave the rest for a rerun
                    failed += 1
                    return
                try:
                    sides = await asyncio.gather(*[labelled(record, side) for side in SIDES])
                except Exception as err:        # the question is retried on the next run
                    failed += 1
                    print(f"[error] {record['id']}: {err!r}", file=sys.stderr)
                    errors.write(json.dumps({"id": record["id"], "error": repr(err)},
                                            ensure_ascii=False) + "\n")
                    errors.flush()
                    return
            result = {"id": record["id"], "dataset": record["dataset"], "question": record["question"],
                      "ask_points": record["ask_points"],
                      "gold_behaviour": record["coverage"]["behaviour"],
                      **dict(zip(SIDES, sides))}
            done[record["id"]] = result
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 25 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(todo)} 题 "
                      f"({finished / (time.time() - started):.2f}/s)", flush=True)

        await asyncio.gather(*(one(record) for record in todo))

    if pipeline.aborted:
        print(f"中止：{pipeline.aborted}", file=sys.stderr)
    summary = summarize([done[i] for i in gold if i in done])
    summary["run"] = {
        "seconds": round(time.time() - started, 1), "items_done_now": finished, "items_failed": failed,
        **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}}
    with open(os.path.join(output_dir, "responses_stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=2, ensure_ascii=False))
    print(f"responses -> {out_path}")
    llm.close()
    nli.close()
    return 1 if failed else 0
