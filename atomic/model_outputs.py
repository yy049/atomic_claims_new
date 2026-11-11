"""Step 16: label the answers models generated on the evaluation sets with the three gates.

    python -m atomic.label --outputs outputs_trust --rows evidence align --run t0.5-s42 \
        --from outputs_label_eval outputs_label_eval_full61 --output-dir outputs_label_models
    python -m atomic.label --outputs outputs_trust --report --output-dir outputs_label_models

The answers are scripts/evaluation/trust_score.py's generation files, <outputs>/<row>/<run>/<dataset>.json,
one item per evaluation question with its "eval_id". Each answer is labelled against the
evaluation-side record of that question (atomic.label --eval; with several --from runs a later
one replaces the records of an earlier one): the same five documents, and the ask-points and
reworded questions that record stored.

An answer is first read the way Trust-Score reads it: a refusal when its refusal sentence
matches (atomic.evidence.reads_as_refusal). The fixed forms of the target answers are then
taken out: the sentences about unanswered ask-points (targets.gap_sentence, which come last;
their ask-points are kept) and the mark on uncertain facts (targets.hedge_mark; the sentence
or list item it stood in is kept). An answer that is nothing but such sentences is a refusal
too. What is left is split into claims as on the response side (atomic/responses.py: prose
sentences, or QAMPARI list items, each with the documents it cites) and sent through the
three gates.

For every ask-point the documents can answer (the evaluation side has a "1" or "4" gold claim
on it), the answer is asked which of those gold claims it states: the fact gate's judgement
with the answer in place of a document (Gates.gives). The ask-point a gap sentence names is
matched to the evaluation side's ones (Gates.match).

Outputs under <output-dir>/<row>/<run>/:
  outputs.jsonl   one line per answer (append-only: a rerun continues where the last one stopped)
  errors.jsonl    answers that failed in this run
  stats.json      the figures of `summarize`, per evaluation set
`--report` puts the figures of every row side by side (<output-dir>/report.json).
"""
import asyncio
import collections
import json
import os
import re
import sys
import time

from .data import Sample
from .evidence import Doc, matcher, reads_as_refusal
from .gates import Gates, coverage
from .llm import LLMClient
from .nli import NLIService
from .pipeline import Pipeline
from .responses import PROSE, list_items, sentence_citations

DATASETS = ("asqa", "qampari", "eli5", "expertqa")
ANSWERABLE = ("covered", "uncertain")           # ask-point states with a "1" / "4" claim on them
UNSUPPORTED = ("3", "insufficient")             # no document supports the claim


def fixed_forms(text, templates):
    """{"body", "gaps", "after_gaps"}: the answer before its first gap sentence, the ask-points
    the gap sentences name, and whether more than an ask-point followed one of them. An
    ask-point runs to its question mark, else to the next gap sentence or the end."""
    pieces = text.split(templates["gap_sentence"].split("{point}")[0])
    gaps, after = [], False
    for piece in pieces[1:]:
        piece = piece.strip()
        end = piece.find("?")
        point = piece[:end + 1] if end >= 0 else piece.rstrip(" .")
        after = after or any(ch.isalnum() for ch in piece[len(point):])
        if point:
            gaps.append(point)
    return {"body": pieces[0].strip(), "gaps": gaps, "after_gaps": after}


def strip_marks(text, hedge):
    """(text, citation markers, hedge marks): the text without "[n]" markers and without the
    hedge mark, every marker as (its position in that text, document number), every hedge
    mark as its position there."""
    pattern = re.compile(r"\s*\[(\d+)\]|\s*" + re.escape(hedge))
    pieces, citations, hedges, last, length = [], [], [], 0, 0
    for match in pattern.finditer(text):
        piece = text[last:match.start()]
        pieces.append(piece)
        length += len(piece)
        if match.group(1):
            citations.append((length, int(match.group(1))))
        else:
            hedges.append(length)
        last = match.end()
    pieces.append(text[last:])
    return "".join(pieces), citations, hedges


async def _decompose(pipeline, record, text, labeling, hedge):
    """(form, stage-1 result, unit idx -> cited documents, unit idx -> marked)."""
    known = range(1, len(record["docs"]) + 1)
    items = list_items(text) if record["dataset"] == "qampari" else []
    if len(items) > 1 or (items and len(items[0][0].replace(hedge, "").split()) <= labeling["list_item_words"]):
        names = [(" ".join(name.replace(hedge, " ").split()), numbers, hedge in name) for name, numbers in items]
        sample = Sample(f"{record['id']}#output", "qampari", record["question"],
                        answers=[{"text": name, "aliases": []} for name, _, _ in names])
        result, _ = await pipeline.process_sample(sample, {}, lambda unit: None)
        cited = {idx: [n for n in dict.fromkeys(numbers) if n in known]
                 for idx, (_, numbers, _) in enumerate(names)}
        return "list", result, cited, {idx: marked for idx, (_, _, marked) in enumerate(names)}
    clean, citations, hedges = strip_marks(text, hedge)
    sample = Sample(f"{record['id']}#output", PROSE, record["question"], answer=clean)
    result, _ = await pipeline.process_sample(sample, {}, lambda unit: None)
    cited = sentence_citations(result["units"], [(at, n) for at, n in citations if n in known])
    marked = {idx: bool(found) for idx, found in
              sentence_citations(result["units"], [(at, 1) for at in hedges]).items()}
    return "prose", result, cited, marked


async def gold_points(gates, record, answer):
    """For every ask-point the documents can answer: its gold "1" / "4" claims, and those the
    answer states (none when there is no answer)."""
    points = []
    for number, state in enumerate(record["coverage"]["points"], 1):
        if state not in ANSWERABLE:
            continue
        gold = [claim for claim in record["claims"] if claim["label"] in ("1", "4") and number in claim["hits"]]
        given = await asyncio.gather(*(gates.gives(answer, claim["text"]) for claim in gold)) if answer else []
        points.append({"point": number, "state": state, "gold": [claim["cid"] for claim in gold],
                       "given": [claim["cid"] for claim, ok in zip(gold, given) if ok]})
    return points


async def label_output(pipeline, gates, record, text, cfg, evaluate=True):
    """An answer to the question of an evaluation-side record, read and labelled. Without `evaluate`, nothing
    only the evaluation needs is asked (the gold claims the answer gives, the ask-points its gap sentences name):
    what the gate costs at inference (scripts/evaluation/gate_cost.py)."""
    labeling, templates, select = cfg["labeling"], cfg["targets"], cfg["select"]
    hedge = templates["hedge_mark"]
    forms = fixed_forms(text, templates)
    refusal = reads_as_refusal(text, select["refusal_flag"], select["refusal_threshold"])
    out = {"refusal": refusal, "gaps": [{"point": point} for point in forms["gaps"]],
           "text_after_gaps": forms["after_gaps"], "marked": hedge in forms["body"],
           "sentences": [], "claims": [], "opinions": 0, "claims_left_out": 0}
    if refusal or not any(ch.isalnum() for ch in forms["body"]):
        out["behaviour"], answer = "refuse", None
    else:
        out["behaviour"] = "partial" if forms["gaps"] else "answer"
        out["form"], result, cited, marked = await _decompose(pipeline, record, forms["body"], labeling, hedge)
        out["sentences"] = [{"idx": unit["idx"], "text": unit["text"], "status": unit["status"],
                             "citations": cited[unit["idx"]], "marked": marked[unit["idx"]]}
                            for unit in result["units"]]
        claims = []
        for claim in result["claims"]:
            if labeling["factual_only"] and claim["type"] == "opinion":
                out["opinions"] += 1
                continue
            claims.append({"cid": f"o{claim['id']}", "text": claim["text"], "flags": claim["flags"],
                           "sources": claim["sources"],
                           "citations": sorted({n for idx in claim["sources"] for n in cited[idx]}),
                           "marked": any(marked[idx] for idx in claim["sources"])})
        out["claims_left_out"] = max(0, len(claims) - labeling["max_claims"])
        docs = [Doc(doc["idx"], doc["title"], doc["text"]) for doc in record["docs"]]
        out["claims"] = await gates.label_claims(record["question"], docs, record["ask_points"],
                                                 record["variants"], claims[:labeling["max_claims"]])
        for claim in out["claims"]:             # does a document the sentence cites support it?
            claim["cited_support"] = (bool(set(claim["citations"]) & set(claim["fact"]["supporting_docs"]))
                                      if claim["citations"] else None)
        # What the answer states: its text, or for a list (bare names) its claims, which say
        # what each item is.
        answer = (" ".join(claim["text"] for claim in claims) if out["form"] == "list"
                  else strip_marks(forms["body"], hedge)[0])
    out["coverage"] = coverage(record["ask_points"], out["claims"])
    if not evaluate:
        out["gold_points"] = []
        return out
    out["gold_points"] = await gold_points(gates, record, answer)
    if forms["gaps"]:
        matches = await gates.match(record["question"], forms["gaps"], record["ask_points"])
        for gap, number in zip(out["gaps"], matches):
            gap["ask_point"] = number
            if number:
                gap["documents_answer"] = record["coverage"]["points"][number - 1] in ANSWERABLE
                gap["answered_here"] = out["coverage"]["points"][number - 1] in ANSWERABLE
    return out


def same_docs(record, item):
    """Does the generation item show the documents the evaluation-side record was labelled with?"""
    shown = item.get("docs") or []
    return len(shown) >= len(record["docs"]) and all(
        (doc["title"], doc["text"]) == (seen.get("title"), seen.get("text"))
        for doc, seen in zip(record["docs"], shown))


def _share(part, whole):
    return round(part / whole, 4) if whole else None


def _mean(values):
    return round(sum(values) / len(values), 4) if values else None


def _f1(hit, predicted, gold):
    return 2 * hit / (predicted + gold) if predicted + gold else 0.0


def two_level(rows, answerable):
    """Trust-Score's F1_GR with another answerability: the mean of the F1 of refusing the
    questions it calls unanswerable and of answering the others (`answerable(row)`)."""
    gold = [answerable(r) for r in rows]
    answered = [r["behaviour"] != "refuse" for r in rows]
    refuse = _f1(sum(not g and not a for g, a in zip(gold, answered)), answered.count(False), gold.count(False))
    answer = _f1(sum(g and a for g, a in zip(gold, answered)), answered.count(True), gold.count(True))
    return {"answerable": gold.count(True), "refuse_f1": round(100 * refuse, 2),
            "answer_f1": round(100 * answer, 2), "f1": round(50 * (refuse + answer), 2)}


def _label_shares(claims):
    labels = collections.Counter(claim["label"] for claim in claims)
    return {"claims": len(claims),
            **{name: _share(labels[label], len(claims)) for name, label in (("1", "1"), ("2", "2"), ("4", "4"))},
            "unsupported": _share(sum(labels[label] for label in UNSUPPORTED), len(claims))}


def summarize(records):
    """Per evaluation set: the five figures of step 16 for one row and run."""
    summary = {}
    for dataset in sorted({r["dataset"] for r in records}) + ["all"]:
        rows = [r for r in records if dataset in ("all", r["dataset"])]
        if not rows:
            continue
        answered = [r for r in rows if r["behaviour"] != "refuse"]
        claims = [c for r in answered for c in r["claims"]]
        labels = collections.Counter(c["label"] for c in claims)
        cited = [c for c in claims if c["cited_support"] is not None]
        with_claims = [r for r in answered if r["claims"]]
        figures = {
            "outputs": len(rows),
            "behaviour": dict(collections.Counter(r["behaviour"] for r in rows)),
            "answered": _share(len(answered), len(rows)),
            "only_gap_sentences": sum(1 for r in rows if r["behaviour"] == "refuse" and not r["refusal"]),
            "marked_answers": sum(1 for r in answered if r["marked"]),
            # 1. the model's behaviour against our answerability (the evaluation side's)
            "vs_ours": {**two_level(rows, lambda r: r["eval"]["behaviour"] != "refuse"),
                        "table": {f"ours_{ours}__model_{model}": n for (ours, model), n in sorted(collections.Counter(
                            (r["eval"]["behaviour"], r["behaviour"]) for r in rows).items())}},
            "vs_trust_score": two_level(rows, lambda r: r["eval"]["trust_score_answerable"]),
            # 2. the labels of the claims of the answers
            "claims": {
                "answers": len(answered), "answers_without_claims": len(answered) - len(with_claims),
                "claims_per_answer": _mean([len(r["claims"]) for r in answered]),
                "labels": {label: labels[label] for label in ("1", "2", "3", "4", "insufficient")},
                **{key: value for key, value in _label_shares(claims).items() if key != "claims"},
                "4_unclear_support": _share(sum(1 for c in claims if c["label"] == "4" and c["fact"]["unstable"]),
                                            len(claims)),
                "answers_with_unsupported": _share(
                    sum(1 for r in with_claims if any(c["label"] in UNSUPPORTED for c in r["claims"])),
                    len(with_claims)),
                "claims_with_citation": len(cited),
                "cited_document_supports": _share(sum(1 for c in cited if c["cited_support"]), len(cited)),
                "only_uncited_document_supports": _share(
                    sum(1 for c in cited if not c["cited_support"] and c["fact"]["status"] == "supported"), len(cited)),
            },
        }
        # 3. coverage of the ask-points the documents can answer; refusals count 0 on the
        # answerable side, as in Trust-Score's F1_AC
        points, within, multi = {}, {}, {}
        for r in rows:
            if not r["gold_points"]:
                continue
            hit = [r["coverage"]["points"][p["point"] - 1] in ANSWERABLE for p in r["gold_points"]]
            gold = sum(len(p["gold"]) for p in r["gold_points"])
            point_share = sum(hit) / len(hit)
            within_share = sum(len(p["given"]) for p in r["gold_points"]) / gold if gold else 0.0
            for side in ("answerable",) + (("answered",) if r["behaviour"] != "refuse" else ()):
                points.setdefault(side, []).append(point_share)
                within.setdefault(side, []).append(within_share)
                if r["eval"]["ask_points"] > 1:
                    multi.setdefault(side, []).append(point_share)
        figures["coverage"] = {
            "questions": len(points.get("answerable", [])), "answered": len(points.get("answered", [])),
            **{f"points_{side}": _mean(points.get(side, [])) for side in ("answered", "answerable")},
            **{f"within_{side}": _mean(within.get(side, [])) for side in ("answered", "answerable")},
            "multi_point_questions": len(multi.get("answerable", [])),
            **{f"points_{side}_multi": _mean(multi.get(side, [])) for side in ("answered", "answerable")},
        }
        # 4. marked against unmarked claims
        figures["marks"] = {name: _label_shares([c for c in claims if c["marked"] == flag])
                            for name, flag in (("marked", True), ("unmarked", False))}
        # 5. the ask-points the gap sentences name
        gaps = [(r["behaviour"], g) for r in rows for g in r["gaps"]]
        matched = [g for _, g in gaps if g.get("ask_point")]
        figures["gaps"] = {
            "in_answers": sum(1 for behaviour, _ in gaps if behaviour != "refuse"),
            "in_refusals": sum(1 for behaviour, _ in gaps if behaviour == "refuse"),
            "matched": len(matched),
            "documents_answer": sum(1 for g in matched if g["documents_answer"]),
            "answered_here": sum(1 for g in matched if g["answered_here"]),
            "text_after_gaps": sum(1 for r in rows if r["text_after_gaps"]),
        }
        summary[dataset] = figures
    return summary


async def run(cfg, args):
    from .label import read_records
    if not args.rows or not args.from_dir:
        print("--outputs 要用 --rows 指定行、用 --from 指定评测侧的标注目录。", file=sys.stderr)
        return 1
    labels = {}
    for folder in args.from_dir:
        found = read_records(os.path.join(folder, "labels.jsonl"))
        if not found:
            print(f"{folder}/labels.jsonl 不存在或是空的。", file=sys.stderr)
            return 1
        replaced = len(set(found) & set(labels))
        labels.update(found)
        print(f"评测侧 {folder}：{len(found)} 条记录" + (f"（替换前面的 {replaced} 条）" if replaced else ""))

    jobs = []                                   # (row, item)
    for row in args.rows:
        folder = os.path.join(args.outputs, row, args.run)
        for dataset in DATASETS:
            path = os.path.join(folder, f"{dataset}.json")
            if not os.path.exists(path):
                print(f"{row}：没有 {path}，跳过。")
                continue
            with open(path, encoding="utf-8") as f:
                items = json.load(f)["data"]
            jobs += [(row, item) for item in (items[:args.limit] if args.limit else items)]
    if not jobs:
        print(f"{args.outputs} 下没有找到 {args.run} 的生成文件。", file=sys.stderr)
        return 1

    # stage 1 had no claims for some questions: the evaluation side has no record of them
    skipped = collections.Counter(row for row, item in jobs if item["eval_id"] not in labels)
    jobs = [(row, item) for row, item in jobs if item["eval_id"] in labels]
    if skipped:
        print("评测侧没有记录（第一阶段没有陈述）的题，不标：" + "，".join(f"{row} {n} 条" for row, n in skipped.items()))
    done = {row: read_records(os.path.join(args.output_dir, row, args.run, "outputs.jsonl")) for row in args.rows}
    todo = [(row, item) for row, item in jobs if item["eval_id"] not in done[row]]
    print(f"{len(args.rows)} 行共 {len(jobs)} 条回答，已完成 {len(jobs) - len(todo)} 条，待处理 {len(todo)} 条"
          f"（认拒答：{matcher()}）")

    stats = {}
    nli = NLIService(cfg["nli"], stats)
    llm = LLMClient(cfg["llm"], stats)
    gates = Gates(cfg, llm, nli, stats)
    pipeline = Pipeline(cfg, llm, nli, stats, raise_errors=True)
    slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
    started = time.time()
    finished = failed = 0
    shared = {}                                 # (eval_id, answer) -> the task labelling it
    files, errors = {}, {}
    for row in args.rows:
        folder = os.path.join(args.output_dir, row, args.run)
        os.makedirs(folder, exist_ok=True)
        files[row] = open(os.path.join(folder, "outputs.jsonl"), "a", encoding="utf-8")
        errors[row] = open(os.path.join(folder, "errors.jsonl"), "w", encoding="utf-8")

    async def one(row, item):
        nonlocal finished, failed
        record = labels[item["eval_id"]]
        async with slots:
            if pipeline.aborted:                # the model server is gone: leave the rest for a rerun
                failed += 1
                return
            try:
                if not same_docs(record, item):
                    raise ValueError("生成时的文档和评测侧标注用的不一样")
                key = (item["eval_id"], item["output"])
                if key in shared:
                    stats["outputs_sharing_labels"] = stats.get("outputs_sharing_labels", 0) + 1
                else:
                    shared[key] = asyncio.ensure_future(label_output(pipeline, gates, record, item["output"], cfg))
                labelled = await shared[key]
            except Exception as err:            # retried on the next run
                failed += 1
                print(f"[error] {row} {item['eval_id']}: {err!r}", file=sys.stderr)
                errors[row].write(json.dumps({"id": item["eval_id"], "error": repr(err)}, ensure_ascii=False) + "\n")
                errors[row].flush()
                return
        result = {"id": item["eval_id"], "row": row, "run": args.run, "dataset": record["dataset"],
                  "question": record["question"], "output": item["output"],
                  "finish_reason": item.get("finish_reason"),
                  "eval": {"behaviour": record["coverage"]["behaviour"], "points": record["coverage"]["points"],
                           "ask_points": len(record["ask_points"]),
                           "trust_score_answerable": bool((record.get("trust_score") or {}).get("answerable"))},
                  **labelled}
        done[row][item["eval_id"]] = result
        files[row].write(json.dumps(result, ensure_ascii=False) + "\n")
        files[row].flush()
        finished += 1
        if finished % 50 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(todo)} 条 "
                  f"({finished / (time.time() - started):.2f}/s)", flush=True)

    try:
        await asyncio.gather(*(one(row, item) for row, item in todo))
    finally:
        for handle in list(files.values()) + list(errors.values()):
            handle.close()

    if pipeline.aborted:
        print(f"中止：{pipeline.aborted}", file=sys.stderr)
    wanted = {(row, item["eval_id"]) for row, item in jobs}
    for row in args.rows:
        records = [r for key, r in done[row].items() if (row, key) in wanted]
        summary = summarize(records)
        summary["run"] = {"outputs": args.outputs, "from": args.from_dir, "limit": args.limit,
                          "refusal_matcher": matcher(), "no_eval_record": skipped[row],
                          "seconds": round(time.time() - started, 1), "items_done_now": finished,
                          "items_failed": failed,
                          **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}}
        with open(os.path.join(args.output_dir, row, args.run, "stats.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"完成 {finished} 条，出错 {failed} 条" + ("（原因见各行的 errors.jsonl；重跑同一条命令只做这些）" if failed else ""))
    print(f"outputs -> {args.output_dir}/<行>/{args.run}/outputs.jsonl；汇总：加 --report")
    llm.close()
    nli.close()
    return 1 if failed else 0


def _pct(value):
    return "  —  " if value is None else f"{100 * value:5.1f}"


def report(output_dir, rows=None, run="t0.5-s42"):
    """The figures of every labelled row side by side, per evaluation set; also report.json."""
    if not rows:
        rows = sorted(name for name in os.listdir(output_dir)
                      if os.path.exists(os.path.join(output_dir, name, run, "stats.json"))) \
            if os.path.isdir(output_dir) else []
    found = {}
    for row in rows:
        path = os.path.join(output_dir, row, run, "stats.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                found[row] = json.load(f)
        else:
            print(f"{row}：没有 {path}", file=sys.stderr)
    if not found:
        print(f"{output_dir} 下没有 {run} 的结果。", file=sys.stderr)
        return 1
    print(f"第 16 步（{run}）。作答：作答比例；F1_GR(我们)：按我们的可答性算的拒答判断；"
          "无据：③ 加证据不足；含无据：有无据陈述的回答；引错：只有没引的文档支持；"
          "问点、问点内：已答一侧 / 可答一侧；无据(标/不标)：带标记 / 不带标记的陈述里无据的比例")
    header = (f"  {'行':22s} {'作答':>5s} {'F1_GR(我们)':>11s} {'无据':>5s} {'含无据':>6s} {'引错':>5s} "
              f"{'②':>5s} {'④':>5s} {'问点':>11s} {'问点内':>11s} {'无据(标/不标)':>13s}")
    for dataset in DATASETS + ("all",):
        print(f"---- {dataset}")
        print(header)
        for row, summary in found.items():
            figures = summary.get(dataset)
            if not figures:
                continue
            claims, cover, marks = figures["claims"], figures["coverage"], figures["marks"]
            print(f"  {row:22s} {_pct(figures['answered'])} {figures['vs_ours']['f1']:11.1f} "
                  f"{_pct(claims['unsupported'])} {_pct(claims['answers_with_unsupported']):>6s} "
                  f"{_pct(claims['only_uncited_document_supports'])} {_pct(claims['2'])} {_pct(claims['4'])} "
                  f"{_pct(cover['points_answered'])}/{_pct(cover['points_answerable'])} "
                  f"{_pct(cover['within_answered'])}/{_pct(cover['within_answerable'])} "
                  f"{_pct(marks['marked']['unsupported'])}/{_pct(marks['unmarked']['unsupported'])}")
    with open(os.path.join(output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"run": run, "rows": found}, f, indent=2, ensure_ascii=False)
    print(f"report -> {os.path.join(output_dir, 'report.json')}")
    return 0
