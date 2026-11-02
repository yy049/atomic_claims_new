"""Small pilot: two ways of telling what the documents do not cover, without a gold answer (plan, 11-02).

    python scripts/evaluation/gap_pilot.py draw                      # no GPU
    bash scripts/cluster/run_job.sh gap --out-dir outputs_gap_pilot  # Qwen and NLI
    python scripts/evaluation/gap_pilot.py report                    # no GPU

Both methods see the question and its five documents, and name the things they did not find:

  list_check   list what a complete answer has to cover from the question alone (prompts.CHECKLIST_SYSTEM),
               answer each point from the documents only (prompts.POINT_ANSWER_SYSTEM), and check the
               answer with the fact gate. A point without an answer the gate supports is a gap.
  hypothesis   write the complete answer from what the model knows, several times and without documents
               (prompts.CLOSED_BOOK_SYSTEM), split it into claims as stage 1 does, and put the claims
               written alike together (`cluster`; how many samples wrote one estimates how much it is
               needed). Each goes through the fact and answer gates. On-topic claims are turned into the
               sub-question they answer (prompts.CLAIM_ASPECT_SYSTEM) and grouped by it (`group_aspects`):
               a sub-question is a gap only when the documents are silent on all its claims, so a wrong
               hypothesis the documents contradict, or answer otherwise, is not one.

They are judged alike on ASQA's human-written sub-questions and whether the short answer of each is in the
documents, so the truth does not depend on our pipeline. Gates.match asks which named thing asks the same as
each sub-question. Questions come from the training side (`draw`: one record per question from
outputs_label_full), so the evaluation sets stay untouched. The prompts are fixed before the run and neither
method is tuned on what it finds.

  recall     the missing sub-questions a gap sentence names
  false gap  the gap sentences that match sub-questions and only ones whose answer is in the documents
  unmatched  the gap sentences that match no sub-question (not an error in itself: the sub-questions are
             not exhaustive; these need reading)

Each method also has a control: everything it listed called a gap, without looking at the documents. What
decides is in configs/default.yaml gap_pilot and `verdict`, written down before the results: a method passes
on recall_line and false_gap_line at min_samples; when both pass the higher recall wins, then the lower false
gaps (only a difference whose interval excludes 0 counts), then fewer model calls.

Outputs in --out-dir: draw.jsonl; results.jsonl (one line per question, appended: rerun the same command to
continue), errors.jsonl, stats.json; report.json.
"""
import argparse
import asyncio
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic import prompts  # noqa: E402
from atomic.checks import normalize, overlap  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.data import Sample  # noqa: E402
from atomic.evidence import Doc  # noqa: E402
from atomic.gates import Gates  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.llm import LLMClient, LLMUnprocessable  # noqa: E402
from atomic.nli import NLIService  # noqa: E402
from atomic.pipeline import Pipeline  # noqa: E402
from atomic.responses import PROSE  # noqa: E402

METHODS = ("list_check", "hypothesis")
SUPPORTED_LABELS = ("1", "2", "4")


def distinct(texts):
    """The non-empty texts once each, in their order."""
    seen, out = set(), []
    for text in texts:
        key = normalize(text or "")
        if key and key not in seen:
            seen.add(key)
            out.append(text.strip())
    return out


class Tally:
    """Counts one method's calls to the model. Pipeline stops the client through `aborted`."""

    def __init__(self, llm):
        self._llm, self.calls = llm, 0

    @property
    def aborted(self):
        return self._llm.aborted

    @aborted.setter
    def aborted(self, value):
        self._llm.aborted = value

    async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None, seed=None):
        self.calls += 1
        return await self._llm.chat_json(messages, schema, name, max_tokens=max_tokens, temperature=temperature, seed=seed)


# ------------------------------------------------------------------ the sample

def draw_records(records, count, seed):
    """One record per question of the ASQA records whose sub-questions know what is in their documents."""
    by_question = {}
    for key in sorted(records):
        record = records[key]
        reference = record.get("reference") or {}
        in_docs = reference.get("in_docs")
        if record["dataset"] != "asqa" or not in_docs or len(in_docs) != len(reference["points"]) or len(in_docs) < 2:
            continue
        by_question.setdefault(normalize(record["question"]), record)
    questions = sorted(by_question)
    random.Random(seed).shuffle(questions)
    fields = ("id", "dataset", "question", "ask_points", "docs", "reference")
    return [{field: by_question[question][field] for field in fields} for question in questions[:count]]


# ------------------------------------------------------------------ list what is needed, then look for it

async def list_check(record, docs, llm, gates, cfg):
    """The points a complete answer has to cover, each with what the documents give for it."""
    question = record["question"]
    listed = await llm.chat_json(prompts.checklist_messages(question, cfg["max_points"]), prompts.CHECKLIST_SCHEMA,
                                 "checklist", max_tokens=cfg["list_tokens"])
    points = distinct(listed.get("points") or [])[:cfg["max_points"]]

    async def one(point):
        try:
            out = await llm.chat_json(prompts.point_answer_messages(question, point, docs), prompts.POINT_ANSWER_SCHEMA,
                                      "point_answer", max_tokens=cfg["short_tokens"])
        except LLMUnprocessable:
            return {"point": point, "answer": None, "fact": None, "gap": True}
        answer = (out.get("answer") or "").strip()
        if not out.get("found") or not answer:
            return {"point": point, "answer": None, "fact": None, "gap": True}
        status = (await gates.fact(answer, docs))["status"]
        return {"point": point, "answer": answer, "fact": status, "gap": status != "supported"}

    return list(await asyncio.gather(*(one(point) for point in points)))


# ------------------------------------------------------------------ hypothesize, then test

async def cluster(claims, entails, threshold):
    """[{"text", "origins"}]: (text, sample) pairs put together when one entails the other; the one that
    says more stays. Pairs with fewer words in common than `threshold` are not compared."""
    kept = []
    for text, origin in claims:
        settled = False
        for other in kept:
            if overlap(text, other["text"]) < threshold:
                continue
            said_by_other, says_other = await asyncio.gather(entails(other["text"], text), entails(text, other["text"]))
            if said_by_other or says_other:
                if says_other and not said_by_other:
                    other["text"] = text
                if origin not in other["origins"]:
                    other["origins"].append(origin)
                settled = True
                break
        if not settled:
            kept.append({"text": text, "origins": [origin]})
    return kept


def group_aspects(labelled):
    """The sub-questions on-topic claims answer, from [{"aspect", "label", "origins", "text"}]. How much a
    sub-question is needed: how many samples wrote a claim on it. It is a gap only when the documents are
    silent on all its claims: a claim they support, or contradict, shows they deal with it."""
    groups = {}
    for claim in labelled:
        key = normalize(claim["aspect"])
        group = groups.setdefault(key, {"aspect": claim["aspect"], "origins": [], "claims": [], "gap": True})
        group["origins"] = sorted(set(group["origins"]) | set(claim["origins"]))
        group["claims"].append({"text": claim["text"], "label": claim["label"]})
        group["gap"] = group["gap"] and claim["label"] == "insufficient"
    return list(groups.values())


async def hypothesize(record, docs, llm, gates, pipeline, cfg, cfg_all):
    """(sub-question groups, samples answered, hypotheses judged)."""
    question = record["question"]

    async def sample(number):
        try:
            out = await llm.chat_json(prompts.closed_book_messages(question), prompts.CLOSED_BOOK_SCHEMA, "closed_book",
                                      max_tokens=cfg["answer_tokens"], temperature=cfg["temperature"], seed=number + 1)
        except LLMUnprocessable:                # runaway output: this sample is left out
            return number, None
        return number, (out.get("answer") or "").strip()

    async def split(number, text):
        result, _ = await pipeline.process_sample(Sample(f"{record['id']}#h{number}", PROSE, question, answer=text),
                                                  {}, lambda unit: None)
        return [(claim["text"], number) for claim in result["claims"]
                if not (cfg_all["labeling"]["factual_only"] and claim["type"] == "opinion")]

    answers = [(n, text) for n, text in await asyncio.gather(*(sample(n) for n in range(cfg["samples"]))) if text]
    claims = [pair for pairs in await asyncio.gather(*(split(n, text) for n, text in answers)) for pair in pairs]

    async def entails(premise, hypothesis):
        return await pipeline.entails(premise, hypothesis, allow_judge=False)

    clusters = await cluster(claims, entails, cfg_all["targets"]["merge_overlap"])
    clusters.sort(key=lambda c: -len(c["origins"]))     # stable: the order they were written otherwise
    clusters = clusters[:cfg["max_hypotheses"]]
    labelled = await gates.label_claims(question, docs, record["ask_points"], [],
                                        [{"cid": f"h{n}", "text": c["text"], "origins": c["origins"]}
                                         for n, c in enumerate(clusters)])

    async def aspect(claim):
        try:
            out = await llm.chat_json(prompts.claim_aspect_messages(question, claim["text"]), prompts.CLAIM_ASPECT_SCHEMA,
                                      "claim_aspect", max_tokens=cfg["short_tokens"])
        except LLMUnprocessable:
            return None
        text = (out.get("question") or "").strip()
        return {"aspect": text, "label": claim["label"], "origins": claim["origins"], "text": claim["text"]} if text else None

    on_topic = [claim for claim in labelled if claim["hits"]]
    named = [found for found in await asyncio.gather(*(aspect(claim) for claim in on_topic)) if found]
    return group_aspects(named), len(answers), len(labelled)


# ------------------------------------------------------------------ one question

async def matched(gates, question, references, named):
    """For every sub-question, the number of the named thing that asks the same, 0 for none."""
    if not named:
        return [0] * len(references)
    return await gates.match(question, references, named)


async def judge_named(gates, question, references, listed, gaps):
    return {"listed": listed, "gaps": gaps,
            "listed_matches": await matched(gates, question, references, listed),
            "gap_matches": await matched(gates, question, references, gaps)}


async def run_question(record, tools, cfg, cfg_all):
    question, references = record["question"], record["reference"]["points"]
    docs = [Doc(doc["idx"], doc["title"], doc["text"]) for doc in record["docs"]]
    points = await list_check(record, docs, tools["list_llm"], tools["list_gates"], cfg)
    groups, answered, judged = await hypothesize(record, docs, tools["hyp_llm"], tools["hyp_gates"], tools["pipeline"],
                                                 cfg, cfg_all)
    judge = tools["judge"]
    listed = await judge_named(judge, question, references, [p["point"] for p in points],
                               [p["point"] for p in points if p["gap"]])
    by_samples = {}
    for least in sorted({cfg["min_samples"], *cfg["sensitivity_samples"]}):
        wanted = [g for g in groups if len(g["origins"]) >= least]
        by_samples[str(least)] = await judge_named(judge, question, references, [g["aspect"] for g in wanted],
                                                   [g["aspect"] for g in wanted if g["gap"]])
    return {"id": record["id"], "question": question, "references": references,
            "in_docs": record["reference"]["in_docs"], "ask_point_matches": record["reference"].get("matches"),
            "list_check": {"points": points, **listed},
            "hypothesis": {"groups": groups, "samples_answered": answered, "judged": judged, "by_samples": by_samples}}


async def run_all(records, cfg_all, out_dir, done):
    cfg = cfg_all["gap_pilot"]
    stats = {}
    llm = LLMClient(cfg_all["llm"], stats)
    nli = NLIService(cfg_all["nli"], stats)
    tally = {method: Tally(llm) for method in METHODS}
    tools = {"list_llm": tally["list_check"], "hyp_llm": tally["hypothesis"],
             "list_gates": Gates(cfg_all, tally["list_check"], nli, stats),
             "hyp_gates": Gates(cfg_all, tally["hypothesis"], nli, stats),
             "pipeline": Pipeline(cfg_all, tally["hypothesis"], nli, stats, raise_errors=True),
             "judge": Gates(cfg_all, llm, nli, stats)}
    slots = asyncio.Semaphore(cfg_all["labeling"]["item_concurrency"])
    todo = [record for record in records if record["id"] not in done]
    finished = failed = 0
    started = time.time()
    with open(os.path.join(out_dir, "results.jsonl"), "a", encoding="utf-8") as out, \
            open(os.path.join(out_dir, "errors.jsonl"), "w", encoding="utf-8") as errors:
        async def one(record):
            nonlocal finished, failed
            async with slots:
                if tools["pipeline"].aborted:   # the model server is gone: leave the rest for a rerun
                    failed += 1
                    return
                try:
                    result = await run_question(record, tools, cfg, cfg_all)
                except Exception as err:        # retried on the next run
                    failed += 1
                    print(f"[error] {record['id']}: {err!r}", file=sys.stderr)
                    errors.write(json.dumps({"id": record["id"], "error": repr(err)}, ensure_ascii=False) + "\n")
                    errors.flush()
                    return
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(todo)} 题", flush=True)

        await asyncio.gather(*(one(record) for record in todo))
    if tools["pipeline"].aborted:
        print(f"中止：{tools['pipeline'].aborted}", file=sys.stderr)
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({"questions_now": finished, "failed": failed, "seconds": round(time.time() - started, 1),
                   "model_calls": {method: tally[method].calls for method in METHODS},
                   **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}},
                  f, indent=2, ensure_ascii=False)
    llm.close()
    nli.close()
    print(f"完成 {finished} 题，出错 {failed} 题" + ("（重跑同一条命令只做这些）" if failed else ""))
    return 1 if failed else 0


# ------------------------------------------------------------------ the figures

def question_counts(in_docs, named):
    """What one method did on one question, from `judge_named`'s record."""
    listed, gap_matches = named["listed_matches"], named["gap_matches"]
    numbers = {number for number in gap_matches if number}
    false = sum(all(seen for match, seen in zip(gap_matches, in_docs) if match == number) for number in numbers)
    listed_numbers = {number for number in listed if number}
    listed_false = sum(all(seen for match, seen in zip(listed, in_docs) if match == number) for number in listed_numbers)
    return {"references": len(in_docs), "missing": sum(not seen for seen in in_docs),
            "listed_all": sum(bool(match) for match in listed),
            "listed_missing": sum(bool(match) and not seen for match, seen in zip(listed, in_docs)),
            "found_missing": sum(bool(match) and not seen for match, seen in zip(gap_matches, in_docs)),
            "gaps": len(named["gaps"]), "gaps_matched": len(numbers), "gaps_false": false,
            "listed": len(named["listed"]), "listed_matched": len(listed_numbers), "listed_false": listed_false}


def _ratio(part, whole):
    return part / whole if whole else None


def figures(rows):
    """The figures of a method over question counts."""
    total = {key: sum(row[key] for row in rows) for key in rows[0]}
    return {"recall": _ratio(total["found_missing"], total["missing"]),
            "false_gap": _ratio(total["gaps_false"], total["gaps_matched"]),
            "unmatched": _ratio(total["gaps"] - total["gaps_matched"], total["gaps"]),
            "gaps_per_question": total["gaps"] / len(rows),
            "needs_found": _ratio(total["listed_all"], total["references"]),
            "needs_found_missing": _ratio(total["listed_missing"], total["missing"]),
            "control_false_gap": _ratio(total["listed_false"], total["listed_matched"]),
            "control_unmatched": _ratio(total["listed"] - total["listed_matched"], total["listed"]),
            "listed_per_question": total["listed"] / len(rows)}


def intervals(rows_by_name, resamples, seed):
    """95% intervals over questions for recall, false gaps and the difference of the first two methods,
    the same resample for all (the rows are in the same order of questions)."""
    names = list(rows_by_name)
    size = len(rows_by_name[names[0]])
    rng = random.Random(seed)
    seen = {name: {"recall": [], "false_gap": []} for name in names}
    differ = {"recall": [], "false_gap": []}
    for _ in range(resamples):
        picks = [rng.randrange(size) for _ in range(size)]
        found = {name: figures([rows_by_name[name][i] for i in picks]) for name in names}
        for name in names:
            for key in seen[name]:
                if found[name].get(key) is not None:
                    seen[name][key].append(found[name][key])
        for key in differ:
            first, second = found[names[0]].get(key), found[names[1]].get(key)
            if first is not None and second is not None:
                differ[key].append(first - second)

    def span(values):
        values = sorted(values)
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None
    return ({name: {key: span(values) for key, values in seen[name].items()} for name in names},
            {key: span(values) for key, values in differ.items()})


def passes(found, cfg):
    return (found.get("recall") is not None and found["recall"] >= cfg["recall_line"]
            and found.get("false_gap") is not None and found["false_gap"] <= cfg["false_gap_line"])


def verdict(first, second, differ, calls, cfg):
    """(the method that does better, or None, the reason), by the rule written down before the results.
    `first` and `second` are the figures of METHODS in order, `differ` first minus second."""
    ok = [passes(first, cfg), passes(second, cfg)]
    if not any(ok):
        return None, "两种方法都没过线：缺答句只作描述"
    if ok[0] != ok[1]:
        return METHODS[0 if ok[0] else 1], "只有它过线"

    def clear(span):
        return span and (span[0] > 0 or span[1] < 0)
    if clear(differ["recall"]):
        return METHODS[0 if differ["recall"][0] > 0 else 1], "都过线，它的找回率可靠地更高"
    if clear(differ["false_gap"]):
        return METHODS[0 if differ["false_gap"][1] < 0 else 1], "都过线，找回率没有可靠差别，它的假缺口可靠地更少"
    return METHODS[0 if calls[0] <= calls[1] else 1], "都过线，两项都没有可靠差别，它调用模型更少"


def _pct(value):
    return "  — " if value is None else f"{100 * value:5.1f}"


def _span(span):
    return "—" if not span else f"{100 * span[0]:.1f}–{100 * span[1]:.1f}"


def report(out_dir, cfg):
    results = list(read_records(os.path.join(out_dir, "results.jsonl")).values())
    if not results:
        print(f"{out_dir}/results.jsonl 不存在或是空的：先跑 run。", file=sys.stderr)
        return 1
    stats_path = os.path.join(out_dir, "stats.json")
    calls = {}
    if os.path.exists(stats_path):
        with open(stats_path, encoding="utf-8") as f:
            calls = json.load(f).get("model_calls") or {}
    main = str(cfg["min_samples"])
    rows = {"list_check": [question_counts(r["in_docs"], r["list_check"]) for r in results],
            "hypothesis": [question_counts(r["in_docs"], r["hypothesis"]["by_samples"][main]) for r in results]}
    found = {name: figures(row) for name, row in rows.items()}
    spans, differ = intervals(rows, cfg["resamples"], cfg["seed"])
    extra = {least: figures([question_counts(r["in_docs"], r["hypothesis"]["by_samples"][str(least)]) for r in results])
             for least in cfg["sensitivity_samples"]}
    baseline = [r for r in results if r.get("ask_point_matches")]
    ask_points = _ratio(sum(sum(bool(m) and not seen for m, seen in zip(r["ask_point_matches"], r["in_docs"])) for r in baseline),
                        sum(sum(not seen for seen in r["in_docs"]) for r in baseline))
    missing = sum(row["missing"] for row in rows["list_check"])
    partial = sum(0 < sum(r["in_docs"]) < len(r["in_docs"]) for r in results)
    print(f"{len(results)} 题，其中部分证据 {partial} 题；子问题 {sum(row['references'] for row in rows['list_check'])} 个，"
          f"缺失 {missing} 个。现有问点对得上缺失子问题的比例 {_pct(ask_points)}%（只算对得上，没有判缺）")
    print(f"过线：找回 ≥ {100 * cfg['recall_line']:.0f}%，假缺口 ≤ {100 * cfg['false_gap_line']:.0f}%。假设—检验的主结果用至少 {main} 次采样写到的")
    header = f"{'':26s}{'找回':>7s}{'假缺口':>8s}{'对不上':>8s}{'每题缺口句':>10s}{'要点对上缺失':>12s}{'只列不查的假缺口':>16s}"
    print(header)
    def line(name, figure):
        print(f"{name:26s}{_pct(figure['recall']):>7s}{_pct(figure['false_gap']):>8s}{_pct(figure['unmatched']):>8s}"
              f"{figure['gaps_per_question']:10.2f}{_pct(figure['needs_found_missing']):>12s}{_pct(figure['control_false_gap']):>16s}")
    for name in METHODS:
        line(name, found[name])
        print(f"{'':26s}区间：找回 {_span(spans[name]['recall'])}，假缺口 {_span(spans[name]['false_gap'])}")
    for least, figure in extra.items():
        line(f"hypothesis 至少 {least} 次", figure)
    print(f"差（list_check − hypothesis）的区间：找回 {_span(differ['recall'])}，假缺口 {_span(differ['false_gap'])}")
    called = [calls.get(name, 0) for name in METHODS]
    if any(called):
        print(f"调用模型：list_check {called[0]:,} 次，hypothesis {called[1]:,} 次（这一次运行的）")
    winner, why = verdict(found["list_check"], found["hypothesis"], differ, called, cfg)
    print(f"判定：{winner or '没有胜出的方法'}。{why}")
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"questions": len(results), "partial": partial, "missing": missing, "ask_points_found_missing": ask_points,
                   "figures": found, "intervals": spans, "difference": differ, "sensitivity": extra,
                   "model_calls": calls, "winner": winner, "why": why, "lines": {k: cfg[k] for k in ("recall_line", "false_gap_line", "min_samples")}},
                  f, indent=2, ensure_ascii=False)
    print(f"report -> {os.path.join(out_dir, 'report.json')}")
    return 0


# ------------------------------------------------------------------ commands

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("draw", "run", "report"))
    parser.add_argument("--labels", default="outputs_label_full", help="draw: the run whose labels.jsonl to draw from")
    parser.add_argument("--out-dir", default="outputs_gap_pilot")
    parser.add_argument("--limit", type=int, help="run: only the first N questions")
    parser.add_argument("--mock", action="store_true", help="run: fake LLM server and lexical NLI, no GPU")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    draw_path = os.path.join(args.out_dir, "draw.jsonl")
    if args.command == "draw":
        records = read_records(os.path.join(args.labels, "labels.jsonl"))
        drawn = draw_records(records, cfg["gap_pilot"]["questions"], cfg["gap_pilot"]["seed"])
        if not drawn:
            print(f"{args.labels}/labels.jsonl 里没有带子问题的 ASQA 记录。", file=sys.stderr)
            return 1
        os.makedirs(args.out_dir, exist_ok=True)
        with open(draw_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in drawn)
        partial = sum(0 < sum(r["reference"]["in_docs"]) < len(r["reference"]["in_docs"]) for r in drawn)
        print(f"抽了 {len(drawn)} 题（每题一条记录），其中部分证据 {partial} 题 -> {draw_path}")
        return 0
    if args.command == "report":
        return report(args.out_dir, cfg["gap_pilot"])
    if not os.path.exists(draw_path):
        print(f"{draw_path} 不存在：先跑 draw。", file=sys.stderr)
        return 1
    records = list(read_records(draw_path).values())[:args.limit]
    mock_server = None
    if args.mock:
        from atomic.mock import start_mock_server
        mock_server, base_url = start_mock_server()
        cfg["llm"].update(base_url=base_url, structured_mode="json_schema")
        cfg["nli"]["backend"] = "mock"
        print(f"[mock] fake LLM server at {base_url}; outputs are for plumbing tests only")
    try:
        done = read_records(os.path.join(args.out_dir, "results.jsonl"))
        return asyncio.run(run_all(records, cfg, args.out_dir, done))
    finally:
        if mock_server:
            mock_server.shutdown()
            mock_server.server_close()


if __name__ == "__main__":
    sys.exit(main())
