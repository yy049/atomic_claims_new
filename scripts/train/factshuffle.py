"""Experiment B (plan, 11-15 and 11-16): target answers that write as much as evidence's, with the same answer or
refusal and citations of the same form, but facts drawn at random instead of by the gates.

    bash scripts/cluster/run_job.sh factshuffle                  # GPU node: Qwen writes, the NLI models say what is already said
    python scripts/train/factshuffle.py build --mock             # plumbing only (fake Qwen, lexical NLI)
    python scripts/train/export_training.py outputs_label_full --rules evidence-factshuffle

For every record of <run dir>/targets.jsonl, evidence's target settled under the rule "evidence" and rendered plain
(export_training's evidence-plain: no mark, no sentence about an unanswered ask-point) gives what stays fixed:

  behaviour   answer or refuse (plain has two levels); a refusal is the refusal, as in evidence-plain
  how many    as many facts as evidence writes, at the same levels (certain / uncertain, which Qwen's prompt shows),
              given to the drawn facts in a random order
  citations   each sentence cites as many documents as evidence's sentences do, in turn, drawn at random from the
              record's documents (a drawn claim the documents do not support would otherwise cite nothing, and the
              control would differ in its citations' form, not only in what they say)

and the facts themselves are drawn at random, export.factshuffle_seed with the record's evidence and positive response
as the seed, from every claim of the sources the pool draws on (targets.sources: the gold claims and the positive
response's), whatever the gates labelled them; on a list question from every item the sources name. Qwen writes the
sentences with the same prompt (prompts.write_messages); a fact it does not list is added in its own words unless a
written sentence already says it (targets.settle and targets.restated: NLI between the sentence and the fact, no
document). There is no check (targets.audit): it judges the written sentences against the documents and would bring the
gates' judgment back. Records with the same evidence and positive response share one target, as targets.run does.

Writes <run dir>/targets_factshuffle.jsonl (append-only, resumable; a record: id, dataset, behaviour, text,
evidence_text, facts, levels, citations, drawn_from) and targets_factshuffle_stats.json: per set the records, the
behaviours, the mean words of the text against evidence-plain's (the 5% check of plan 11-15), the facts written and
how many of them are among evidence's.
"""
import argparse
import asyncio
import collections
import copy
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic import targets as tg  # noqa: E402
from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.label import read_records  # noqa: E402

OUT_NAME = "targets_factshuffle.jsonl"
STATS_NAME = "targets_factshuffle_stats.json"


def plan(target, cfg_targets):
    """What evidence-plain's target of a record fixes: (behaviour, text, levels of the written facts, citations per
    sentence, form)."""
    settled = tg.settle_behaviour(copy.deepcopy(target), {**cfg_targets, "when_dataset_refuses": "evidence"})
    text = tg.render(settled, cfg_targets, marks=False)
    behaviour = "refuse" if settled["behaviour"] == "refuse" else "answer"
    levels = [fact["level"] for fact in tg.written_facts(settled)] if behaviour == "answer" else []
    cites = [len(s["citations"]) for s in settled["sentences"] if not s.get("dropped")] if behaviour == "answer" else []
    return behaviour, text, levels, cites, settled["form"]


def candidates(gold, response, sources, form):
    """Every claim text (prose) or item (list) the sources give, once each, in their order."""
    out, seen = [], set()
    for claim, item in tg.sourced_claims(gold, response, sources):
        text = (item or "") if form == "list" else claim["text"]
        key = normalize(text)
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def draw(pool, levels, rng):
    """[fact] for the target: as many texts as levels drawn from the pool, the levels given in a random order."""
    chosen = rng.sample(pool, min(len(levels), len(pool)))
    order = list(levels)
    rng.shuffle(order)
    return [{"pid": f"p{n}", "text": text, "level": level, "docs": [], "hits": [], "origins": []}
            for n, (text, level) in enumerate(zip(chosen, order))]


def cite(sentences, counts, documents, rng):
    """Each sentence cites as many documents as evidence's sentence in its turn, drawn at random from 1..documents."""
    for n, sentence in enumerate(sentences):
        k = min(counts[n % len(counts)], documents) if counts else 0
        sentence["citations"] = sorted(rng.sample(range(1, documents + 1), k))
    return sentences


def seed_of(base, gold, response):
    return f"{base}/{gold.get('evidence_key') or gold['id']}/{normalize((response.get('chosen') or {}).get('text') or '')}"


async def shuffled(writer, gold, response, cfg_targets, base_seed, plan_of):
    """{"behaviour", "text", "facts", "levels", "citations", "drawn_from"} of one record's shuffled target."""
    behaviour, _, levels, counts, form = plan_of
    if behaviour == "refuse":
        return {"behaviour": "refuse", "text": cfg_targets["refusal"], "facts": [], "levels": [], "citations": [], "drawn_from": 0}
    rng = random.Random(seed_of(base_seed, gold, response))
    pool_texts = candidates(gold, response, cfg_targets["sources"], form)
    facts = draw(pool_texts, levels, rng)
    limit = cfg_targets["max_citations"]
    if form == "list":
        sentences = [tg._sentence(fact["text"], [fact], "fact", limit) for fact in facts]
    else:
        written = await writer._write(gold["question"], facts)
        sentences, _ = tg.settle(written, facts, limit, await tg.restated(written, facts, writer.entails))
    cite(sentences, counts, len(gold["docs"]), rng)
    text = tg.render({"form": form, "behaviour": "answer", "sentences": sentences, "ask_points": [], "unanswered": []},
                     cfg_targets, marks=False)
    return {"behaviour": "answer", "text": text, "facts": [f["text"] for f in facts], "levels": [f["level"] for f in facts],
            "citations": [s["citations"] for s in sentences], "drawn_from": len(pool_texts)}


def summarize(records, evidence_facts):
    """Per set: records, behaviours, mean words of the text and of evidence-plain's, facts, facts also in evidence's."""
    by = collections.defaultdict(lambda: collections.Counter())
    words = collections.defaultdict(lambda: [0, 0, 0])
    for r in records:
        c = by[r["dataset"]]
        c["records"] += 1
        c[r["behaviour"]] += 1
        if r["behaviour"] == "answer":
            c["facts"] += len(r["facts"])
            mine = {normalize(t) for t in evidence_facts.get(r["id"], [])}
            c["facts_also_in_evidence"] += sum(normalize(t) in mine for t in r["facts"])
            w = words[r["dataset"]]
            w[0] += len(r["text"].split())
            w[1] += len(r["evidence_text"].split())
            w[2] += 1
    out = {}
    for dataset, c in sorted(by.items()):
        w = words[dataset]
        mean, evidence_mean = (w[0] / w[2], w[1] / w[2]) if w[2] else (None, None)
        out[dataset] = {**c, "mean_words": mean, "evidence_mean_words": evidence_mean,
                        "length_within_5pct": None if not evidence_mean else abs(mean - evidence_mean) <= 0.05 * evidence_mean}
    return out


def build(args, cfg):
    from atomic.llm import LLMClient
    from atomic.nli import NLIService
    cfg_targets = cfg["targets"]
    gold = read_records(os.path.join(args.run_dir, "labels.jsonl"))
    responses = read_records(os.path.join(args.run_dir, "responses.jsonl"))
    evidence = read_records(os.path.join(args.run_dir, "targets.jsonl"))
    if not evidence:
        print(f"{args.run_dir}/targets.jsonl 不存在或是空的。", file=sys.stderr)
        return 1
    out_path = os.path.join(args.run_dir, OUT_NAME)
    done = read_records(out_path)
    todo = [key for key in evidence if key not in done and key in gold and key in responses]
    missing = sum(1 for key in evidence if key not in gold or key not in responses)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(evidence)} 条 evidence 目标，已完成 {len(done)} 条，待做 {len(todo)} 条；缺标注的 {missing} 条", flush=True)
    seed = cfg["export"]["factshuffle_seed"]

    async def go():
        stats = {}
        nli, llm = NLIService(cfg["nli"], stats), LLMClient(cfg["llm"], stats)
        writer = tg.Writer(cfg, llm, nli, stats)
        slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
        shared, failed = {}, 0
        started = time.time()
        with open(out_path, "a", encoding="utf-8") as out, \
                open(os.path.join(args.run_dir, "targets_factshuffle_errors.jsonl"), "w", encoding="utf-8") as errors:
            async def one(key):
                nonlocal failed
                plan_of = plan(evidence[key], cfg_targets)
                share = seed_of(seed, gold[key], responses[key])
                async with slots:
                    try:
                        if share not in shared:
                            shared[share] = asyncio.ensure_future(shuffled(writer, gold[key], responses[key], cfg_targets, seed, plan_of))
                        result = await shared[share]
                    except Exception as err:      # retried on the next run
                        failed += 1
                        errors.write(json.dumps({"id": key, "error": repr(err)}, ensure_ascii=False) + "\n")
                        return
                out.write(json.dumps({"id": key, "dataset": evidence[key]["dataset"], "evidence_text": plan_of[1], **result},
                                     ensure_ascii=False) + "\n")
                out.flush()
            for start in range(0, len(todo), 500):
                await asyncio.gather(*(one(key) for key in todo[start:start + 500]))
                print(f"[{time.strftime('%H:%M:%S')}] {min(start + 500, len(todo))}/{len(todo)}（{time.time() - started:.0f} 秒）", flush=True)
        nli.close()
        return failed
    failed = asyncio.run(go())
    records = list(read_records(out_path).values())
    evidence_facts = {}
    for key, target in evidence.items():
        settled = tg.settle_behaviour(copy.deepcopy(target), {**cfg_targets, "when_dataset_refuses": "evidence"})
        evidence_facts[key] = [fact["text"] for fact in tg.written_facts(settled)]
    summary = summarize(records, evidence_facts)
    with open(os.path.join(args.run_dir, STATS_NAME), "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "records": len(records), "by_dataset": summary}, f, indent=2, ensure_ascii=False)
    for dataset, s in summary.items():
        print(f"{dataset}：{s['records']} 条，作答 {s.get('answer', 0)}，拒答 {s.get('refuse', 0)}；平均词数 "
              f"{s['mean_words'] and round(s['mean_words'], 1)} 对 evidence-plain {s['evidence_mean_words'] and round(s['evidence_mean_words'], 1)}"
              f"（{'在' if s['length_within_5pct'] else '不在'} 5% 以内）；写 {s.get('facts', 0)} 条事实，其中也是 evidence 写的 {s.get('facts_also_in_evidence', 0)} 条")
    if failed:
        print(f"出错 {failed} 条，重跑同一条命令补上。", file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build",))
    parser.add_argument("--run-dir", default="outputs_label_full", help="the labelled run whose targets.jsonl evidence was trained on")
    parser.add_argument("--limit", type=int, help="only the first N records still to do (plumbing)")
    parser.add_argument("--mock", action="store_true", help="fake Qwen and lexical NLI, no GPU (plumbing only)")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    mock_server = None
    if args.mock:
        from atomic.mock import start_mock_server
        mock_server, base_url = start_mock_server()
        cfg["llm"].update(base_url=base_url, structured_mode="json_schema")
        cfg["nli"]["backend"] = "mock"
        print(f"[mock] fake LLM server at {base_url}; outputs are for plumbing tests only")
    try:
        return build(args, cfg)
    finally:
        if mock_server:
            mock_server.shutdown()
            mock_server.server_close()


if __name__ == "__main__":
    sys.exit(main())
