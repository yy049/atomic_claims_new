"""Step 17: the evaluation questions that a training set asks in other words (plan, section 32, 10-28).

    # where the data is (CPU, a few minutes): candidate pairs
    python scripts/evaluation/eval_overlap.py candidates --match outputs_full outputs_extra --out-dir outputs_overlap
    # GPU node: Qwen judges every candidate pair (run_job.sh starts vLLM and passes llm.base_url)
    bash scripts/cluster/run_job.sh overlap --out-dir outputs_overlap
    # anywhere: the verdicts per evaluation set, and the pairs to read
    python scripts/evaluation/eval_overlap.py report --out-dir outputs_overlap

The training questions are those of every training set a row of the tables was trained on, both
splits of each, parsed from the prompts: Align_Cited_Text_B (paths.evidence.align: our SFT, the
Align records of our DPO, TA's DPO) and SFT_Cited_Text (paths.evidence.sft: TA's SFT, 甲 of our
DPO). The evaluation questions are the four Trust-Score sets (paths.evidence.trust_score), each
with the eval_id step 15 gives it (trust_score/<set>/<index>) and its gold answers.

`candidates` pairs every evaluation question with the training questions closest in words: the
--top with the highest sum of the idf of the content words they share. On ASQA and QAMPARI it adds
those whose gold answers (stage 1's, under --match) hold the evaluation question's: every short
answer of an ASQA question in the training question's long answers (at least two short answers),
or at least two QAMPARI answer items in common. A training question equal to the evaluation
question once normalised (atomic.checks.normalize) makes an "exact" pair, which is not asked about.

`judge` asks Qwen (prompts.SAME_QUESTION_SYSTEM) about every other pair: "same" (the same
information asked in other words), "overlap" or "different". It appends to judgments.jsonl and
asks only about pairs without a verdict there, so it can be stopped and run again; a pair whose
request fails is left for the next run.

`report` counts the verdicts per evaluation set and writes to_read.jsonl: the exact and "same"
pairs by evaluation question. They are read by hand; the evaluation questions kept go to the list
that `main_table.py --drop` leaves out (a jsonl with an `eval_id` per line).
"""
import argparse
import asyncio
import collections
import difflib
import heapq
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.checks import content_tokens, normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.data import _read_file  # noqa: E402
from atomic.evidence import _split_files, eval_files, iter_prompt_records  # noqa: E402
from atomic.label import EVAL_SOURCE  # noqa: E402
from atomic.llm import LLMClient, LLMError  # noqa: E402
from atomic.prompts import SAME_QUESTION_SCHEMA, SAME_QUESTION_VERDICTS, same_question_messages  # noqa: E402
from scripts.evaluation.select_checkpoint import _jsonl, _write  # noqa: E402
from scripts.train.export_ta_repro import question_of  # noqa: E402

SOURCES = ("align", "sft")
SPLITS = ("train", "test")
QUESTION_WORDS = frozenset("what when where who why how which many much".split())
CHUNK = 2000                                    # pairs in flight before progress is printed


def words(question):
    return content_tokens(question) - QUESTION_WORDS


def _lines(path):
    """The records of an append-only jsonl; a line cut off by a stopped run is skipped."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def training_questions(evidence):
    """(normalised question -> {"question": its first wording, "sources": {"align/train": records, ...}},
    records whose prompt did not parse)."""
    found, unparsed = {}, 0
    for source in SOURCES:
        for split in SPLITS:
            if not _split_files(evidence[source], split):
                raise FileNotFoundError(f"paths.evidence.{source}（{evidence[source]}）下没有 {split} 的数据文件")
            for _, record in iter_prompt_records(evidence[source], source, split):
                question = question_of(record)
                if question is None:
                    unparsed += 1
                    continue
                entry = found.setdefault(normalize(question), {"question": question, "sources": {}})
                entry["sources"][f"{source}/{split}"] = entry["sources"].get(f"{source}/{split}", 0) + 1
    return found, unparsed


def evaluation_questions(path):
    """The questions of the Trust-Score files, in order: eval_id, set, question, answers."""
    found = []
    for file in eval_files(path):
        name = os.path.basename(file).split("_eval")[0]
        for row, record in enumerate(_read_file(file, None)):
            found.append({"eval_id": f"{EVAL_SOURCE}/{name}/{row}", "set": name,
                          "question": record.get("question") or "", "answers": record.get("answers") or []})
    return found


def stage1_gold(roots):
    """normalised question -> (its long answers, normalised; its answer items), from stage 1's
    ASQA and QAMPARI claims.jsonl under the roots."""
    text, items = collections.defaultdict(str), collections.defaultdict(set)
    for root in roots:
        for dataset in ("asqa", "qampari"):
            path = os.path.join(root, dataset, "claims.jsonl")
            if not os.path.exists(path):
                continue
            for sample in _lines(path):
                key = normalize(sample.get("question") or "")
                if sample.get("answer"):
                    text[key] += f" {normalize(sample['answer'])} "
                items[key] |= {normalize(a) for a in sample.get("answers") or [] if normalize(a)}
    return text, items


def answer_items(answers):
    """One set of normalised aliases per answer item (a short answer of ASQA, an item of QAMPARI)."""
    return [{normalize(a) for a in (item if isinstance(item, list) else [item]) if isinstance(a, str) and normalize(a)}
            for item in answers]


def word_index(train):
    index = collections.defaultdict(list)
    for key, entry in train.items():
        for word in words(entry["question"]):
            index[word].append(key)
    idf = {word: math.log(len(train) / len(keys)) for word, keys in index.items()}
    return index, idf


def closest(question, index, idf, top):
    """The `top` training questions sharing the most idf with the question, ties by question."""
    scores = collections.defaultdict(float)
    for word in words(question):
        for key in index.get(word, ()):
            scores[key] += idf[word]
    return [key for key, _ in heapq.nsmallest(top, scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def by_answers(item, index, gold_text, answers_index):
    """Training questions whose gold answers hold the evaluation question's (see the docstring)."""
    found = answer_items(item["answers"])
    if item["set"] == "qampari":
        shared = collections.Counter(key for aliases in found
                                     for key in {k for a in aliases for k in answers_index.get(a, ())})
        return sorted(key for key, n in shared.items() if n >= 2)
    if item["set"] != "asqa":
        return []
    usable = [{a for a in aliases if len(a) > 3} for aliases in found]
    usable = [aliases for aliases in usable if aliases]
    if len(usable) < 2:
        return []
    near = {key for word in words(item["question"]) for key in index.get(word, ())}
    return sorted(key for key in near if gold_text.get(key)
                  and all(any(f" {a} " in gold_text[key] for a in aliases) for aliases in usable))


def make_candidates(train, evals, gold_text, gold_items, top):
    index, idf = word_index(train)
    answers_index = collections.defaultdict(set)
    for key in train:
        for item in gold_items.get(key, ()):
            answers_index[item].add(key)
    pairs = []
    for item in evals:
        own = normalize(item["question"])
        why = collections.defaultdict(list)
        if own in train:
            why[own].append("exact")
        for key in closest(item["question"], index, idf, top):
            why[key].append("words")
        for key in by_answers(item, index, gold_text, answers_index):
            why[key].append("answers")
        for key, reasons in why.items():
            pairs.append({"pair": f"{item['eval_id']}|{key}", "eval_id": item["eval_id"], "set": item["set"],
                          "eval_question": item["question"], "train_question": train[key]["question"],
                          "train_sources": train[key]["sources"], "why": sorted(set(reasons)),
                          "ratio": round(difflib.SequenceMatcher(None, own, key).ratio(), 3)})
    return pairs


def candidates(args, cfg):
    evidence = cfg["paths"]["evidence"]
    evals = evaluation_questions(evidence.get("trust_score"))
    if not evals:
        print(f"paths.evidence.trust_score（{evidence.get('trust_score')}）下找不到评测集。", file=sys.stderr)
        return 1
    try:
        train, unparsed = training_questions(evidence)
    except FileNotFoundError as err:
        print(err, file=sys.stderr)
        return 1
    gold_text, gold_items = stage1_gold(args.match)
    pairs = make_candidates(train, evals, gold_text, gold_items, args.top)
    os.makedirs(args.out_dir, exist_ok=True)
    _write(os.path.join(args.out_dir, "candidates.jsonl"),
           "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    sources = collections.Counter(s for entry in train.values() for s in entry["sources"])
    print(f"训练题：{len(train):,} 个不同的问题（" + "，".join(f"{s} {n:,} 题" for s, n in sorted(sources.items()))
          + f"）；提示词解析不出问题的 {unparsed} 条没算")
    print(f"有第一阶段标准答案的训练题：ASQA 长答案 {sum(1 for k in train if gold_text.get(k)):,} 题，"
          f"QAMPARI 答案项 {sum(1 for k in train if gold_items.get(k)):,} 题")
    for name in sorted({e["set"] for e in evals}):
        mine = [p for p in pairs if p["set"] == name]
        why = collections.Counter(w for p in mine for w in p["why"])
        print(f"  {name:9s} {sum(e['set'] == name for e in evals):5d} 题，候选 {len(mine):,} 对"
              f"（字面 {why['words']:,}，答案 {why['answers']:,}，原文相同 {why['exact']}）")
    print(f"-> {os.path.join(args.out_dir, 'candidates.jsonl')}")
    return 0


def read_judgments(path):
    """pair -> the last verdict judged for it."""
    return {j["pair"]: j for j in _lines(path)} if os.path.exists(path) else {}


async def judge_pairs(cfg, todo, path):
    """Ask about every pair of `todo`, appending each verdict as it comes; the number that failed."""
    stats = {}
    client = LLMClient(cfg["llm"], stats)
    failed = 0
    try:
        with open(path, "a", encoding="utf-8") as out:
            async def one(pair):
                nonlocal failed
                try:
                    result = await client.chat_json(same_question_messages(pair["eval_question"], pair["train_question"]),
                                                    SAME_QUESTION_SCHEMA, "same_question", max_tokens=128)
                except LLMError as err:        # LLMUnprocessable too: asked again on the next run
                    failed += 1
                    if failed <= 3:
                        print(f"  {pair['pair']}: {err}", file=sys.stderr)
                    return
                if result.get("verdict") not in SAME_QUESTION_VERDICTS:
                    failed += 1
                    return
                out.write(json.dumps({"pair": pair["pair"], "verdict": result["verdict"],
                                      "reason": result.get("reason", "")}, ensure_ascii=False) + "\n")
                out.flush()
            for start in range(0, len(todo), CHUNK):
                await asyncio.gather(*(one(pair) for pair in todo[start:start + CHUNK]))
                print(f"  {min(start + CHUNK, len(todo)):,} / {len(todo):,}（失败 {failed}）", flush=True)
    finally:
        client.close()
    return failed


def judge(args, cfg):
    path = os.path.join(args.out_dir, "candidates.jsonl")
    if not os.path.exists(path):
        print(f"{path} 不存在：先跑 candidates。", file=sys.stderr)
        return 1
    pairs = list(_jsonl(path))
    done = read_judgments(os.path.join(args.out_dir, "judgments.jsonl"))
    todo = [p for p in pairs if "exact" not in p["why"] and p["pair"] not in done]
    print(f"候选 {len(pairs):,} 对：原文相同 {sum('exact' in p['why'] for p in pairs)} 对不用问，"
          f"已判 {sum(p['pair'] in done for p in pairs):,} 对，这次问 {len(todo):,} 对")
    server = None
    if args.mock:
        from atomic.mock import start_mock_server
        server, base_url = start_mock_server()
        cfg["llm"].update(base_url=base_url, structured_mode="json_schema")
        print(f"[mock] fake LLM server at {base_url}")
    try:
        failed = asyncio.run(judge_pairs(cfg, todo, os.path.join(args.out_dir, "judgments.jsonl")))
    finally:
        if server:
            server.shutdown()
            server.server_close()
    if failed:
        print(f"{failed} 对没判成：再跑一次同样的命令，只问这些。", file=sys.stderr)
        return 1
    print("全部判完。")
    return 0


def report(args, cfg):
    path = os.path.join(args.out_dir, "candidates.jsonl")
    if not os.path.exists(path):
        print(f"{path} 不存在：先跑 candidates。", file=sys.stderr)
        return 1
    pairs = list(_jsonl(path))
    done = read_judgments(os.path.join(args.out_dir, "judgments.jsonl"))
    print("评测集      候选    原文相同   同一问题   部分重合   不同   没判 | 有原文相同或同一问题的评测题")
    rows = []
    for name in sorted({p["set"] for p in pairs}):
        mine = [p for p in pairs if p["set"] == name]
        verdict = collections.Counter("exact" if "exact" in p["why"] else done.get(p["pair"], {}).get("verdict", "none")
                                      for p in mine)
        questions = {p["eval_id"] for p in mine
                     if "exact" in p["why"] or done.get(p["pair"], {}).get("verdict") == "same"}
        print(f"{name:9s} {len(mine):7,} {verdict['exact']:8d} {verdict['same']:9d} {verdict['overlap']:9d}"
              f" {verdict['different']:7,} {verdict['none']:6,} | {len(questions)}")
        for p in mine:
            if "exact" in p["why"] or done.get(p["pair"], {}).get("verdict") == "same":
                rows.append(dict(p, verdict="exact" if "exact" in p["why"] else "same",
                                 reason=done.get(p["pair"], {}).get("reason", "")))
    rows.sort(key=lambda r: (r["set"], int(r["eval_id"].rsplit("/", 1)[1]), -r["ratio"]))
    _write(os.path.join(args.out_dir, "to_read.jsonl"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"要读的 {len(rows)} 对（{len({r['eval_id'] for r in rows})} 道评测题）-> "
          f"{os.path.join(args.out_dir, 'to_read.jsonl')}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("candidates", "judge", "report"):
        one = sub.add_parser(name)
        one.add_argument("--out-dir", default="outputs_overlap")
        one.add_argument("--config", help="yaml overriding configs/default.yaml")
        one.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        if name == "candidates":
            one.add_argument("--match", nargs="+", default=["outputs_full", "outputs_extra"],
                             help="stage-1 output roots: the gold answers of the training questions")
            one.add_argument("--top", type=int, default=20, help="training questions closest in words per evaluation question")
        if name == "judge":
            one.add_argument("--mock", action="store_true", help="a fake LLM server (plumbing tests only)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    return {"candidates": candidates, "judge": judge, "report": report}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
