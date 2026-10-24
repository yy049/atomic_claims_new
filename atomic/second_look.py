"""Stage 2: ask the answer gate a second time where it found nothing for a supported claim.

    python -m atomic.label --second-look --from outputs_label_full --output-dir outputs_label_full_v2

Against human judgement the answer gate is almost never wrong when it says a claim answers
the question, but it misses about one in five of the claims that do (plan doc, sections 23
and 28). Those claims become "2" and stay out of the target answers. A second look, worded
from the side of the question (prompts.SECOND_LOOK_SYSTEM), is asked wherever the first one
found no hit for a claim the documents support: on the question and on each reworded
variant. A judgement hits when either look does; nothing else is asked again, so ask-points,
variants and fact-gate verdicts stay as the run in --from has them, and every difference
between the two runs comes from the answer gate.

Reads labels.jsonl, responses.jsonl and targets.jsonl of --from and writes to --output-dir
(never the same directory):
  labels.jsonl, responses.jsonl  the records with the second look: every claim it was asked
                       about keeps `first_look` and `second_look`, and gets the combined
                       hits, flips and label (gates.combine_looks, so --relabel keeps them)
  targets.jsonl        the target answers of the records whose writable claims did not
                       change, as they were; `atomic.label --targets --output-dir` on the new
                       directory then writes only the others
  stats.json, responses_stats.json   the usual figures of the new labels
  second_look_stats.json   what the second look was asked and found, the labels it changed,
                       and the records whose answer-or-refuse decision changed
  second_look_errors.jsonl records that failed in this run (retried on the next one)

    python -m atomic.label --second-look --from outputs_label_full --only annotation/claims_full \
        --output-dir outputs_second_r2
--only takes the records an annotation sheet was drawn from (the "id" of its key files, of any
jsonl file, or a text file with one id per line, such as annotation_ids/*.txt), so the sheet
can be scored against the second look alone
(scripts/annotation/export_annotation.py --score SHEET_DIR --run OUTPUT_DIR).
"""
import asyncio
import collections
import json
import os
import sys
import time

from .gates import LABELS, Gates, coverage
from .llm import LLMClient
from .nli import NLIService

SIDES = ("chosen", "rejected")
PARTS = ("gold",) + SIDES


def selected_ids(paths):
    """Record ids named by annotation sheets (the "id" of the key files in a sheet directory),
    by jsonl files (their "id") or by text files (one id per line); None when a path names
    no record."""
    found = set()
    for path in paths:
        files = ([os.path.join(path, name) for name in sorted(os.listdir(path))
                  if name.endswith(".jsonl") and "key" in name] if os.path.isdir(path) else [path])
        named = set()
        for file in files:
            with open(file, encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            named |= ({entry["id"] for entry in map(json.loads, lines) if entry.get("id")}
                      if file.endswith(".jsonl") else set(lines))
        if not named:
            print(f"--only {path}：里面没有带 id 的记录（标注表目录要有 key 文件）。", file=sys.stderr)
            return None
        found |= named
    return found


def _parts(record, response):
    """{part: its claims} of a record: the gold claims and those of both responses."""
    parts = {"gold": record.get("claims") or []}
    for side in SIDES:
        part = (response or {}).get(side)
        if isinstance(part, dict):
            parts[side] = part.get("claims") or []
    return parts


def _outcome(claims):
    return [(claim["cid"], claim["label"], tuple(claim["hits"])) for claim in claims]


def writable_changed(before, after, sources):
    """Did a claim of a source the targets draw on (targets.sources) change its label or the
    ask-points it hits? Only then does the target answer have to be written again."""
    return any(_outcome(before.get(part, [])) != _outcome(after.get(part, [])) for part in sources)


async def look_again(gates, record, response):
    """(the gold-side record, the response-side record) with the second look."""
    variants = [{"question": v["question"], "ask_points": v["ask_points"]} for v in record.get("variants") or []]

    async def claims_of(claims):
        return list(await asyncio.gather(*(gates.look_again(record["question"], record["ask_points"],
                                                            variants, claim) for claim in claims)))

    new = {**record, "claims": await claims_of(record["claims"])}
    new["coverage"] = coverage(record["ask_points"], new["claims"])
    if not response:
        return new, None
    again = dict(response)
    for side in SIDES:
        part = response.get(side)
        if isinstance(part, dict) and part.get("claims"):
            claims = await claims_of(part["claims"])
            again[side] = {**part, "claims": claims, "coverage": coverage(record["ask_points"], claims)}
    return new, again


def summarize_looks(pairs, sources):
    """Figures per dataset over (record before, record after, response before, response after)."""
    summary = {}
    for dataset in sorted({pair[0]["dataset"] for pair in pairs}) + ["all"]:
        rows = [pair for pair in pairs if dataset in ("all", pair[0]["dataset"])]
        if not rows:
            continue
        figures = {"records": len(rows)}
        for part in PARTS:
            counts = collections.Counter()
            moves = collections.Counter()
            for old, new, old_response, new_response in rows:
                before, after = _parts(old, old_response).get(part), _parts(new, new_response).get(part)
                for was, now in zip(before or [], after or []):
                    counts["claims"] += 1
                    look = now.get("second_look")
                    if not look or was.get("second_look") == look:
                        continue
                    counts["claims_asked"] += 1
                    if look["hits"] is not None:
                        counts["asked_on_question"] += 1
                        counts["hit_on_question"] += bool(look["hits"])
                    asked = [hit for hit in look["variant_hits"] if hit is not None]
                    counts["asked_on_variants"] += len(asked)
                    counts["hit_on_variants"] += sum(asked)
                    if was["label"] != now["label"]:
                        moves[f"{was['label']}->{now['label']}"] += 1
            figures[part] = {**counts, "labels_before": dict(collections.Counter(
                c["label"] for old, _, old_response, _ in rows for c in _parts(old, old_response).get(part) or [])),
                "labels_after": dict(collections.Counter(
                    c["label"] for _, new, _, new_response in rows for c in _parts(new, new_response).get(part) or [])),
                "label_changes": dict(moves.most_common())}
            for name in LABELS:
                figures[part]["labels_before"].setdefault(name, 0)
                figures[part]["labels_after"].setdefault(name, 0)
        behaviours = collections.Counter(
            f"{old['coverage']['behaviour']}->{new['coverage']['behaviour']}" for old, new, _, _ in rows)
        figures["gold_behaviour"] = dict(sorted(behaviours.items()))
        figures["records_to_rewrite"] = sum(
            writable_changed(_parts(old, old_response), _parts(new, new_response), sources)
            for old, new, old_response, new_response in rows)
        summary[dataset] = figures
    return summary


def _write_jsonl(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


async def run(cfg, from_dir, output_dir, only=None):
    from .label import read_records, summarize
    from .responses import summarize as summarize_responses
    if not from_dir:
        print("--second-look 要用 --from 指定已经标完的目录。", file=sys.stderr)
        return 1
    if os.path.realpath(from_dir) == os.path.realpath(output_dir):
        print("--output-dir 不能和 --from 是同一个目录：第二眼的结果写到新目录，原来的留作对比。", file=sys.stderr)
        return 1
    gold = read_records(os.path.join(from_dir, "labels.jsonl"))
    if not gold:
        print(f"{from_dir}/labels.jsonl 不存在或是空的。", file=sys.stderr)
        return 1
    responses = read_records(os.path.join(from_dir, "responses.jsonl"))
    targets = read_records(os.path.join(from_dir, "targets.jsonl"))
    keys = list(gold)
    if only:
        wanted = selected_ids(only)
        if wanted is None:
            return 1
        unknown = len(wanted - set(gold))
        keys = [key for key in keys if key in wanted]
        print(f"--only：{len(wanted)} 条记录，{from_dir} 里有 {len(keys)} 条"
              + (f"（{unknown} 条不在里面）" if unknown else ""))
    os.makedirs(output_dir, exist_ok=True)
    paths = {name: os.path.join(output_dir, f"{name}.jsonl") for name in ("labels", "responses", "targets")}
    done = read_records(paths["labels"])
    done_responses = read_records(paths["responses"])
    copied = read_records(paths["targets"])
    todo = [key for key in keys if key not in done]
    print(f"{len(keys)} 条记录，已完成 {len(keys) - len(todo)} 条，待处理 {len(todo)} 条"
          + ("" if responses else "（没有 responses.jsonl，只看标准答案侧）"))

    sources = cfg["targets"]["sources"]
    stats = {}
    nli = NLIService({**cfg["nli"], "backend": "none"}, stats)     # the fact gate is not asked again
    llm = LLMClient(cfg["llm"], stats)
    gates = Gates(cfg, llm, nli, stats)
    slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
    started = time.time()
    finished = failed = 0
    with open(paths["labels"], "a", encoding="utf-8") as out, \
            open(paths["responses"], "a", encoding="utf-8") as out_responses, \
            open(paths["targets"], "a", encoding="utf-8") as out_targets, \
            open(os.path.join(output_dir, "second_look_errors.jsonl"), "w", encoding="utf-8") as errors:
        async def one(key):
            nonlocal finished, failed
            async with slots:
                try:
                    record, response = await look_again(gates, gold[key], responses.get(key))
                except Exception as err:        # the record is retried on the next run
                    failed += 1
                    print(f"[error] {key}: {err!r}", file=sys.stderr)
                    _write_jsonl(errors, {"id": key, "error": repr(err)})
                    errors.flush()
                    return
            if response is not None:            # first, so that a record in labels.jsonl is complete
                done_responses[key] = response
                _write_jsonl(out_responses, response)
                out_responses.flush()
            done[key] = record
            _write_jsonl(out, record)
            out.flush()
            if key in targets and key not in copied and not writable_changed(
                    _parts(gold[key], responses.get(key)), _parts(record, response), sources):
                copied[key] = targets[key]
                _write_jsonl(out_targets, targets[key])
                out_targets.flush()
            finished += 1
            if finished % 100 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(todo)} 条 "
                      f"({finished / (time.time() - started):.2f}/s)", flush=True)

        await asyncio.gather(*(one(key) for key in todo))

    llm.close()
    nli.close()
    finished_keys = [key for key in keys if key in done]
    pairs = [(gold[key], done[key], responses.get(key), done_responses.get(key)) for key in finished_keys]
    looks = summarize_looks(pairs, sources)
    looks["run"] = {"from": from_dir, "only": only or [], "seconds": round(time.time() - started, 1),
                    "items_done_now": finished, "items_failed": failed,
                    "targets_kept": sum(1 for key in finished_keys if key in copied),
                    **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}}
    with open(os.path.join(output_dir, "second_look_stats.json"), "w", encoding="utf-8") as f:
        json.dump(looks, f, indent=2, ensure_ascii=False)
    summary = summarize([done[key] for key in finished_keys])
    summary["run"] = {"second_look_from": from_dir}
    with open(os.path.join(output_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    answered = [done_responses[key] for key in finished_keys if key in done_responses]
    if answered:
        summary = summarize_responses(answered)
        summary["run"] = {"second_look_from": from_dir}
        with open(os.path.join(output_dir, "responses_stats.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    figures = looks.get("all", {})
    asked = sum(figures.get(part, {}).get("asked_on_question", 0) + figures.get(part, {}).get("asked_on_variants", 0)
                for part in PARTS)
    hit = sum(figures.get(part, {}).get("hit_on_question", 0) + figures.get(part, {}).get("hit_on_variants", 0)
              for part in PARTS)
    print(f"第二眼：问了 {asked} 次，命中 {hit} 次；标准答案侧的标签变化 "
          + json.dumps(figures.get("gold", {}).get("label_changes", {}), ensure_ascii=False))
    print(f"标准答案侧答 / 拒的变化：{json.dumps(figures.get('gold_behaviour', {}), ensure_ascii=False)}")
    if targets:
        rewrite = figures.get("records_to_rewrite", 0)
        print(f"目标回答：{looks['run']['targets_kept']} 条原样沿用，{rewrite} 条要重写："
              f"python -m atomic.label --targets --output-dir {output_dir}")
    print(f"详细数字 -> {os.path.join(output_dir, 'second_look_stats.json')}")
    if failed:
        print(f"{failed} 条记录出错，没有写进结果，原因见 {os.path.join(output_dir, 'second_look_errors.jsonl')}；"
              "重跑同一条命令只做这些记录。", file=sys.stderr)
    return 1 if failed else 0
