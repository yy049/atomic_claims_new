"""The two perturbations of the stability gate's support verdict that need models: C (the judge) and D (the claim)
(plan, 11-09; the candidates and their settings were set by the user before any result).

    python scripts/annotation/stability_probe.py ids     # here, where the sheets are: annotation_ids/stability_probe.jsonl
    bash scripts/cluster/run_job.sh probe                # GPU node, Qwen and NLI: outputs_stability_probe/probes.jsonl
    python scripts/annotation/stability_rules.py report --probes outputs_stability_probe   # here: choose, confirm

Which claims: those the rule in use marks (fact.unstable, R0) among task two's claims labelled 1 or 4 whose fact
the annotator judged, and among the claims of task ten's marked sentences, each with the documents that support
it. A probe can only take a mark away, so no other claim is asked about. The id list holds record ids, where the
claim is and the document numbers, no annotator's conclusion, and goes to the cluster through git.

  C  the fact gate's own judge (prompts.entail_messages, unchanged) asked stability_probe.samples times at
     stability_probe.temperature, seeds seed .. seed + samples - 1, on each (supporting document, claim)
  D  stability_probe.paraphrases rewrites of the claim in one call (prompts.claim_paraphrase_messages); a rewrite
     is kept when both NLI models entail it from the claim and the claim from it; each kept rewrite against each
     supporting document by both NLI models, clear as the fact gate reads it (both entail, no score in the grey
     zone, so no arbitration)

A claim whose calls fail is written to errors.jsonl and asked again by the next run; one already in probes.jsonl
is not asked again.
"""
import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic import prompts  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.evidence import Doc  # noqa: E402
from atomic.label import read_records  # noqa: E402
from scripts.annotation import stability_rules  # noqa: E402

IDS = "annotation_ids/stability_probe.jsonl"
OUT_DIR = "outputs_stability_probe"


key_of = stability_rules.key_of


# ------------------------------------------------------------------ ids (here)

def collect(claims_dir, system_dir, claims_run=None):
    """The id list: [{"set", "kind", "row", "record", "cid", "docs"}], each claim once."""
    found = {}
    rows, _, facts, _ = stability_rules.task_two(claims_dir, claims_run)
    for entry, _ in rows:
        fact = facts[entry["row"]]
        if fact["unstable"]:
            item = {"set": "claims_full", "kind": entry["source"], "row": None, "record": entry["id"], "cid": entry["cid"],
                    "docs": list(fact["supporting_docs"])}
            found[key_of(item)] = item
    unstable = {}

    def note(claim, base, record_id):
        if claim["fact"]["unstable"]:
            unstable[base, record_id, claim["cid"]] = list(claim["fact"]["supporting_docs"])
        return False
    sentences, _, _, problems = stability_rules.task_ten(system_dir, note)
    if problems:
        raise ValueError("任务十的句子对不上：" + "；".join(problems[:5]))
    for entry, _ in sentences:
        if not entry["marked"]:
            continue
        for cid in entry["claims"]:
            docs = unstable.get((entry["base"], entry["id"], cid))
            if docs is not None:
                item = {"set": "system_check", "kind": "output", "row": entry["base"], "record": entry["id"], "cid": cid,
                        "docs": docs}
                found[key_of(item)] = item
    return list(found.values())


# ------------------------------------------------------------------ probe (cluster)

def docs_of(record):
    return {doc["idx"]: Doc(doc["idx"], doc["title"], doc["text"]) for doc in record["docs"]}


def claim_and_docs(item, sources):
    """(claim text, {number: Doc}) of an id-list item; `sources`: what load_sources read."""
    if item["set"] == "claims_full":
        record = sources["labels"][item["record"]]
        if item["kind"] == "gold":
            claims = record["claims"]
        else:
            claims = (sources["responses"][item["record"]].get(item["kind"]) or {}).get("claims", [])
        docs = docs_of(record)
    else:
        claims = sources["outputs"][item["row"]][item["record"]]["claims"]
        docs = docs_of(sources["eval"][item["record"]])
    claim = next(c for c in claims if c["cid"] == item["cid"])
    return claim["text"], docs


def load_sources(items, args, run):
    sources = {"labels": {}, "responses": {}, "outputs": {}, "eval": {}}
    if any(i["set"] == "claims_full" for i in items):
        sources["labels"] = read_records(os.path.join(args.claims_run, "labels.jsonl"))
        sources["responses"] = read_records(os.path.join(args.claims_run, "responses.jsonl"))
    for base in sorted({i["row"] for i in items if i["set"] == "system_check"}):
        sources["outputs"][base] = read_records(os.path.join(args.step16, base, run, "outputs.jsonl"))
    if any(i["set"] == "system_check" for i in items):
        for folder in args.eval_labels:                 # a later run's record replaces an earlier one's, as in step 16
            sources["eval"].update(read_records(os.path.join(folder, "labels.jsonl")))
    return sources


def clear(scores, gray_zone):
    """The fact gate's clear support from the NLI scores alone: every model entails, none in the grey zone."""
    low, high = gray_zone
    return bool(scores) and all(v["entail"] for v in scores.values()) and not any(low <= v["score"] <= high for v in scores.values())


async def probe_claim(claim, docs, numbers, llm, nli, settings, gray_zone):
    """What C and D find for one claim."""
    seeds = [settings["seed"] + n for n in range(settings["samples"])]

    async def judge(number, seed):
        out = await llm.chat_json(prompts.entail_messages(prompts.format_passage(docs[number]), claim), prompts.ENTAIL_SCHEMA,
                                  "entail_judge", max_tokens=32, temperature=settings["temperature"], seed=seed)
        return bool(out.get("entailed"))
    judged = {str(n): list(await asyncio.gather(*(judge(n, s) for s in seeds))) for n in numbers}
    out = await llm.chat_json(prompts.claim_paraphrase_messages(claim, settings["paraphrases"]), prompts.PARAPHRASE_SCHEMA,
                              "claim_paraphrase", max_tokens=512, temperature=settings["temperature"], seed=settings["seed"])
    rewrites = [r.strip() for r in out.get("paraphrases", []) if isinstance(r, str) and r.strip()][:settings["paraphrases"]]

    async def same(rewrite):
        forth, back = await asyncio.gather(nli.entail(claim, rewrite), nli.entail(rewrite, claim))
        return all(forth) and all(back)
    kept = [r for r, ok in zip(rewrites, await asyncio.gather(*(same(r) for r in rewrites))) if ok]

    async def supported(number, rewrite):
        return clear(await nli.score(prompts.format_passage(docs[number]), rewrite), gray_zone)
    found = {str(n): list(await asyncio.gather(*(supported(n, r) for r in kept))) for n in numbers}
    return {"judge": judged, "rewrites": rewrites, "kept": kept, "clear": found}


async def run_all(items, sources, cfg, out_dir, done):
    from atomic.llm import LLMClient
    from atomic.nli import NLIService
    stats = {}
    llm, nli = LLMClient(cfg["llm"], stats), NLIService(cfg["nli"], stats)
    settings, gray_zone = cfg["stability_probe"], cfg["labeling"]["gray_zone"]
    slots = asyncio.Semaphore(cfg["labeling"]["item_concurrency"])
    todo = [item for item in items if key_of(item) not in done]
    finished = failed = 0
    started = time.time()
    with open(os.path.join(out_dir, "probes.jsonl"), "a", encoding="utf-8") as out, \
            open(os.path.join(out_dir, "errors.jsonl"), "w", encoding="utf-8") as errors:
        async def one(item):
            nonlocal finished, failed
            async with slots:
                try:
                    claim, docs = claim_and_docs(item, sources)
                    found = await probe_claim(claim, docs, item["docs"], llm, nli, settings, gray_zone)
                except Exception as err:        # asked again by the next run
                    failed += 1
                    print(f"[error] {key_of(item)}: {err!r}", file=sys.stderr)
                    errors.write(json.dumps({"key": key_of(item), "error": repr(err)}, ensure_ascii=False) + "\n")
                    errors.flush()
                    return
            out.write(json.dumps({"key": key_of(item), "claim": claim, "docs": item["docs"], **found}, ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 20 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(todo)} 条", flush=True)
        await asyncio.gather(*(one(item) for item in todo))
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({"claims_now": finished, "failed": failed, "seconds": round(time.time() - started, 1), "settings": settings,
                   **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(stats.items())}}, f, indent=2, ensure_ascii=False)
    llm.close()
    nli.close()
    print(f"完成 {finished} 条，出错 {failed} 条" + ("（重跑同一条命令只做这些）" if failed else ""))
    return 1 if failed else 0


def read_probes(out_dir):
    """{key: probe} of probes.jsonl (the last line per key)."""
    found = {}
    path = os.path.join(out_dir, "probes.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                found[entry["key"]] = entry
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("ids", "probe"))
    parser.add_argument("--ids", default=IDS)
    parser.add_argument("--claims", default="annotation/claims_full", help="ids: task two's sheets")
    parser.add_argument("--system", default="annotation/system_check", help="ids: task ten's sheets")
    parser.add_argument("--claims-run", default="outputs_label_full", help="the run task two was drawn from")
    parser.add_argument("--step16", default="outputs_label_models", help="probe: step 16's rows (task ten's claims)")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"],
                        help="probe: the evaluation-side runs (task ten's documents)")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--limit", type=int, help="probe: only the first N claims")
    parser.add_argument("--mock", action="store_true", help="probe: fake LLM server and lexical NLI, no GPU")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.command == "ids":
        items = collect(args.claims, args.system, args.claims_run)
        os.makedirs(os.path.dirname(args.ids), exist_ok=True)
        with open(args.ids, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(item, ensure_ascii=False) + "\n" for item in items)
        counts = {name: sum(i["set"] == name for i in items) for name in ("claims_full", "system_check")}
        print(f"要查的陈述 {len(items)} 条（任务二 {counts['claims_full']}，任务十 {counts['system_check']}），"
              f"文档对 {sum(len(i['docs']) for i in items)} 个 -> {args.ids}")
        return 0
    with open(args.ids, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()][:args.limit]
    sources = load_sources(items, args, cfg["posthoc"]["run"])
    os.makedirs(args.out_dir, exist_ok=True)
    mock_server = None
    if args.mock:
        from atomic.mock import start_mock_server
        mock_server, base_url = start_mock_server()
        cfg["llm"].update(base_url=base_url, structured_mode="json_schema")
        cfg["nli"]["backend"] = "mock"
        print(f"[mock] fake LLM server at {base_url}; outputs are for plumbing tests only")
    try:
        return asyncio.run(run_all(items, sources, cfg, args.out_dir, read_probes(args.out_dir)))
    finally:
        if mock_server:
            mock_server.shutdown()
            mock_server.server_close()


if __name__ == "__main__":
    sys.exit(main())
