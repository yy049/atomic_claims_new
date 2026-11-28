"""Evidence-contrast training data (plan 11-27 and 11-28; docs/agent_discusion/gemini/32 and claude/33).

Every training record whose evidence target answers gets document counterfactuals of two kinds:
  none   every document that supports a claim the target could write (a "1" or "4" of the gold answer or of the
         positive response) gives way to a distractor: the target becomes a refusal
  part   one written fact, chosen by a hash of the record id among those whose supporting documents can go while
         another written fact keeps a document, loses all its supporting documents (other facts that only those
         documents support go with it): the target writes less
A distractor is a document of another training question, among the closest to the question by the retriever
(GTR, as ALCE retrieved ASQA's and QAMPARI's documents; the probes of experiment C matched by word overlap
instead), that neither NLI model reads as supporting or contradicting any claim of the record, so that the fact
gate would pass it without asking Qwen; on QAMPARI it must not name a list item either. It takes the place of the
document it replaces: the number of documents and the numbers the remaining ones are cited by stay as they were.
The variant's target comes from the engine every other target comes from: its claims keep their stored verdicts
on the documents left, get the screening's verdicts on the distractors, are labelled again (gates.relabel), and
`atomic.label --targets` writes the target.

    python scripts/train/contrast.py plan          # no models: <out>/plan.jsonl, <out>/pool.jsonl
    python scripts/train/contrast.py retrieve      # GPU, an environment with sentence-transformers (thinkcite's):
                                                   #   <out>/candidates.jsonl
    CUDA_VISIBLE_DEVICES=<gpu> python scripts/train/contrast.py screen
                                                   # NLI (labelling environment): <out>/screened.jsonl and the
                                                   #   variants' labels.jsonl / responses.jsonl in <out>/variants
    bash scripts/cluster/run_job.sh label --targets --output-dir <out>/variants     # Qwen + NLI: their targets
    CUDA_VISIBLE_DEVICES=<gpu> python scripts/train/contrast.py verify
                                                   # NLI: <out>/verified.jsonl (the checks of 32, section 2.3)
    python scripts/train/contrast.py export        # trust_align environment: outputs_train/<rule>/sft and
                                                   #   outputs_dpo/data/<rule> (the paired preference data)
    python scripts/train/contrast.py leak          # no models: <out>/leak.json, the surface-feature leak test

`build` (no models) writes the variants' records from screened.jsonl again; `screen` ends with it.

The mix (export): every part variant that passed the checks, and, per split and dataset, as many none variants
(in the order of a hash of the record id) as make the share of refusals equal to align's in the same split and
dataset, so that a model trained on the mix refuses no more often a priori than the control does. The preference
data: `contrast.dpo_groups` groups of the training split's mix (its `dpo_test_groups` of the validation split),
shared among the datasets as their variants are and within a dataset half none, half part; every group gives two
pairs from one (question, D, D'):
  forward   prompt (q, D'), chosen y*(D'), rejected y*(D)    the documents no longer carry the answer
  reverse   prompt (q, D),  chosen y*(D),  rejected y*(D')   they do: no fewer facts and no refusal for nothing
so whatever does not depend on the documents (length, refusing) is preferred as often as it is not.
"""
import argparse
import asyncio
import collections
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic import evidence  # noqa: E402
from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.evidence import Doc, normalize_answer, parse_prompt  # noqa: E402
from atomic.gates import coverage, relabel_claims  # noqa: E402
from atomic.label import evidence_key, read_records  # noqa: E402
from atomic.prompts import format_passage  # noqa: E402
from atomic.responses import strip_citations  # noqa: E402
from atomic.targets import WRITABLE, render, sourced_claims, written_facts  # noqa: E402
from scripts.train.export_training import is_test, settled  # noqa: E402

KINDS = ("none", "part")
SIDES = ("chosen", "rejected")
SPLITS = ("train", "test")
SCREENED_SIDES = ("gold", "chosen")       # the claims a distractor is screened against (the pool's sources)


def variant_id(record_id, kind):
    return f"{record_id}#{kind}"


def source_of(vid):
    return vid.rsplit("#", 1)[0]


def order_key(record_id):
    """The order variants are taken in: a hash of the record id, not anything the variant does."""
    return zlib.crc32(record_id.encode("utf-8")), record_id


def doc_key(title, text):
    return hashlib.md5(f"{title}\x00{text}".encode("utf-8")).hexdigest()


def _jsonl(path):
    """The rows of a jsonl file; a final line cut off when its process was stopped is skipped."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    rows = []
    for n, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except ValueError:
            if n < len(lines) - 1:
                raise
    return rows


def cut_partial_line(path):
    """Drop a final line a stopped process left unfinished, so that rows appended next start on a line of their own."""
    if not os.path.exists(path):
        return
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)


def _write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ------------------------------------------------------------------ plan (no model)

def supporting_docs(claim):
    return {v["doc"] for v in claim["fact"]["docs"] if v["support"]}


def writable_docs(gold, response, sources):
    """The documents that support a claim the target could write: a "1" or "4" of the pool's sources."""
    found = set()
    for claim, _ in sourced_claims(gold, response, sources):
        if claim["label"] in WRITABLE:
            found |= supporting_docs(claim)
    return found


def written(target):
    """The facts the settled target writes that some document supports, in the order of their ids."""
    return sorted((fact for fact in written_facts(target) if fact["level"] in WRITABLE and fact.get("docs")),
                  key=lambda fact: int(fact["pid"][1:]))


def part_choice(record_id, facts):
    """(the fact chosen, the slots its documents take, the ids of the facts that lose all support) or None. A fact
    can be chosen when some other written fact keeps a document once its documents are gone."""
    removable = []
    for fact in facts:
        gone = set(fact["docs"])
        if any(set(other["docs"]) - gone for other in facts):
            removable.append(fact)
    if not removable:
        return None
    fact = removable[order_key(record_id)[0] % len(removable)]
    slots = sorted(set(fact["docs"]))
    removed = [other["pid"] for other in facts if not set(other["docs"]) - set(slots)]
    return fact, slots, removed


def plan_record(record_id, target, gold, response, sources):
    """The plan entries of one settled target (none when it refuses)."""
    if target["behaviour"] == "refuse":
        return []
    facts = written(target)
    if not facts:
        return []
    base = {"source": record_id, "dataset": target["dataset"], "question": target["question"],
            "behaviour": target["behaviour"], "doc_keys": [doc_key(d["title"], d["text"]) for d in gold["docs"]]}
    entries = []
    slots = sorted(writable_docs(gold, response, sources) | {doc for fact in facts for doc in fact["docs"]})
    if slots:
        entries.append({"id": variant_id(record_id, "none"), "kind": "none", "slots": slots,
                        "removed": [fact["pid"] for fact in facts], **base})
    chosen = part_choice(record_id, facts)
    if chosen:
        fact, slots, removed = chosen
        entries.append({"id": variant_id(record_id, "part"), "kind": "part", "slots": slots, "chosen": fact["pid"],
                        "removed": removed, **base})
    return entries


def none_needed(originals, refusals, parts, share):
    """How many none variants (refusals) make the refusal share of originals + parts + them equal `share`."""
    if share >= 1:
        return 0
    return max(0, round((share * (originals + parts) - refusals) / (1 - share)))


def refusal_shares(export_dir):
    """{split: {dataset: share of refusals}} of an export, from its export_stats.json."""
    with open(os.path.join(export_dir, "export_stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    return {split: {dataset: entry["behaviour"].get("refuse", 0) / entry["records"]
                    for dataset, entry in stats[split].items() if dataset != "all"}
            for split in SPLITS}


def plan(args, cfg):
    c = cfg["contrast"]
    run, out = c["run"], c["out_dir"]
    stats_path = os.path.join(c["train_dir"], c["base_rule"], "export_stats.json")
    with open(stats_path, encoding="utf-8") as f:
        stats = json.load(f)
    if stats.get("run") and os.path.normpath(stats["run"]) != os.path.normpath(run):
        print(f"{stats_path} 来自 {stats['run']}，不是 {run}。", file=sys.stderr)
        return 1
    left_out = {i for ids in stats["left_out"].values() for i in ids}
    fraction = stats["test_fraction"]
    targets = read_records(os.path.join(run, "targets.jsonl"))
    gold = read_records(os.path.join(run, "labels.jsonl"))
    responses = read_records(os.path.join(run, "responses.jsonl"))
    entries, pool, counts = [], {}, {split: collections.defaultdict(collections.Counter) for split in SPLITS}
    for record_id in sorted(targets, key=order_key):
        if record_id in left_out:
            continue
        target = settled({**targets[record_id], "readings": targets[record_id].get("readings") or []},
                         c["base_rule"], cfg["targets"])
        split = "test" if is_test(target["question"], fraction) else "train"
        counts[split][target["dataset"]][target["behaviour"]] += 1
        record, response = gold[record_id], responses[record_id]
        if split == "train":
            for doc in record["docs"]:
                found = pool.setdefault(doc_key(doc["title"], doc["text"]),
                                        {"title": doc["title"], "text": doc["text"], "questions": set()})
                found["questions"].add(normalize(record["question"]))
        for entry in plan_record(record_id, target, record, response, cfg["targets"]["sources"]):
            entries.append({**entry, "split": split})
    for split in SPLITS:                         # the split and the behaviours must be the export's
        expected = {d: s["behaviour"] for d, s in stats[split].items() if d != "all"}
        found = {d: dict(sorted(c.items())) for d, c in counts[split].items()}
        if {d: dict(sorted(v.items())) for d, v in expected.items()} != found:
            print(f"{split} 划分重建出的答 / 部分 / 拒和 {stats_path} 不一致，停下：{found} 对 {expected}", file=sys.stderr)
            return 1
    # Screen only as many none variants as the mix can take: with every part variant kept, at most this many.
    shares = refusal_shares(os.path.join(c["train_dir"], "align"))
    for split in SPLITS:
        for dataset, by in counts[split].items():
            parts = sum(1 for e in entries if (e["split"], e["dataset"], e["kind"]) == (split, dataset, "part"))
            need = none_needed(sum(by.values()), by["refuse"], parts, shares[split][dataset])
            room = int(need * c["none_margin"]) + 1
            nones = [e for e in entries if (e["split"], e["dataset"], e["kind"]) == (split, dataset, "none")]
            for rank, entry in enumerate(sorted(nones, key=lambda e: order_key(e["source"]))):
                entry["screen"] = rank < room
    for entry in entries:
        entry.setdefault("screen", True)
    os.makedirs(out, exist_ok=True)
    _write_jsonl(os.path.join(out, "plan.jsonl"), entries)
    _write_jsonl(os.path.join(out, "pool.jsonl"), (
        {"pid": key, "title": doc["title"], "text": doc["text"], "questions": sorted(doc["questions"])}
        for key, doc in sorted(pool.items())))
    figures = collections.Counter((e["split"], e["dataset"], e["kind"], e["screen"]) for e in entries)
    lines = [f"{run}：变体计划 {len(entries)} 条，文档池 {len(pool)} 篇（只取训练划分的文档）",
             "| 划分 | 集 | none（筛） | part（筛） |", "|---|---|---|---|"]
    for split in SPLITS:
        for dataset in sorted(counts[split]):
            cells = [f"{sum(n for k, n in figures.items() if k[:3] == (split, dataset, kind))}"
                     f"（{figures[(split, dataset, kind, True)]}）" for kind in KINDS]
            lines.append(f"| {split} | {dataset} | {' | '.join(cells)} |")
    print("\n".join(lines))
    return 0


# ------------------------------------------------------------------ retrieve (GPU, sentence-transformers)

def retrieve(args, cfg):
    import numpy as np
    from sentence_transformers import SentenceTransformer

    c = cfg["contrast"]
    entries = [e for e in _jsonl(os.path.join(c["out_dir"], "plan.jsonl")) if e["screen"]]
    pool = _jsonl(os.path.join(c["out_dir"], "pool.jsonl"))
    questions = sorted({e["question"] for e in entries})
    model = SentenceTransformer(c["retriever"], device="cuda")
    docs = model.encode([f"{d['title']} {d['text']}" for d in pool], batch_size=c["encode_batch"],
                        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    asked = model.encode(questions, batch_size=c["encode_batch"], normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=True)
    want = c["candidates"]
    out = []
    for question, vector in zip(questions, asked):
        scores = docs @ vector
        top = np.argsort(-scores)[:want * 4]
        own = normalize(question)
        picked = [pool[i]["pid"] for i in top if own not in pool[i]["questions"]][:want]
        out.append({"question": question, "candidates": picked})
    _write_jsonl(os.path.join(c["out_dir"], "candidates.jsonl"), out)
    print(f"{len(questions)} 题，每题 {want} 篇候选 -> {c['out_dir']}/candidates.jsonl")
    return 0


# ------------------------------------------------------------------ screen (NLI)

_WORDS = re.compile(r"\S+")


def list_items(gold, response):
    """The normalised names of the list items a QAMPARI record's claims are about (empty elsewhere)."""
    if gold["dataset"] != "qampari":
        return set()
    return {normalize_answer(item) for _, item in sourced_claims(gold, response, ("gold", "chosen"))
            if item and len(normalize_answer(item)) >= 3}


def names_an_item(text, items):
    padded = f" {normalize_answer(text)} "
    return any(f" {item} " in padded for item in items)


def screened_claims(gold, response):
    """{side: [claim]} of the claims a distractor must leave alone: every claim of the pool's sources."""
    return {"gold": gold["claims"], "chosen": (response.get("chosen") or {}).get("claims") or []}


def clean(scores, contradiction_threshold):
    """Would the fact gate read this (document, claim) as neither support nor contradiction without asking Qwen?"""
    if any(v["entail"] for v in scores.values()):
        return False
    return max((v["contradiction"] or 0.0 for v in scores.values()), default=0.0) < contradiction_threshold


def _scores(scores):
    return {name: {"entail": round(v["score"], 4),
                   "contradiction": None if v["contradiction"] is None else round(v["contradiction"], 4)}
            for name, v in scores.items()}


async def stage_scores(nli, names, premise, claims):
    """{side: [verdicts of `names` per claim]} (`names` None: every model)."""
    async def one(text):
        return await (nli.score(premise, text) if names is None else nli.score_with(names, premise, text))
    return {side: await asyncio.gather(*(one(claim["text"]) for claim in group)) for side, group in claims.items()}


async def screen_one(entry, gold, response, pool, candidates, nli, threshold, stages=(None,)):
    """The distractors of one variant, one per slot, in the order of the candidates. `stages`: groups of model names
    asked in turn (None: every model at once); a candidate one stage rejects is not shown to the next, so a cheap model
    first spares the expensive one most rejections and the outcome is that of asking every model."""
    claims = screened_claims(gold, response)
    items = list_items(gold, response)
    taken, tried, notes = [], 0, collections.Counter()
    for pid in candidates:
        if len(taken) == len(entry["slots"]):
            break
        doc = pool[pid]
        if pid in entry["doc_keys"] or any(pid == t["pid"] for t in taken):
            continue
        tried += 1
        if items and names_an_item(f"{doc['title']} {doc['text']}", items):
            notes["names_an_item"] += 1
            continue
        premise = format_passage(Doc(0, doc["title"], doc["text"]))
        found = {side: [{} for _ in group] for side, group in claims.items()}
        rejected = None
        for n, names in enumerate(stages):
            stage = await stage_scores(nli, names, premise, claims)
            for side, group in stage.items():
                for merged, scores in zip(found[side], group):
                    merged.update(scores)
            if not all(clean(s, threshold) for group in stage.values() for s in group):
                rejected = n
                break
        if rejected is not None:
            notes["nli" if len(stages) == 1 else f"nli_stage{rejected + 1}"] += 1
            continue
        taken.append({"pid": pid, "title": doc["title"], "text": doc["text"],
                      "scores": {side: {claim["cid"]: _scores(s) for claim, s in zip(claims[side], found[side])}
                                 for side in claims}})
    status = "ok" if len(taken) == len(entry["slots"]) else "short"
    return {"id": entry["id"], "status": status, "tried": tried, "rejected": dict(notes),
            "distractors": [{**doc, "slot": slot} for slot, doc in zip(entry["slots"], taken)]}


def screen(args, cfg):
    from atomic.nli import NLIService

    c = cfg["contrast"]
    out_path = os.path.join(c["out_dir"], "screened.jsonl")
    cut_partial_line(out_path)
    done = {row["id"] for row in _jsonl(out_path)}
    entries = [e for e in _jsonl(os.path.join(c["out_dir"], "plan.jsonl")) if e["screen"] and e["id"] not in done]
    pool = {row["pid"]: row for row in _jsonl(os.path.join(c["out_dir"], "pool.jsonl"))}
    candidates = {row["question"]: row["candidates"] for row in _jsonl(os.path.join(c["out_dir"], "candidates.jsonl"))}
    missing = sorted({e["question"] for e in entries} - set(candidates))
    if missing:
        print(f"{len(missing)} 题没有候选（如 {missing[0]!r}）：先跑 retrieve。", file=sys.stderr)
        return 1
    sources = {source_of(e["id"]) for e in entries}
    gold = {k: v for k, v in read_records(os.path.join(c["run"], "labels.jsonl")).items() if k in sources}
    responses = {k: v for k, v in read_records(os.path.join(c["run"], "responses.jsonl")).items() if k in sources}
    print(f"待筛 {len(entries)} 条变体（已完成 {len(done)} 条）")
    stats = {}

    async def run_all():
        nli = NLIService(cfg["nli"], stats)
        slots = asyncio.Semaphore(c["screen_concurrency"])
        threshold = cfg["labeling"]["contradiction_threshold"]
        first = [name for name in c.get("screen_first") or [] if name in nli.names]
        stages = (first, [name for name in nli.names if name not in first]) if first else (None,)
        print(f"筛的顺序：{' → '.join('、'.join(s) for s in stages) if first else '全部模型一起'}")
        started, finished = time.time(), 0
        seen = collections.Counter()
        with open(out_path, "a", encoding="utf-8") as out:
            async def one(entry):
                nonlocal finished
                source = source_of(entry["id"])
                async with slots:
                    row = await screen_one(entry, gold[source], responses[source], pool,
                                           candidates[entry["question"]], nli, threshold, stages)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                finished += 1
                seen.update({row["status"]: 1, "tried": row["tried"], **row["rejected"]})
                if finished % 100 == 0:
                    rejected = "、".join(f"{k} {v}" for k, v in sorted(seen.items()) if k not in ("ok", "short", "tried"))
                    print(f"[{time.strftime('%H:%M:%S')}] {finished}/{len(entries)} "
                          f"({finished / (time.time() - started):.2f}/s)；够数 {seen['ok']}、不够 {seen['short']}，"
                          f"平均每条试 {seen['tried'] / finished:.1f} 篇；被拒：{rejected or '无'}", flush=True)
            await asyncio.gather(*(one(entry) for entry in entries))
        nli.close()

    asyncio.run(run_all())
    print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}, ensure_ascii=False))
    return build(args, cfg)


# ------------------------------------------------------------------ build (no model)

def distractor_verdict(slot, scores):
    """The fact gate's verdict on a distractor that passed the screening: no support, no contradiction."""
    return {"doc": slot, "support": False, "clear": False, "scores": scores}


def swap_claims(claims, slots, scores):
    """The claims with their verdicts on the slots replaced: the screening's (`scores`: slot -> cid -> scores), or
    none at all for claims the screening did not see. Labels follow from the verdicts (gates.relabel_claims)."""
    for claim in claims:
        kept = [v for v in claim["fact"]["docs"] if v["doc"] not in slots]
        added = [distractor_verdict(slot, scores[slot][claim["cid"]]) for slot in slots
                 if claim["cid"] in scores.get(slot, {})]
        claim["fact"] = {**claim["fact"], "docs": sorted(kept + added, key=lambda v: v["doc"])}
    return relabel_claims(claims)


def variant_records(entry, screened, gold, response):
    """(labels record, responses record) of a variant whose distractors passed the screening."""
    slots = set(entry["slots"])
    by_slot = {d["slot"]: d for d in screened["distractors"]}
    vid = entry["id"]
    record = copy.deepcopy(gold)
    record["id"] = vid
    record["docs"] = [({"idx": d["idx"], "title": by_slot[d["idx"]]["title"], "text": by_slot[d["idx"]]["text"]}
                       if d["idx"] in slots else d) for d in record["docs"]]
    record["evidence_key"] = evidence_key(record["question"], record["docs"])
    record["contrast"] = {"source": entry["source"], "kind": entry["kind"], "slots": entry["slots"],
                          "removed": entry["removed"], "distractors": {str(s): by_slot[s]["pid"] for s in sorted(slots)}}
    scores = {side: {slot: by_slot[slot]["scores"][side] for slot in slots} for side in SCREENED_SIDES}
    swap_claims(record["claims"], slots, scores["gold"])
    record["coverage"] = coverage(record["ask_points"], record["claims"])
    answer = copy.deepcopy(response)
    answer["id"] = vid
    for side in SIDES:
        part = answer.get(side)
        if isinstance(part, dict) and part.get("claims"):
            swap_claims(part["claims"], slots, scores["chosen"] if side == "chosen" else {})
            part["coverage"] = coverage(answer["ask_points"], part["claims"])
            if side == "rejected":
                part["unscreened_slots"] = entry["slots"]
    return record, answer


def check_variant(entry, record, answer, original_target):
    """The invariants the construction promises (32, section 2.3, check 3); a broken one is a bug."""
    slots = set(entry["slots"])
    claims = record["claims"] + ((answer.get("chosen") or {}).get("claims") or [])
    for claim in claims:
        if supporting_docs(claim) & slots:
            raise AssertionError(f"{entry['id']}: {claim['cid']} 被干扰文档支持")
    if entry["kind"] == "none":
        left = [c["cid"] for c in claims if c["label"] in WRITABLE]
        if left:
            raise AssertionError(f"{entry['id']}: 换掉支持文档后仍有可写的陈述 {left}")
    by_pid = {fact["pid"]: fact for fact in original_target["pool"]}
    gone = {cid for pid in entry["removed"] for cid in by_pid[pid]["origins"]}
    for claim in claims:
        if claim["cid"] in gone and claim["label"] in WRITABLE:
            raise AssertionError(f"{entry['id']}: 被撤的事实 {claim['cid']} 仍可写")


def build(args, cfg):
    c = cfg["contrast"]
    target_dir = os.path.join(c["out_dir"], "variants")
    if os.path.exists(os.path.join(target_dir, "targets.jsonl")) and not getattr(args, "force", False):
        print(f"{target_dir}/targets.jsonl 已存在：重写变体记录会让它对不上。确认要重来就加 --force，并先挪开 targets.jsonl。",
              file=sys.stderr)
        return 1
    entries = {e["id"]: e for e in _jsonl(os.path.join(c["out_dir"], "plan.jsonl"))}
    screened = {row["id"]: row for row in _jsonl(os.path.join(c["out_dir"], "screened.jsonl"))}
    ok = sorted((vid for vid, row in screened.items() if row["status"] == "ok"), key=lambda v: order_key(v))
    sources = {source_of(vid) for vid in ok}
    gold = {k: v for k, v in read_records(os.path.join(c["run"], "labels.jsonl")).items() if k in sources}
    responses = {k: v for k, v in read_records(os.path.join(c["run"], "responses.jsonl")).items() if k in sources}
    targets = {k: v for k, v in read_records(os.path.join(c["run"], "targets.jsonl")).items() if k in sources}
    labels_out, responses_out = [], []
    for vid in ok:
        entry, source = entries[vid], source_of(vid)
        record, answer = variant_records(entry, screened[vid], gold[source], responses[source])
        check_variant(entry, record, answer, targets[source])
        labels_out.append(record)
        responses_out.append(answer)
    os.makedirs(target_dir, exist_ok=True)
    _write_jsonl(os.path.join(target_dir, "labels.jsonl"), labels_out)
    _write_jsonl(os.path.join(target_dir, "responses.jsonl"), responses_out)
    short = collections.Counter(entries[vid]["kind"] for vid, row in screened.items() if row["status"] != "ok")
    print(f"变体记录 {len(ok)} 条 -> {target_dir}/{{labels,responses}}.jsonl；干扰文档不够、不做的：{dict(short)}")
    print(f"下一步（超算，Qwen 加 NLI）：bash scripts/cluster/run_job.sh label --targets --output-dir {target_dir}")
    return 0


# ------------------------------------------------------------------ verify (NLI)

def verdict_of(entry, target, still_said):
    """(keep, reason) of a variant from its settled target. `still_said`: for a part variant, whether the target
    text still says a removed fact (NLI, worked out by the caller)."""
    if entry["kind"] == "none":
        return (True, "ok") if target["behaviour"] == "refuse" else (False, "none_not_refused")
    if target["behaviour"] == "refuse":
        return False, "part_refused"
    if still_said:
        return False, "part_still_said"
    return True, "ok"


def plain_text(target, cfg_targets):
    return strip_citations(render(target, cfg_targets))[0]


def verify(args, cfg):
    from atomic.nli import NLIService

    c = cfg["contrast"]
    entries = {e["id"]: e for e in _jsonl(os.path.join(c["out_dir"], "plan.jsonl"))}
    variants = read_records(os.path.join(c["out_dir"], "variants", "targets.jsonl"))
    built = read_records(os.path.join(c["out_dir"], "variants", "labels.jsonl"))
    missing = sorted(set(built) - set(variants))
    if missing:
        print(f"{len(missing)} 条变体还没有目标（如 {missing[0]}）：先把 --targets 跑完。", file=sys.stderr)
        return 1
    originals = read_records(os.path.join(c["run"], "targets.jsonl"))
    stats = {}

    async def run_all():
        nli = NLIService(cfg["nli"], stats)
        rows = []

        async def one(vid):
            entry = entries[vid]
            target = settled({**variants[vid], "readings": variants[vid].get("readings") or []},
                             c["base_rule"], cfg["targets"])
            still = False
            if entry["kind"] == "part" and target["behaviour"] != "refuse":
                text = plain_text(target, cfg["targets"])
                by_pid = {fact["pid"]: fact for fact in originals[entry["source"]]["pool"]}
                found = await asyncio.gather(*(nli.score(text, by_pid[pid]["text"]) for pid in entry["removed"]))
                still = any(v["entail"] for scores in found for v in scores.values())
            keep, reason = verdict_of(entry, target, still)
            rows.append({"id": vid, "keep": keep, "reason": reason, "behaviour": target["behaviour"]})

        await asyncio.gather(*(one(vid) for vid in sorted(variants, key=order_key)))
        nli.close()
        return rows

    rows = sorted(asyncio.run(run_all()), key=lambda r: order_key(r["id"]))
    _write_jsonl(os.path.join(c["out_dir"], "verified.jsonl"), rows)
    counts = collections.Counter((entries[r["id"]]["kind"], r["reason"]) for r in rows)
    print(f"核对 {len(rows)} 条变体：{dict(sorted(counts.items()))} -> {c['out_dir']}/verified.jsonl")
    return 0


# ------------------------------------------------------------------ export

def replace_docs(prompt, replacements):
    """The prompt with the documents at the positions of `replacements` ({position: (title, text)}) in place of
    its own; everything else (instruction, numbering, layout) as it was."""
    headers = list(evidence._DOC_HEADER.finditer(prompt))
    cue = evidence._ANSWER_CUE.search(prompt)
    end = cue.start() if cue else len(prompt)
    pieces, cursor = [], 0
    for header, following in zip(headers, headers[1:] + [None]):
        position = int(header.group(1))
        if position not in replacements:
            continue
        stop = following.start() if following else end
        body = prompt[header.end():stop]
        tail = body[len(body.rstrip()):]
        title, text = replacements[position]
        pieces += [prompt[cursor:header.end()], f"{title}): {text}{tail}"]
        cursor = stop
    pieces.append(prompt[cursor:])
    return "".join(pieces)


def variant_prompt(prompt, docs):
    """The prompt of a variant (`docs`: its labels record's documents), checked by reading it back."""
    _, _, before = parse_prompt(prompt)
    wanted = {d["idx"]: (d["title"], d["text"]) for d in docs}
    if set(wanted) != {doc.idx for doc in before}:
        raise ValueError("变体的文档编号和原提示词的不同")
    changed = {doc.idx: wanted[doc.idx] for doc in before if (doc.title, doc.text) != wanted.get(doc.idx)}
    out = replace_docs(prompt, changed)
    _, _, after = parse_prompt(out)
    if [(d.idx, d.title, d.text) for d in after] != [(d["idx"], d["title"], d["text"]) for d in docs]:
        raise ValueError("换过文档的提示词读回来对不上")
    return out


def quotas(total, sizes):
    """`total` shared out in proportion to `sizes` ({key: n}), largest remainders first, ties by key."""
    whole = sum(sizes.values())
    if not whole or not total:
        return {key: 0 for key in sizes}
    exact = {key: total * n / whole for key, n in sizes.items()}
    out = {key: int(v) for key, v in exact.items()}
    for key in sorted(exact, key=lambda k: (-(exact[k] - out[k]), k))[:total - sum(out.values())]:
        out[key] += 1
    return out


def pick_groups(variants, total):
    """The variant ids of `total` preference groups: shared among the datasets as their variants are, within a
    dataset half none and half part (the other kind fills in for a short one), each in the order of the hash."""
    by = collections.defaultdict(lambda: {kind: [] for kind in KINDS})
    for vid, (dataset, kind) in variants.items():
        by[dataset][kind].append(vid)
    picked = []
    shares = quotas(min(total, len(variants)), {d: sum(len(v) for v in kinds.values()) for d, kinds in by.items()})
    for dataset, want in sorted(shares.items()):
        lists = {kind: sorted(ids, key=order_key) for kind, ids in by[dataset].items()}
        half = {"none": want // 2, "part": want - want // 2}
        for kind, other in (("none", "part"), ("part", "none")):
            spare = half[kind] - len(lists[kind])
            if spare > 0:
                half[kind] -= spare
                half[other] += spare
        for kind in KINDS:
            picked += lists[kind][:half[kind]]
    return sorted(picked, key=order_key)


def export(args, cfg):
    from scripts.dpo.dpo_pairs import _commit, _sha256, answer_text
    from scripts.train.export_training import hf_available

    c = cfg["contrast"]
    rule = c["rule"]
    sft_out, dpo_out = os.path.join(c["train_dir"], rule), os.path.join(c["dpo_dir"], rule)
    for path in (sft_out, dpo_out):
        if os.path.exists(path) and not args.force:
            print(f"{path} 已存在：可能已经拿去训练过，确认要替换就加 --force。", file=sys.stderr)
            return 1
    use_hf = not args.jsonl_only and hf_available()
    entries = {e["id"]: e for e in _jsonl(os.path.join(c["out_dir"], "plan.jsonl"))}
    verified = {row["id"]: row for row in _jsonl(os.path.join(c["out_dir"], "verified.jsonl"))}
    variants = read_records(os.path.join(c["out_dir"], "variants", "targets.jsonl"))
    records = read_records(os.path.join(c["out_dir"], "variants", "labels.jsonl"))
    base = os.path.join(c["train_dir"], c["base_rule"])
    originals = {split: {row["id"]: row for row in _jsonl(os.path.join(base, "sft", f"{split}.jsonl"))} for split in SPLITS}
    shares = refusal_shares(os.path.join(c["train_dir"], "align"))
    kept = {vid for vid, row in verified.items() if row["keep"]}
    texts, missing = {}, []
    for vid in sorted(kept, key=order_key):
        entry = entries[vid]
        original = originals[entry["split"]].get(entry["source"])
        if original is None:
            missing.append(vid)
            continue
        target = settled({**variants[vid], "readings": variants[vid].get("readings") or []}, c["base_rule"], cfg["targets"])
        try:
            prompt = variant_prompt(original["messages"][0]["content"], records[vid]["docs"])
        except ValueError:
            missing.append(vid)
            continue
        texts[vid] = (prompt, render(target, cfg["targets"]), target["behaviour"])
    if missing:
        print(f"{len(missing)} 条变体导不出（原记录不在 {base} 的导出里，或提示词读不回来），如 {missing[0]}。", file=sys.stderr)
        return 1

    rows, groups, figures = {}, {}, {}
    for split in SPLITS:
        mix = list(originals[split].values())
        chosen = {}
        datasets = sorted({row["dataset"] for row in mix})
        figures[split] = {}
        for dataset in datasets:
            own = [row for row in mix if row["dataset"] == dataset]
            parts = [vid for vid in texts if (entries[vid]["split"], entries[vid]["dataset"], entries[vid]["kind"])
                     == (split, dataset, "part")]
            nones = sorted((vid for vid in texts if (entries[vid]["split"], entries[vid]["dataset"], entries[vid]["kind"])
                            == (split, dataset, "none")), key=order_key)
            refusals = sum(row["behaviour"] == "refuse" for row in own)
            need = none_needed(len(own), refusals, len(parts), shares[split][dataset])
            taken = nones[:need]
            chosen.update({vid: (dataset, "part") for vid in parts})
            chosen.update({vid: (dataset, "none") for vid in taken})
            total = len(own) + len(parts) + len(taken)
            figures[split][dataset] = {
                "originals": len(own), "part": len(parts), "none": len(taken), "none_needed": need,
                "none_short": max(0, need - len(nones)), "records": total,
                "refusal_share": round((refusals + len(taken)) / total, 4) if total else None,
                "align_refusal_share": round(shares[split][dataset], 4)}
        variant_rows = [{"messages": [{"role": "user", "content": texts[vid][0]},
                                      {"role": "assistant", "content": texts[vid][1]}],
                         "id": vid, "dataset": entries[vid]["dataset"], "question": entries[vid]["question"],
                         "dataset_refuses": False, "behaviour": texts[vid][2], "contrast": entries[vid]["kind"],
                         "source": entries[vid]["source"]}
                        for vid in sorted(chosen, key=order_key)]
        rows[split] = mix + variant_rows
        want = c["dpo_groups"] if split == "train" else c["dpo_test_groups"]
        pairs = []
        for vid in pick_groups(chosen, want):
            entry, (prompt, text, behaviour) = entries[vid], texts[vid]
            source = originals[split][entry["source"]]
            plain, answer = source["messages"][0]["content"], source["messages"][-1]["content"]
            common = {"run": "contrast", "dataset": entry["dataset"], "group": vid}
            pairs.append({"prompt": prompt, "chosen": answer_text(text, cfg["dpo"]),
                          "rejected": answer_text(answer, cfg["dpo"]), "id": f"{vid}+forward",
                          "kind": f"forward-{entry['kind']}", "chosen_behaviour": behaviour,
                          "rejected_behaviour": source["behaviour"], **common})
            pairs.append({"prompt": plain, "chosen": answer_text(answer, cfg["dpo"]),
                          "rejected": answer_text(text, cfg["dpo"]), "id": f"{vid}+reverse",
                          "kind": f"reverse-{entry['kind']}", "chosen_behaviour": source["behaviour"],
                          "rejected_behaviour": behaviour, **common})
        groups[split] = pairs
        figures[split]["dpo_pairs"] = dict(sorted(collections.Counter(f"{p['dataset']}/{p['kind']}" for p in pairs).items()))

    for path, layout in ((sft_out, "sft"), (dpo_out, None)):
        temp = path + ".tmp"
        shutil.rmtree(temp, ignore_errors=True)
        folder = os.path.join(temp, layout) if layout else temp
        os.makedirs(folder, exist_ok=True)
        for split in SPLITS:
            data = rows[split] if layout else groups[split]
            _write_jsonl(os.path.join(folder, f"{split}.jsonl"), data)
            if use_hf:
                from datasets import Dataset
                Dataset.from_list(data).save_to_disk(os.path.join(folder, split))
        summary = {"run": c["run"], "rule": rule, "base_rule": c["base_rule"], "commit": _commit(),
                   "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "targets": {key: cfg["targets"][key] for key in
                               ("when_check_fails", "mark_answer_flips", "hedge_mark", "gap_sentence", "refusal")},
                   "contrast": {key: c[key] for key in ("dpo_groups", "dpo_test_groups", "candidates")},
                   "figures": {split: {k: v for k, v in figures[split].items()} for split in SPLITS},
                   "save_to_disk": use_hf,
                   "inputs": {name: _sha256(os.path.join(c["out_dir"], *name.split("/")))
                              for name in ("plan.jsonl", "verified.jsonl", "variants/targets.jsonl")}}
        _write_json(os.path.join(temp, "export_stats.json" if layout else "manifest.json"), summary)
        shutil.rmtree(path, ignore_errors=True)
        os.replace(temp, path)
    for split in SPLITS:
        print(f"{split}：SFT {len(rows[split])} 条，偏好对 {len(groups[split])} 对")
        for dataset, f in sorted(figures[split].items()):
            if dataset != "dpo_pairs":
                print(f"  {dataset}：原记录 {f['originals']}、part {f['part']}、none {f['none']}（需要 {f['none_needed']}，"
                      f"缺 {f['none_short']}），拒答 {f['refusal_share']}（align {f['align_refusal_share']}）")
    print(f"-> {sft_out}/sft，{dpo_out}/{{train,test}}" + ("" if use_hf else "（只有 .jsonl）"))
    return 0


# ------------------------------------------------------------------ leak (no model)

def leak(args, cfg):
    from scripts.evaluation.evidence_probe import features, leakage_of

    c = cfg["contrast"]
    kept = {row["id"] for row in _jsonl(os.path.join(c["out_dir"], "verified.jsonl")) if row["keep"]}
    built = read_records(os.path.join(c["out_dir"], "variants", "labels.jsonl"))
    gold = read_records(os.path.join(c["run"], "labels.jsonl"))
    rows = collections.defaultdict(list)
    for vid in sorted(kept, key=order_key):
        record, source = built[vid], gold[source_of(vid)]
        kind = record["contrast"]["kind"]
        for docs, changed in ((source["docs"], False), (record["docs"], True)):
            rows[("contrast", kind)].append({"id": vid, "x": features(record["question"], docs), "changed": changed})
    out = leakage_of(rows)
    _write_json(os.path.join(c["out_dir"], "leak.json"), out)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


COMMANDS = {"plan": plan, "retrieve": retrieve, "screen": screen, "build": build, "verify": verify,
            "export": export, "leak": leak}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--force", action="store_true", help="build / export: replace what is there")
    parser.add_argument("--jsonl-only", action="store_true", help="export: do not write save_to_disk directories")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    return COMMANDS[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
