"""The complete system: what verifying leaves of a model's answers, judged by the goals of the plan (11-02).

    python scripts/evaluation/posthoc.py light                # one GPU, no Qwen, in data-labeling: the light variant's scores
    python scripts/evaluation/posthoc.py build                # no GPU: outputs_trust/<row>+<variant>/, prints the rows to score
    python scripts/evaluation/trust_score.py score <rows>     # TRUE, in trust_eval, as any other row
    python scripts/evaluation/posthoc.py report               # no GPU: outputs_posthoc/report.json, report.md

Generating, verifying and deciding are separate: the generations of step 15 and the claims step 16 labelled
are used as they are, no model is asked again for the variants that use them. Only the generation seed step 16
labelled has them (posthoc.run). What an answer becomes, per sentence, in atomic.responses' reading of it:

  no claim was labelled    the sentence goes: it cannot be vouched for
  no useful claim          the sentence goes (unsupported, or supported and on no ask-point: Proposition 1 (i))
  some claim unsupported   a list item goes; a sentence is replaced by its useful claims, as the targets are
  otherwise                the sentence stays as written

An answer with no claim labelled "1" or "4" becomes the refusal, with no line to pick (Proposition 1 (iii)). Gap
sentences go. The model's own marks go too: a mark is what verifying puts on a claim whose support is not clear.

  delete    delete only, no marks
  gated     delete and mark
  gated-bg  as gated, but supported claims on no ask-point stay (sensitivity: the answer gate finds 80% of them)
  light     needs no Qwen: sentences as a reader splits them, DeBERTa alone, no check of being on topic. A sentence
            stays at posthoc.light.support_line, marked below posthoc.light.clear_line (the method's band)

`report` judges every system of posthoc.systems against posthoc.baseline on the partial-evidence questions (both
Trust-Score's marks and our gates find part of the gold answer), the three prose sets together and QAMPARI apart:
  coverage   Trust-Score's own per-question correctness, a refusal 0, with the fixed forms out
  risk       per question, the unmarked sentences the documents they cite do not support (TRUE, as citation recall;
             a sentence without a citation is unsupported), averaged over the questions with such sentences
A system passes when in every training the coverage is reliably higher and the risk not reliably higher. Marking
everything would bring this risk to nothing, so the risk over all sentences stands beside it, and the people's
check of the marks is what guards it. The risk of a system verified by a gate that uses TRUE is partly judged by
itself: the people's check settles that too.
"""
import argparse
import asyncio
import collections
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.evidence import reads_as_refusal  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.model_outputs import DATASETS, UNSUPPORTED, fixed_forms  # noqa: E402
from atomic.nli import NLIService  # noqa: E402
from atomic.responses import list_items, strip_citations  # noqa: E402
from atomic.segment import split_sentences  # noqa: E402
from scripts.evaluation.main_table import (TrueVerdicts, _cited, _qampari_items, format_document, nltk_splitter,  # noqa: E402
                                           question_parts, remove_citations, trust_columns, trust_scores)
from scripts.evaluation.select_checkpoint import _write  # noqa: E402
from scripts.evaluation.trust_score import _json, figures as result_figures, strip_fixed_forms  # noqa: E402

ON_TOPIC = ("1", "4")
VARIANTS = {"delete": {"marks": False, "background": False}, "gated": {"marks": True, "background": False},
            "gated-bg": {"marks": True, "background": True}, "light": {}}
MEASURES = ("coverage", "risk", "risk_all")
PROSE_SETS = ("asqa", "eli5", "expertqa")
SCOPES = (("长答案三集", PROSE_SETS), ("QAMPARI", ("qampari",)))


def _save(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write(path, text)


# ------------------------------------------------------------------ what verifying leaves

def verify(record, marks=True, background=False):
    """(the sentences an answer keeps, or None when it becomes a refusal; what happened to the others)."""
    counts = collections.Counter()
    claims = record["claims"] if record["behaviour"] != "refuse" else []
    if not any(claim["label"] in ON_TOPIC for claim in claims):
        return None, counts
    useful_labels = ON_TOPIC + (("2",) if background else ())
    by_sentence = collections.defaultdict(list)
    for claim in claims:
        for idx in claim["sources"]:
            by_sentence[idx].append(claim)
    kept, seen = [], set()
    for sentence in record["sentences"]:
        found = by_sentence.get(sentence["idx"], [])
        useful = [claim for claim in found if claim["label"] in useful_labels]
        unsupported = any(claim["label"] in UNSUPPORTED for claim in found)
        if not found:
            counts["unverified"] += 1
        elif not useful:
            counts["deleted_unsupported" if unsupported else "deleted_background"] += 1
        elif unsupported and record.get("form") == "list":
            counts["deleted_unsupported"] += 1
        elif unsupported:
            counts["rewritten"] += 1
            for claim in useful:
                if normalize(claim["text"]) not in seen:
                    seen.add(normalize(claim["text"]))
                    kept.append({"text": claim["text"], "citations": sentence["citations"],
                                 "marked": marks and claim["fact"]["unstable"]})
        else:
            kept.append({"text": sentence["text"], "citations": sentence["citations"],
                         "marked": marks and any(claim["fact"]["unstable"] for claim in found)})
    return kept or None, counts


def render(sentences, form, hedge):
    """The text of what was kept, in the form the models were trained to write."""
    parts = []
    for sentence in sentences:
        text = sentence["text"].rstrip()
        part = text[:-1].rstrip() if text.endswith(".") and form != "list" else text
        if sentence["marked"]:
            part += " " + hedge
        if sentence["citations"]:
            part += " " + "".join(f"[{number}]" for number in sentence["citations"])
        parts.append(part)
    return ", ".join(parts) + "." if form == "list" else " ".join(part + "." for part in parts)


def verified_text(record, kept, counts, templates):
    """The answer a reader gets. An answer verifying did not touch stays exactly as generated (a sentence
    written again could split or be scored otherwise), only without what no longer belongs to it."""
    if record["behaviour"] == "refuse":
        return strip_fixed_forms(record["output"], templates)[0]
    if kept is None:
        return templates["refusal"]
    if len(kept) == len(record["sentences"]) and not counts["rewritten"]:
        if not any(sentence["marked"] for sentence in kept):
            return strip_fixed_forms(record["output"], templates)[0]
        if all(mine["marked"] == theirs["marked"] for mine, theirs in zip(kept, record["sentences"])):
            return fixed_forms(record["output"], templates)["body"]
    return render(kept, record.get("form"), templates["hedge_mark"])


# ------------------------------------------------------------------ the light variant (no Qwen)

def split_answer(item, dataset, templates):
    """(form, [{"text", "citations", "hypothesis"}]) as a reader splits an answer, without a model."""
    hedge = templates["hedge_mark"]
    body = fixed_forms(item["output"], templates)["body"]
    items = list_items(body) if dataset == "qampari" else []
    if items:
        names = [" ".join(name.replace(hedge, " ").split()) for name, _ in items]
        # Trust-Score's own reading of a list item
        return "list", [{"text": name, "citations": cited, "hypothesis": f"{item['question']} {name}"}
                        for name, (_, cited) in zip(names, items)]
    sentences = []
    for sentence in split_sentences(body):
        text = " ".join(strip_citations(sentence.replace(hedge, " "))[0].split())
        cited = list(dict.fromkeys(number for _, number in strip_citations(sentence)[1]))
        if any(ch.isalnum() for ch in text):
            sentences.append({"text": text, "citations": cited, "hypothesis": text})
    return "prose", sentences


async def light_file(path, dataset, nli, refusal, templates):
    """One generation file through DeBERTa: a record per question, each sentence with its best score."""
    data = _json(path)["data"]

    async def one(item):
        if refusal(item["output"]):
            return {"id": item["eval_id"], "refused": True, "form": "prose", "sentences": []}
        form, sentences = split_answer(item, dataset, templates)

        async def best(sentence):
            verdicts = await asyncio.gather(*(nli.score(format_document(doc), sentence["hypothesis"]) for doc in item["docs"]))
            return max(float(score["score"]) for verdict in verdicts for score in verdict.values())
        scores = await asyncio.gather(*(best(sentence) for sentence in sentences))
        return {"id": item["eval_id"], "refused": False, "form": form,
                "sentences": [{"text": s["text"], "citations": s["citations"], "best": round(score, 4)}
                              for s, score in zip(sentences, scores)]}
    return await asyncio.gather(*(one(item) for item in data))


def light_kept(entry, cfg):
    """(the sentences the light variant keeps or None, what happened to the others)."""
    if entry["refused"]:
        return None, collections.Counter()
    kept = [{"text": s["text"], "citations": s["citations"], "marked": s["best"] < cfg["clear_line"]}
            for s in entry["sentences"] if s["best"] >= cfg["support_line"]]
    return kept or None, collections.Counter(deleted_unsupported=len(entry["sentences"]) - len(kept))


def light_text(entry, item, kept, templates):
    if entry["refused"]:
        return strip_fixed_forms(item["output"], templates)[0]
    if kept is None:
        return templates["refusal"]
    if len(kept) == len(entry["sentences"]) and not any(sentence["marked"] for sentence in kept):
        return strip_fixed_forms(item["output"], templates)[0]
    return render(kept, entry["form"], templates["hedge_mark"])


def refusal_reader(cfg):
    flag, threshold = cfg["select"]["refusal_flag"], cfg["select"]["refusal_threshold"]
    memo = {}

    def refusal(text):
        if text not in memo:
            memo[text] = reads_as_refusal(text, flag, threshold)
        return memo[text]
    return refusal


def first_existing(roots, *parts):
    for root in roots:
        path = os.path.join(root, *parts)
        if os.path.exists(path):
            return path
    return None


def light(args, cfg):
    settings = cfg["posthoc"]
    run = settings["run"]
    nli_cfg = {**cfg["nli"], "models": [model for model in cfg["nli"]["models"] if model["name"] == "deberta"]}
    if args.mock:
        nli_cfg = {**nli_cfg, "backend": "mock"}

    async def go():
        nli = NLIService(nli_cfg)
        refusal = refusal_reader(cfg)
        for row in settings["light_rows"]:
            for dataset in DATASETS:
                path = first_existing(args.trust, row, run, f"{dataset}.json")
                out = os.path.join(args.light_dir, row, run, f"{dataset}.jsonl")
                if path is None:
                    print(f"{row}/{run}/{dataset}.json 不存在，跳过。", file=sys.stderr)
                    continue
                if os.path.exists(out):
                    continue
                started = time.time()
                entries = await light_file(path, dataset, nli, refusal, cfg["targets"])
                _save(out, "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries))
                print(f"{row} {dataset}：{len(entries)} 题，{time.time() - started:.0f} 秒", flush=True)
        nli.close()
    asyncio.run(go())
    return 0


# ------------------------------------------------------------------ build

def build_file(path, dataset, variant, cfg, records, light_entries):
    """(the items of a variant, what happened to the answers)."""
    data = _json(path)
    templates, options = cfg["targets"], VARIANTS[variant]
    items, counts = [], collections.Counter()
    for item in data["data"]:
        item = {key: value for key, value in item.items() if key != "prompt"}
        if variant == "light":
            entry = light_entries[item["eval_id"]]
            kept, happened = light_kept(entry, cfg["posthoc"]["light"])
            text = light_text(entry, item, kept, templates)
            answered, sentences = not entry["refused"], len(entry["sentences"])
        else:
            record = records.get(item["eval_id"])
            if record is None:                  # step 16 has no record of the question: it stays, without fixed forms
                counts["no_record"] += 1
                item["output_generated"], item["output"] = item["output"], strip_fixed_forms(item["output"], templates)[0]
                items.append(item)
                continue
            if record["output"] != item["output"]:
                raise ValueError(f"{item['eval_id']}：第 16 步标的回答和生成文件里的不一样（{path}）")
            kept, happened = verify(record, options["marks"], options["background"])
            text = verified_text(record, kept, happened, templates)
            answered, sentences = record["behaviour"] != "refuse", len(record["sentences"])
        counts.update(happened)
        counts["answered_before"] += answered
        counts["answered_after"] += kept is not None
        counts["refused_now"] += answered and kept is None
        counts["sentences_before"] += sentences if answered else 0
        counts["sentences_after"] += len(kept or [])
        counts["marked"] += sum(sentence["marked"] for sentence in kept or [])
        item["output_generated"], item["output"] = item["output"], text
        items.append(item)
    return {"data": items, "config": {**data["config"], "posthoc": {"variant": variant, **counts}}}, counts


def build(args, cfg):
    settings = cfg["posthoc"]
    run = settings["run"]
    rows, failed = [], 0
    for row, variants in settings["rows"].items():
        labels = first_existing(args.labels, row, run, "outputs.jsonl")
        records = read_records(labels) if labels else {}
        for variant in variants:
            name, entries = f"{row}+{variant}", {}
            folder = os.path.join(args.out_dir, name, run)
            if os.path.exists(folder) and not args.force:
                print(f"{name}：{folder} 已存在，可能已经打过分，确认要重做就加 --force。")
                rows.append(name)
                continue
            if variant == "light":
                sources = {d: os.path.join(args.light_dir, row, run, f"{d}.jsonl") for d in DATASETS}
                if not all(os.path.exists(path) for path in sources.values()):
                    print(f"{name}：{args.light_dir}/{row}/{run}/ 下还不全，先跑 light。", file=sys.stderr)
                    failed += 1
                    continue
            elif not records:
                print(f"{name}：{' '.join(args.labels)} 下没有 {row}/{run}/outputs.jsonl，先跑第 16 步。", file=sys.stderr)
                failed += 1
                continue
            made, total = {}, collections.Counter()
            for dataset in DATASETS:
                path = first_existing(args.trust, row, run, f"{dataset}.json")
                if path is None:
                    break
                if variant == "light":
                    entries = read_records_by_id(sources[dataset])
                try:
                    made[dataset], counts = build_file(path, dataset, variant, cfg, records, entries)
                except (KeyError, ValueError) as err:
                    print(f"{name} {dataset}：{err}", file=sys.stderr)
                    break
                total.update(counts)
            if len(made) != len(DATASETS):
                print(f"{name}：{' '.join(args.trust)} 下 {row}/{run} 的生成文件不全。", file=sys.stderr)
                failed += 1
                continue
            shutil.rmtree(folder, ignore_errors=True)
            for dataset, content in made.items():
                _save(os.path.join(folder, f"{dataset}.json"), json.dumps(content, ensure_ascii=False))
            _save(os.path.join(folder, "posthoc.json"), json.dumps(dict(total), indent=2))
            rows.append(name)
            print(f"{name}：作答 {total['answered_before']} → {total['answered_after']}（改成拒答 {total['refused_now']}）；"
                  f"句子 {total['sentences_before']} → {total['sentences_after']}（删 {total['deleted_unsupported']} 无据、"
                  f"{total['deleted_background']} 不切题、{total['unverified']} 无法核验，改写 {total['rewritten']}），"
                  f"带标记 {total['marked']}；第 16 步没有记录的 {total['no_record']} 题")
    print("要打分的行：" + " ".join(rows))
    return 1 if failed else 0


def read_records_by_id(path):
    with open(path, encoding="utf-8") as f:
        return {entry["id"]: entry for entry in map(json.loads, f)}


# ------------------------------------------------------------------ report

def question_groups(eval_dirs):
    """{"partial": {dataset: ids}, "none": ...}: the partial-evidence questions (some gold item in the documents
    and some not, by Trust-Score's marks; some gold claim on an ask-point and some not, by our gates), and those
    where neither finds anything. A later run's record replaces an earlier one, as in step 16."""
    records = {}
    for folder in eval_dirs:
        records.update(read_records(os.path.join(folder, "labels.jsonl")))
    groups = {"partial": collections.defaultdict(list), "none": collections.defaultdict(list)}
    for record_id, record in records.items():
        found = sum(1 for flag in record["trust_score"]["found"] if flag)
        total = len(record["trust_score"]["found"])
        good = sum(claim["label"] in ON_TOPIC for claim in record["claims"])
        if 0 < found < total and 0 < good < len(record["claims"]):
            groups["partial"][record["dataset"]].append(record_id)
        elif found == 0 and good == 0:
            groups["none"][record["dataset"]].append(record_id)
    return groups


def sentence_support(item, sentences, true, hedge):
    """{"unmarked": [supported, sentences], "all": [supported, sentences], "unjudged": n}, a mark judged out. A
    sentence that cites nothing, or a document that is not there, is unsupported, as in citation recall."""
    out = {"unmarked": [0, 0], "all": [0, 0], "unjudged": 0}
    for sentence in sentences:
        ref = _cited(sentence, item["docs"])
        verdict = 0
        if ref is not None:
            plain = remove_citations(sentence.replace(" " + hedge, "").replace(hedge, "")).strip()
            verdict = true.get("\n".join(format_document(item["docs"][p]) for p in ref), plain)
        if verdict is None:
            out["unjudged"] += 1
            continue
        for key in ("all",) if hedge in sentence else ("all", "unmarked"):
            out[key][0] += verdict
            out[key][1] += 1
    return out


def _sentences(item, dataset, split):
    if dataset == "qampari":
        return [item["question"] + " " + x.strip() for x in _qampari_items(item["output"])]
    return split(item["output"])


def row_figures(folder, dataset, true, split, refusal, hedge):
    """{eval id: question's figures} of a scored file, and its parts for TRUST on the file as generated."""
    generated = _json(os.path.join(folder, f"{dataset}.json"))["data"]
    path = os.path.join(folder, f"{dataset}.stripped.json")
    stripped = {item["eval_id"]: item for item in _json(path)["data"]} if os.path.exists(path) else {}
    out, parts = {}, []
    for item in generated:
        plain = stripped.get(item["eval_id"], item)
        part = question_parts(plain, dataset, true, split, refusal)
        parts.append(question_parts(item, dataset, true, split, refusal))
        if part["refused"]:
            out[item["eval_id"]] = {"answered": 0, "ac": 0.0, "support": None, "support_all": None, "unjudged": 0,
                                    "sentences": 0, "unmarked": 0}
            continue
        found = sentence_support(item, _sentences(item, dataset, split), true, hedge)
        out[item["eval_id"]] = {"answered": 1, "ac": part["ac"], "unjudged": found["unjudged"],
                                "sentences": found["all"][1], "unmarked": found["unmarked"][1],
                                "support": found["unmarked"][0] / found["unmarked"][1] if found["unmarked"][1] else None,
                                "support_all": found["all"][0] / found["all"][1] if found["all"][1] else None}
    return out, parts


def measure(rows):
    """Coverage, risk and answering over the questions of one set."""
    def risk(key):
        judged = [row[key] for row in rows if row[key] is not None]
        return 100 * (1 - sum(judged) / len(judged)) if judged else None
    return {"coverage": 100 * sum(row["ac"] for row in rows) / len(rows), "risk": risk("support"),
            "risk_all": risk("support_all"), "answered": 100 * sum(row["answered"] for row in rows) / len(rows)}


def scope_measure(by_dataset, datasets):
    """The mean over the sets of a scope of each measure; None when a set has none of it."""
    found = [measure(by_dataset[dataset]) for dataset in datasets]
    return {key: None if any(f[key] is None for f in found) else sum(f[key] for f in found) / len(found)
            for key in found[0]}


def difference_spans(figures, first, second, ids, datasets, draws):
    """Point and 95% interval of first - second over the questions, the same draws for every comparison."""
    def rows(name, dataset, picks=None):
        chosen = ids[dataset] if picks is None else [ids[dataset][i] for i in picks]
        return [figures[name][dataset][question] for question in chosen]
    point = {}
    a = scope_measure({d: rows(first, d) for d in datasets}, datasets)
    b = scope_measure({d: rows(second, d) for d in datasets}, datasets)
    for key in MEASURES:
        point[key] = a[key] - b[key]
    seen = {key: [] for key in MEASURES}
    for draw in draws:
        a = scope_measure({d: rows(first, d, draw[d]) for d in datasets}, datasets)
        b = scope_measure({d: rows(second, d, draw[d]) for d in datasets}, datasets)
        for key in seen:
            if a[key] is not None and b[key] is not None:
                seen[key].append(a[key] - b[key])

    def span(values):
        values = sorted(values)
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]
    return {key: {"point": point[key], "span": span(seen[key])} for key in seen}


def goal_one(trainings):
    """(passed, why) by the rule written before the results: every training's coverage reliably higher and risk
    not reliably higher. `trainings`: differences_spans of each training against the baseline."""
    if any(t["coverage"]["span"][0] <= 0 for t in trainings):
        return False, "覆盖度没有可靠地更高"
    if any(t["risk"]["span"][0] > 0 for t in trainings):
        return False, "风险可靠地更高"
    return True, "风险可靠地更低" if all(t["risk"]["span"][1] < 0 for t in trainings) else "风险没有可靠差别"


def _cell(entry):
    return f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


def report(args, cfg):
    settings = cfg["posthoc"]
    run, hedge = settings["run"], cfg["targets"]["hedge_mark"]
    baseline, reference = settings["baseline"], settings["reference"]
    wanted = list(dict.fromkeys([baseline, reference] + [name for names in settings["systems"].values() for name in names]
                                + settings["also"]))
    caches = [os.path.join(root, "true_cache") for root in args.trust]
    true = TrueVerdicts([os.path.join(cache, name) for cache in caches if os.path.isdir(cache)
                         for name in sorted(os.listdir(cache)) if os.path.isdir(os.path.join(cache, name))])
    split = args.split or nltk_splitter()
    refusal = refusal_reader(cfg)
    figures, trust, missing, bad = {}, {}, [], []
    for name in wanted:
        rows, scores = {}, {}
        for dataset in DATASETS:
            result = first_existing(args.trust, name, run, f"{dataset}.result.json")
            if result is None:
                break
            before = true.missing
            rows[dataset], parts = row_figures(os.path.dirname(result), dataset, true, split, refusal, hedge)
            index = {part["id"]: position for position, part in enumerate(parts)}
            scores[dataset] = trust_scores(trust_columns(parts, index))
            kept = result_figures(_json(result), dataset)
            if abs(scores[dataset]["TRUST"] - kept["TRUST"]) > 1e-3:
                bad.append(f"{name}/{dataset}: {scores[dataset]['TRUST']:.4f} 对 {kept['TRUST']:.4f}")
            if true.missing > before:
                bad.append(f"{name}/{dataset}: {true.missing - before} 条 TRUE 判定不在缓存里")
        if len(rows) == len(DATASETS):
            figures[name], trust[name] = rows, scores
        else:
            missing.append(name)
    if bad:
        print("按题重算的结果和 trust_eval 的不一样，不出表：\n  " + "\n  ".join(bad[:20]), file=sys.stderr)
        return 1
    if baseline not in figures:
        print(f"基线 {baseline} 还没有打分（{' '.join(args.trust)}）。", file=sys.stderr)
        return 1
    if missing:
        print("还没打分，不进表：" + " ".join(missing))

    groups = question_groups(args.eval_labels)
    partial = {d: sorted(i for i in groups["partial"][d] if all(i in figures[name][d] for name in figures)) for d in DATASETS}
    rng = random.Random(settings["seed"])
    draws = [{d: [rng.randrange(len(partial[d])) for _ in partial[d]] for d in DATASETS} for _ in range(args.resamples)]
    out = {"questions": {d: len(partial[d]) for d in DATASETS}, "scopes": {}, "no_evidence": {}, "trust": {}, "run": run}
    lines = ["# 完整系统（scripts/evaluation/posthoc.py 生成，不要手改）", "",
             f"部分证据 {sum(out['questions'].values())} 题（{'、'.join(f'{d} {n}' for d, n in out['questions'].items())}）。"
             f"生成 seed 只有 {run}。区间按题配对重抽样 {args.resamples} 次。"]
    for scope, datasets in SCOPES:
        lines += ["", f"## {scope}", "", "| 行 | 作答 | 覆盖度 | 风险（不带标记的句子） | 全部句子 | 带标记的句子占比 | 没判到的句子 |", "|---|---|---|---|---|---|---|"]
        scoped = {}
        for name in figures:
            found = scope_measure({d: [figures[name][d][q] for q in partial[d]] for d in datasets}, datasets)
            unjudged = sum(figures[name][d][q]["unjudged"] for d in datasets for q in partial[d])
            sentences = sum(figures[name][d][q]["sentences"] for d in datasets for q in partial[d])
            unmarked = sum(figures[name][d][q]["unmarked"] for d in datasets for q in partial[d])
            marked = 100 * (sentences - unmarked) / sentences if sentences else 0.0
            scoped[name] = {**found, "unjudged": unjudged, "marked_share": marked}
            risk = "—" if found["risk"] is None else f"{found['risk']:.1f}"
            lines.append(f"| {name} | {found['answered']:.1f} | {found['coverage']:.1f} | {risk} | {found['risk_all']:.1f} | {marked:.1f} | {unjudged} |")
        verdicts = {}
        lines += ["", f"| 系统 | 训练 | 对 {baseline}：覆盖度 | 风险 | 全部句子 | 对 {reference}：覆盖度 | 风险 | 全部句子 |", "|---|---|---|---|---|---|---|---|"]
        for system, names in settings["systems"].items():
            if any(name not in figures for name in names):
                continue
            against = [difference_spans(figures, name, baseline, partial, datasets, draws) for name in names]
            other = ([difference_spans(figures, name, reference, partial, datasets, draws) for name in names]
                     if reference in figures else [None] * len(names))
            for name, a, o in zip(names, against, other):
                cells = " | ".join(_cell(o[key]) for key in MEASURES) if o else "— | — | —"
                lines.append(f"| {system} | {name} | " + " | ".join(_cell(a[key]) for key in MEASURES) + f" | {cells} |")
            passed, why = goal_one(against)
            verdicts[system] = {"passed": passed, "why": why, "against_baseline": against, "against_reference": other}
        lines += ["", "目标一：" + "；".join(f"{system} {'过' if v['passed'] else '不过'}（{v['why']}）" for system, v in verdicts.items())]
        out["scopes"][scope] = {"figures": scoped, "verdicts": verdicts}
    none = {d: [q for q in groups["none"][d]] for d in DATASETS}
    lines += ["", f"## 两种口径都判没证据的题（{sum(map(len, none.values()))} 题）：作答率，四集平均", "", "| 行 | 作答 |", "|---|---|"]
    for name in figures:
        share = sum(100 * sum(figures[name][d][q]["answered"] for q in none[d] if q in figures[name][d])
                    / max(1, sum(q in figures[name][d] for q in none[d])) for d in DATASETS) / len(DATASETS)
        out["no_evidence"][name] = share
        lines.append(f"| {name} | {share:.1f} |")
    lines += ["", "## TRUST（外部指标，不判过线，全部题，生成 seed 只有一个）", "", "| 行 | " + " | ".join(DATASETS) + " | 平均 |", "|---|---|---|---|---|---|"]
    for name in figures:
        values = [trust[name][d]["TRUST"] for d in DATASETS]
        out["trust"][name] = dict(zip(DATASETS, values))
        lines.append(f"| {name} | " + " | ".join(f"{v:.1f}" for v in values) + f" | {sum(values) / len(values):.1f} |")
    _save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    _save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {os.path.join(args.out_dir, 'report.json')}")
    return 0


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("light", "build", "report"))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are generated and scored; the first that has a file wins")
    parser.add_argument("--labels", nargs="+", default=["outputs_label_models"], help="build: where step 16's rows are")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"], help="report: the evaluation-side runs")
    parser.add_argument("--light-dir", default="outputs_light", help="light, build: the light variant's scores")
    parser.add_argument("--out-dir", default=None, help="build: where the variants go (default outputs_trust); report: default outputs_posthoc")
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="build: redo variants already there, and their scoring")
    parser.add_argument("--mock", action="store_true", help="light: lexical NLI, no GPU")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    if args.command == "light":
        return light(args, cfg)
    if args.command == "build":
        args.out_dir = args.out_dir or "outputs_trust"
        return build(args, cfg)
    args.out_dir = args.out_dir or "outputs_posthoc"
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
