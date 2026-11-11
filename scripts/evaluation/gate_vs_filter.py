"""Where the gate and TRUE's sentence filter part ways (plan, 11-10 and 11-11, step 2 d): described, not judged.

    python scripts/evaluation/gate_vs_filter.py report     # no GPU (NLTK): <out dir>/report.json, report.md, units.jsonl

On the partial-evidence questions, for each start of step 2 (verifier_sweep.trainings), every unit of an answer as
TRUE's filter reads it (verifier_sweep.units: a sentence as NLTK splits it; on QAMPARI an item, the unit em5
counts) falls in a cell by what the two sides do with it:

  both, gate only, TRUE only, neither   the gate without marks (<start>+delete) keeps the sentence as written or
                                        deletes it; the filter keeps it when TRUE scores it at least the
                                        threshold (0.50) against one of the five documents
  rewritten                             the gate replaced the sentence with its claims (apart, by TRUE's choice)
  unaligned                             the unit has no word in common with any sentence of the record

The gate decides on the sentences of the step-16 record (atomic.responses' reading), the filter and the judges on
NLTK's. A unit takes the fate of the record sentence it overlaps most (user, 11-11: by text overlap, difflib over
the words; ties go to the first sentence at or after the previous unit's), and the share of its words that
sentence matches is reported. Answers the model refused itself are left out (both sides refuse them).

Of the units in each cell:
  - MiniCheck's verdict as the unsupported rate reads the unit (the documents it cites; citing none: unsupported);
  - whether a document TRUE scores highest is one the unit cites (user, 11-11, added before any result);
  - on QAMPARI, whether the item is a gold answer as em5 counts precision.
Of the units only TRUE keeps, why the gate deleted them (posthoc.verify: unsupported, off topic, no claim, the
whole answer refused), and whether arbitration alone deleted them: relabelled with every arbitrated per-document
verdict read as support (lenient), the gate keeps the sentence as written. Of the units only the gate keeps,
whether arbitration alone kept them: relabelled with every arbitrated verdict read as no support (c's strict gate;
user, 11-11), the gate no longer keeps it as written. Both readings change only the stored verdicts and call
gates.relabel_claims; relabelling a record without a change must give back the labels it stores, and the gate rows
already built (<start>+delete) must read as posthoc.verified_text has them, or the report stops.
"""
import argparse
import collections
import copy
import difflib
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic import gates  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.evidence import normalize_answer  # noqa: E402
from atomic.label import read_records  # noqa: E402
from scripts.evaluation import posthoc, verifier_sweep  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, _cited, nltk_splitter, remove_citations  # noqa: E402

OUT_DIR = "outputs_gate_vs_filter"
VERIFIER = "true"
CELLS = ("both", "gate_only", "true_only", "neither", "rewritten", "unaligned")
CELL_NAMES = {"both": "两边都留", "gate_only": "只闸门留", "true_only": "只 TRUE 留", "neither": "都删",
              "rewritten": "闸门改写", "unaligned": "对不上"}
DELETIONS = ("deleted_unsupported", "deleted_background", "unverified", "refused")
FATE_NAMES = {"kept": "原样留下", "rewritten": "改写", "deleted_unsupported": "判无据", "deleted_background": "不切题",
              "unverified": "没标到", "refused": "整题改拒"}
PROSE = "长答案三集"
_WORD = re.compile(r"\w+")


# ------------------------------------------------------------------ the gate's side

def gate_fates(record):
    """What the gate without marks does to each sentence of a step-16 record: "kept" (as written), "rewritten",
    a deletion of posthoc.verify's counts, or "refused" for every sentence when the answer becomes the refusal."""
    fates = []
    kept, _ = posthoc.verify(record, marks=False, fates=fates)
    return ["refused"] * len(record["sentences"]) if kept is None else fates


def arbitration_read(record, support):
    """A copy of a step-16 record with every arbitrated per-document verdict read as `support` (not clear), its
    claims relabelled: False is c's strict gate, True the lenient reading. A changed verdict is no contradiction."""
    out = copy.deepcopy(record)
    for claim in out["claims"]:
        for verdict in claim["fact"]["docs"]:
            if verdict.get("arbitrated"):
                verdict["support"], verdict["clear"] = support, False
    gates.relabel_claims(out["claims"])
    return out


def relabels_unchanged(record):
    """Whether relabelling a record's claims from the verdicts it stores gives back its labels and marks."""
    again = gates.relabel_claims(copy.deepcopy(record["claims"]))
    return all(a["label"] == b["label"] and a["fact"]["unstable"] == b["fact"]["unstable"] for a, b in zip(record["claims"], again))


# ------------------------------------------------------------------ the alignment

def words(text):
    return _WORD.findall(text.lower())


def align(units, sentences):
    """[(index of the sentence or None, share of the unit's words it matches)] for each unit text: the sentence it
    overlaps most, by difflib's matching blocks over the words; ties go to the first at or after the previous
    unit's sentence. None when no sentence has a word in common with it."""
    targets = [words(sentence) for sentence in sentences]
    out, last = [], 0
    for unit in units:
        mine = words(unit)
        overlap = [sum(block.size for block in difflib.SequenceMatcher(None, mine, target, autojunk=False).get_matching_blocks())
                   for target in targets]
        best = max(overlap, default=0)
        if best == 0:
            out.append((None, 0.0))
            continue
        tied = [i for i, found in enumerate(overlap) if found == best]
        last = next((i for i in tied if i >= last), tied[0])
        out.append((last, best / len(mine)))
    return out


def unit_text(claim, item, dataset):
    """The words of a unit the alignment uses: the claim as the risk reads it, on QAMPARI without the question."""
    return claim[len(item["question"]):].strip() if dataset == "qampari" else claim


# ------------------------------------------------------------------ what is known about a unit

def judged(item, sentence, judge, hedge):
    """(cites a document, verdict) of a unit as the unsupported rate reads it: 0 when it cites none (or a document
    that is not there), None when the judge has not judged it."""
    ((_, passage, claim),) = posthoc.risk_pairs(item, [verifier_sweep.unmarked(sentence, hedge)], hedge)
    if passage is None:
        return False, 0
    return True, judge.get(passage, claim)


def best_cited(item, sentence, scores):
    """Whether a document TRUE scores highest is one the unit cites (its first three, as the unsupported rate reads
    them); None when it cites none."""
    cited = _cited(sentence, item["docs"])
    if cited is None or not scores:
        return None
    top = max(scores)
    return any(scores[p] == top for p in cited)


def in_gold(item, sentence, hedge):
    """Whether a QAMPARI unit ("question item [n]") is a gold answer as em5 counts precision: the item, normalised,
    among the aliases of the gold answers some document holds."""
    found = [any(doc["answers_found"][i] for doc in item["docs"]) for i in range(len(item["answers"]))]
    name = normalize_answer(remove_citations(verifier_sweep.unmarked(sentence, hedge))[len(item["question"]):].strip())
    return bool(name) and any(name == normalize_answer(alias) for i, aliases in enumerate(item["answers"]) if found[i]
                              for alias in aliases)


def answer_units(item, dataset, record, scores, threshold, split, gap, hedge, minicheck):
    """[unit entry] of an answer both sides answered. `scores`: TRUE's scores of its units against each document."""
    pairs = verifier_sweep.units(item, dataset, split, gap, hedge)
    if len(scores) != len(pairs):
        raise ValueError(f"{item['eval_id']}：TRUE 的分数 {len(scores)} 句，NLTK 分出 {len(pairs)} 句")
    fates, strict = gate_fates(record), gate_fates(arbitration_read(record, False))
    lenient = gate_fates(arbitration_read(record, True))
    where = align([unit_text(claim, item, dataset) for _, claim in pairs], [s["text"] for s in record["sentences"]])
    out = []
    for position, ((sentence, claim), row, kept, (at, share)) in enumerate(zip(pairs, scores, verifier_sweep.keeps(scores, threshold), where)):
        fate = None if at is None else fates[at]
        if fate is None:
            cell = "unaligned"
        elif fate == "rewritten":
            cell = "rewritten"
        elif fate == "kept":
            cell = "both" if kept else "gate_only"
        else:
            cell = "true_only" if kept else "neither"
        cites, verdict = judged(item, sentence, minicheck, hedge)
        out.append({"id": item["eval_id"], "set": dataset, "position": position, "claim": claim, "cell": cell,
                    "true_kept": kept, "true_best": round(max(row), 4) if row else None, "gate": fate,
                    "record_sentence": at, "matched": round(share, 4),
                    "strict": None if at is None else strict[at], "lenient": None if at is None else lenient[at],
                    "cites": cites, "minicheck": verdict, "best_cited": best_cited(item, sentence, row),
                    "gold": in_gold(item, sentence, hedge) if dataset == "qampari" else None})
    return out


# ------------------------------------------------------------------ figures

def _share(flags):
    flags = [bool(f) for f in flags if f is not None]
    return {"share": 100 * sum(flags) / len(flags) if flags else None, "n": len(flags)}


def summarize(entries):
    """The figures of one group of units, pooled over the units."""
    cells = collections.Counter(e["cell"] for e in entries)
    out = {"units": len(entries), "cells": {c: cells[c] for c in CELLS},
           "alignment": {"whole": sum(e["matched"] >= 1 for e in entries), "under_half": sum(e["matched"] < 0.5 for e in entries),
                         "mean": 100 * sum(e["matched"] for e in entries) / len(entries) if entries else None},
           "rewritten_true_kept": sum(e["cell"] == "rewritten" and e["true_kept"] for e in entries)}
    for cell in ("both", "gate_only", "true_only", "neither"):
        chosen = [e for e in entries if e["cell"] == cell]
        out[cell] = {"n": len(chosen), "minicheck_supported": _share(e["minicheck"] == 1 for e in chosen),
                     "uncited": _share(not e["cites"] for e in chosen),
                     "best_cited": _share(e["best_cited"] for e in chosen),
                     "gold": _share(e["gold"] for e in chosen)}
    only_true = [e for e in entries if e["cell"] == "true_only"]
    out["true_only"]["reasons"] = {reason: {"n": sum(e["gate"] == reason for e in only_true),
                                            "lenient_kept": sum(e["gate"] == reason and e["lenient"] == "kept" for e in only_true)}
                                   for reason in DELETIONS}
    only_gate = [e for e in entries if e["cell"] == "gate_only"]
    out["gate_only"]["strict"] = dict(collections.Counter(e["strict"] for e in only_gate))
    return out


def groups(entries):
    """{scope: units}: each set, the prose sets together, QAMPARI."""
    out = {}
    for dataset in posthoc.PROSE_SETS:
        out[dataset] = [e for e in entries if e["set"] == dataset]
    out[PROSE] = [e for e in entries if e["set"] in posthoc.PROSE_SETS]
    out["qampari"] = [e for e in entries if e["set"] == "qampari"]
    return out


# ------------------------------------------------------------------ report

def report(args, cfg):
    hedge, gap, run, templates = cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg), cfg["posthoc"]["run"], cfg["targets"]
    split = args.split or nltk_splitter()
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    if not mc_folders:
        print("还没有 MiniCheck 的判定（<trust 根目录>/minicheck_cache/）。", file=sys.stderr)
        return 1
    minicheck = TrueVerdicts(mc_folders)
    found, partial = verifier_sweep.start_items(cfg, args.trust, args.eval_labels)
    problems, entries, checks = [], {}, {}
    for start, gate, _ in verifier_sweep.trainings(cfg):
        path = posthoc.first_existing(args.labels, start, run, "outputs.jsonl")
        if path is None:
            problems.append(f"{' '.join(args.labels)} 下没有 {start}/{run}/outputs.jsonl")
            continue
        records = read_records(path)
        entries[start], check = [], collections.Counter()
        for dataset in posthoc.DATASETS:
            scores = verifier_sweep.read_scores(args.scores_dir, VERIFIER, start, dataset)
            gate_file = posthoc.first_existing(args.trust, gate, run, f"{dataset}.json")
            if scores is None or gate_file is None:
                problems.append(f"{start}/{dataset}：没有 TRUE 的分数或闸门的行（{gate}）")
                continue
            gate_items = {item["eval_id"]: item for item in posthoc._json(gate_file)["data"]}
            for q in partial[dataset]:
                item, plain = found[start][dataset][q]
                record = records.get(q)
                if record is None or record["output"] != item["output"]:
                    problems.append(f"{start}/{q}：第 16 步没有这题的记录，或标的回答和生成文件里的不一样")
                    continue
                check["records"] += 1
                if not relabels_unchanged(record):
                    problems.append(f"{start}/{q}：不改判定重新定类，标签和记录里的不一样")
                    continue
                kept, counts = posthoc.verify(record, marks=False)
                if q not in gate_items or gate_items[q]["output"] != posthoc.verified_text(record, kept, counts, templates):
                    problems.append(f"{start}/{q}：{gate} 的文本和这里重算的不一样")
                    continue
                model_refused, filter_refused = record["behaviour"] == "refuse", args.refusal(plain["output"])
                if model_refused or filter_refused:
                    check["refused_both" if model_refused and filter_refused else "refusal_disagrees"] += 1
                    continue
                check["answers"] += 1
                try:
                    entries[start] += answer_units(item, dataset, record, scores.get(q, []), args.threshold, split, gap, hedge, minicheck)
                except ValueError as error:
                    problems.append(f"{start}/{dataset}：{error}")
        checks[start] = dict(check)
    unjudged = sum(e["minicheck"] is None for found_units in entries.values() for e in found_units)
    if unjudged:
        problems.append(f"{unjudged} 句没有 MiniCheck 的判定")
    if problems:
        print("不能出表：" + "；".join(dict.fromkeys(problems[:20])) + (f"（共 {len(problems)} 处）" if len(problems) > 20 else ""),
              file=sys.stderr)
        return 1
    out = {"threshold": args.threshold, "questions": {d: len(partial[d]) for d in posthoc.DATASETS}, "checks": checks,
           "starts": {start: {scope: summarize(units) for scope, units in groups(found_units).items()}
                      for start, found_units in entries.items()}}
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    posthoc._save(os.path.join(args.out_dir, "units.jsonl"),
                  "".join(json.dumps({"start": start, **e}, ensure_ascii=False) + "\n" for start, found_units in entries.items() for e in found_units))
    print("\n".join(lines))
    return 0


def _pct(entry):
    return "—" if entry["share"] is None else f"{entry['share']:.1f}%（{entry['n']}）"


def _of(part, whole):
    return f"{part}（{100 * part / whole:.1f}%）" if whole else str(part)


SCOPE_NAMES = {"asqa": "ASQA", "eli5": "ELI5", "expertqa": "ExpertQA", PROSE: PROSE, "qampari": "QAMPARI"}


def report_lines(out):
    lines = ["# 闸门和 TRUE 逐句过滤在哪里不一致（scripts/evaluation/gate_vs_filter.py 生成，不要手改）", "",
             f"部分证据 {sum(out['questions'].values())} 题里两边都作答的回答。TRUE 过滤的阈值 {out['threshold']:.2f}；闸门是只删、"
             "不加标记的变体。单位是 TRUE 过滤和判官读的句子（QAMPARI 是项），比例都按单位合计，不按题平均。只描述，不判（计划 11-10、11-11 的 d）。", "",
             "核对（不过就不出表）：不改判定重新定类和记录一致；闸门那一行的文本和这里重算的一致。", "",
             "| 训练 | 部分证据题 | 两边都作答 | 两边都拒（模型自己拒） | 拒答读法不一致 |", "|---|---|---|---|---|"]
    for start, check in out["checks"].items():
        lines.append(f"| {start} | {check.get('records', 0)} | {check.get('answers', 0)} | {check.get('refused_both', 0)} | "
                     f"{check.get('refusal_disagrees', 0)} |")
    lines += ["", "## 四格", "", "| 训练 | 范围 | 单位 | " + " | ".join(CELL_NAMES[c] for c in CELLS[:4]) +
              " | 闸门改写：TRUE 留 / 删 | 对不上 | 对齐：整句对上 / 不到一半 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for start, scopes in out["starts"].items():
        for scope, s in scopes.items():
            n, cells = s["units"], s["cells"]
            lines.append(f"| {start} | {SCOPE_NAMES[scope]} | {n} | " + " | ".join(_of(cells[c], n) for c in CELLS[:4]) +
                         f" | {s['rewritten_true_kept']} / {cells['rewritten'] - s['rewritten_true_kept']} | {cells['unaligned']} | "
                         f"{_of(s['alignment']['whole'], n)} / {s['alignment']['under_half']} |")
    lines += ["", "## 各格的 MiniCheck 有据比例、引用和标准答案", "",
              "MiniCheck 照无据率的读法判（所引文档，最多前 3 篇；没有引用算无据）。“TRUE 最高分在所引文档里”只数有引用的单位"
              "（11-11 用户定，看结果以前加）。标准答案照 em5 的读法，只 QAMPARI 有。", "",
              "| 训练 | 范围 | 格 | MiniCheck 有据（单位数） | 没有引用 | TRUE 最高分那篇在所引文档里 | 标准答案里 |", "|---|---|---|---|---|---|---|"]
    for start, scopes in out["starts"].items():
        for scope, s in scopes.items():
            for cell in ("both", "gate_only", "true_only", "neither"):
                c = s[cell]
                lines.append(f"| {start} | {SCOPE_NAMES[scope]} | {CELL_NAMES[cell]} | {_pct(c['minicheck_supported'])} | "
                             f"{_pct(c['uncited'])} | {_pct(c['best_cited'])} | {_pct(c['gold'])} |")
    lines += ["", "## 只 TRUE 留：闸门删它的原因", "",
              "“宽松读法下原样留下”：裁决过的逐篇判定全部当支持，重新定类后闸门原样留下这句，即只因为裁决才删。", "",
              "| 训练 | 范围 | 单位 | " + " | ".join(FATE_NAMES[r] for r in DELETIONS) + " | 判无据里宽松读法下原样留下 | 其余原因里宽松读法下原样留下 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for start, scopes in out["starts"].items():
        for scope, s in scopes.items():
            reasons, n = s["true_only"]["reasons"], s["true_only"]["n"]
            others = sum(reasons[r]["lenient_kept"] for r in DELETIONS if r != "deleted_unsupported")
            lines.append(f"| {start} | {SCOPE_NAMES[scope]} | {n} | " + " | ".join(_of(reasons[r]["n"], n) for r in DELETIONS) +
                         f" | {_of(reasons['deleted_unsupported']['lenient_kept'], reasons['deleted_unsupported']['n'])} | {others} |")
    lines += ["", "## 只闸门留：是否只靠裁决才留下", "",
              "strict：裁决过的逐篇判定全部当不支持（c 的变体），重新定类后闸门对这句怎么做。不再原样留下的，就是只靠裁决才留下的。", "",
              "| 训练 | 范围 | 单位 | " + " | ".join(FATE_NAMES[f] for f in ("kept", "rewritten", "deleted_unsupported", "deleted_background", "unverified", "refused")) + " |",
              "|---|---|---|---|---|---|---|---|---|"]
    for start, scopes in out["starts"].items():
        for scope, s in scopes.items():
            strict, n = s["gate_only"]["strict"], s["gate_only"]["n"]
            lines.append(f"| {start} | {SCOPE_NAMES[scope]} | {n} | " +
                         " | ".join(_of(strict.get(f, 0), n) for f in ("kept", "rewritten", "deleted_unsupported", "deleted_background", "unverified", "refused")) + " |")
    lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are generated and scored, and the judges' caches")
    parser.add_argument("--labels", nargs="+", default=["outputs_label_models"], help="where step 16's rows are")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--scores-dir", default=verifier_sweep.OUT_DIR, help="verifier_sweep.py's output (scores/true/)")
    parser.add_argument("--threshold", type=float, default=0.5, help="TRUE's threshold (step 2's default decision point)")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    args.refusal = posthoc.refusal_reader(cfg)
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
