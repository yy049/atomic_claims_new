"""Refusal contrasts in the training targets (plan 11-19, 11-24 extra b): how often our targets (the evidence rule) and
the dataset's positive responses (align) refuse on records whose documents support no reference claim, and how often
the same question, shipped with different documents, is answered with some and refused with others.

    python3 scripts/train/refusal_contrast.py report [outputs_label_full]   # no models: <out dir>/report.json, report.md

The records are the training split of the export the models were trained on, rebuilt with export_training's own
split (`is_test`) and settling (`settled`, rule evidence); the records the export left out are read from its
export_stats.json, and the rebuilt behaviours must equal the counts that file holds, or nothing is written. A record
has support when some reference claim of its labels is supported by a document (labels 1, 2, 4: the fact gate's
reading, the same for both rules). Shown only: a description of the targets, not a test.

Table one is the 11-19 statistic. Table two asks, per question with more than one set of documents, whether the
answer / refuse decision changes with the documents, and, where some of its records have support and some none,
whether the target refuses every unsupported record and answers some supported one. Our decisions are made by the
same gates that define support, so our side of that last column is partly by construction; align's is not.

Table three (plan 11-25) counts what the check after writing did to our targets, step by step as the method
section describes it: sentences the model worded that gave way to their facts (`replaced.unsupported`), sentences
whose citations the check changed (`replaced.recited`), the verdicts on the facts written in their own words and the
levels that followed (targets.verdict, targets.when_check_fails), and the records whose answer / partial / refuse
decision differs from what the same target would be with the check ignored (when_check_fails: keep). These are the
same counts targets.summarize keeps in targets_stats.json, on the training split.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.label import read_records  # noqa: E402
from atomic.targets import VERDICTS, is_fact, verdict  # noqa: E402
from scripts.train.export_training import is_test, settled  # noqa: E402

OUT_DIR = "outputs_refusal_contrast"
SUPPORTED = ("1", "2", "4")
DATASETS = ("asqa", "eli5", "qampari")
SIDES = ("ours", "dataset")                 # the evidence rule's targets, the dataset's positive responses (align)


def train_rows(targets, left_out, fraction, cfg_targets):
    """[{id, dataset, question, key, ours, dataset}] of the training split: `ours` / `dataset` say whether each side
    refuses."""
    rows = []
    for target in targets:
        if target["id"] in left_out or is_test(target["question"], fraction):
            continue
        target.setdefault("readings", [])
        record = settled(target, "evidence", cfg_targets)
        unchecked = settled(target, "evidence", {**cfg_targets, "when_check_fails": "keep"})["behaviour"]
        behaviour = record["behaviour"]
        rows.append({"id": target["id"], "dataset": target["dataset"], "question": normalize(target["question"]),
                     "key": target["evidence_key"], "behaviour": behaviour, "ours": behaviour == "refuse",
                     "dataset_refuses": bool(target["chosen_refuses"]), "record": record, "unchecked": unchecked})
    return rows


def support_by_key(records):
    """evidence key -> whether some reference claim is supported by a document."""
    return {r["evidence_key"]: any(c["label"] in SUPPORTED for c in r["claims"]) for r in records}


def _share(part, whole):
    return 100 * part / whole if whole else None


def _refusals(rows):
    return {"ours": _share(sum(r["ours"] for r in rows), len(rows)),
            "dataset": _share(sum(r["dataset_refuses"] for r in rows), len(rows))}


def no_support_table(rows, support):
    """{scope: {records, unsupported, unsupported_share, refuse_unsupported, refuse_rest, refuse_all}} per set and in all."""
    out = {}
    for scope in DATASETS + ("all",):
        mine = [r for r in rows if scope == "all" or r["dataset"] == scope]
        none = [r for r in mine if not support[r["key"]]]
        rest = [r for r in mine if support[r["key"]]]
        out[scope] = {"records": len(mine), "unsupported": len(none), "unsupported_share": _share(len(none), len(mine)),
                      "refuse_unsupported": _refusals(none), "refuse_rest": _refusals(rest), "refuse_all": _refusals(mine)}
    return out


def contrast_table(rows, support):
    """{scope: counts and shares} of the questions with more than one set of documents."""
    by_question = collections.defaultdict(list)
    for r in rows:
        by_question[(r["dataset"], r["question"])].append(r)
    out = {}
    for scope in DATASETS + ("all",):
        c = collections.Counter()
        for (dataset, _), mine in by_question.items():
            if scope != "all" and dataset != scope:
                continue
            c["questions"] += 1
            if len({r["key"] for r in mine}) < 2:
                continue
            c["several"] += 1
            unsupported = [r for r in mine if not support[r["key"]]]
            supported = [r for r in mine if support[r["key"]]]
            for side, field in (("ours", "ours"), ("dataset", "dataset_refuses")):
                c[f"varies_{side}"] += len({r[field] for r in mine}) > 1
            if unsupported and supported:
                c["mixed"] += 1
                for side, field in (("ours", "ours"), ("dataset", "dataset_refuses")):
                    c[f"clean_{side}"] += all(r[field] for r in unsupported) and any(not r[field] for r in supported)
        out[scope] = {"questions": c["questions"], "several": c["several"], "mixed": c["mixed"],
                      "varies": {s: _share(c[f"varies_{s}"], c["several"]) for s in SIDES},
                      "clean": {s: _share(c[f"clean_{s}"], c["mixed"]) for s in SIDES}}
    return out


def check_table(rows):
    """{scope: counts} of what the check after writing did, per set and in all."""
    out = {}
    for scope in DATASETS + ("all",):
        mine = [r for r in rows if scope == "all" or r["dataset"] == scope]
        c = collections.Counter()
        for row in mine:
            record = row["record"]
            replaced = record.get("replaced") or {}
            by_pid = {fact["pid"]: fact for fact in record.get("pool", [])}
            c["model_sentences"] += sum(1 for x in record.get("sentences", []) if x.get("written_by") == "model" and not x.get("dropped"))
            for reason in ("unsupported", "recited"):
                c[reason] += replaced.get(reason, 0)
                c[f"records_{reason}"] += bool(replaced.get(reason))
            for sentence in record.get("sentences", []):
                if isinstance(sentence.get("check"), dict) and is_fact(sentence, by_pid):
                    level = "certain" if by_pid[sentence["facts"][0]]["level"] == "1" else "uncertain"
                    c[f"{level}.{verdict(sentence['check']) or 'unchecked'}"] += 1
            finals = [(fact["level"], fact.get("final", fact["level"])) for fact in by_pid.values()]
            c["made_uncertain"] += sum(1 for pair in finals if pair == ("1", "4"))
            c["left_out"] += sum(1 for _, final in finals if final is None)
            c["records_left_without_facts"] += bool(finals) and all(final is None for _, final in finals)
            if row["unchecked"] != row["behaviour"]:
                c[f"changed.{row['unchecked']}->{row['behaviour']}"] += 1
        out[scope] = {"records": len(mine), "model_sentences": c["model_sentences"],
                      "replaced": {k: c[k] for k in ("unsupported", "records_unsupported", "recited", "records_recited")},
                      "verdicts": {level: {v: c[f"{level}.{v}"] for v in VERDICTS} for level in ("certain", "uncertain")},
                      "made_uncertain": c["made_uncertain"], "left_out": c["left_out"],
                      "records_left_without_facts": c["records_left_without_facts"],
                      "changed": {k.split(".", 1)[1]: n for k, n in sorted(c.items()) if k.startswith("changed.")}}
    return out


def _num(value):
    return "—" if value is None else f"{value:.1f}%"


def report_lines(out):
    names = {"asqa": "ASQA", "eli5": "ELI5", "qampari": "QAMPARI", "all": "合计"}
    lines = ["# 训练目标里的拒答对照（补充项 b；scripts/train/refusal_contrast.py 生成，不要手改）", "",
             f"训练划分 {out['table_one']['all']['records']:,} 条记录（`{out['run']}`，按导出脚本的划分和规则重建，答 / 部分 / 拒和导出统计一致）。"
             "“有支持”= 至少一条标准陈述被某篇文档支持（标签 ①②④，事实关的口径）。只报：这是对训练目标的描述，不是检验。", "",
             "## 一、文档不支持任何标准陈述的记录", "",
             "| 集 | 记录 | 无支持的记录 | 在这些记录上拒答：evidence / align | 其余记录上拒答：evidence / align | 全部拒答：evidence / align |",
             "|---|---|---|---|---|---|"]
    for scope, t in out["table_one"].items():
        lines.append(f"| {names[scope]} | {t['records']:,} | {t['unsupported']:,}（{_num(t['unsupported_share'])}） | "
                     f"{_num(t['refuse_unsupported']['ours'])} / {_num(t['refuse_unsupported']['dataset'])} | "
                     f"{_num(t['refuse_rest']['ours'])} / {_num(t['refuse_rest']['dataset'])} | "
                     f"{_num(t['refuse_all']['ours'])} / {_num(t['refuse_all']['dataset'])} |")
    lines += ["", "## 二、同一道题配不同的文档", "",
              "| 集 | 题 | 配了不止一组文档的题 | 其中答拒随文档变化：evidence / align | 有的文档有支持、有的没有的题 | 其中没支持的全拒、有支持的有答：evidence / align |",
              "|---|---|---|---|---|---|"]
    for scope, t in out["table_two"].items():
        lines.append(f"| {names[scope]} | {t['questions']:,} | {t['several']:,} | {_num(t['varies']['ours'])} / {_num(t['varies']['dataset'])} | "
                     f"{t['mixed']:,} | {_num(t['clean']['ours'])} / {_num(t['clean']['dataset'])} |")
    lines += ["", "## 三、写后核对（evidence 的目标）", "",
              "| 集 | 记录 | 模型写的句子 | (1) 退回事实原文的句子（记录） | (2) 补引的句子（记录） | (3) 原文照写的确定事实：通过 / 部分不过 / 全部不过 / 没核 | 不确定事实：通过 / 部分不过 / 全部不过 / 没核 | 确定降为存疑 | 舍弃 | 事实全被舍弃的记录 | 答拒因核对改变 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for scope, t in out["table_three"].items():
        v, r = t["verdicts"], t["replaced"]
        changed = "，".join(f"{k} {n}" for k, n in t["changed"].items()) or "0"
        lines.append(f"| {names[scope]} | {t['records']:,} | {t['model_sentences']:,} | {r['unsupported']:,}（{r['records_unsupported']:,}） | "
                     f"{r['recited']:,}（{r['records_recited']:,}） | " + " / ".join(f"{v['certain'][k]:,}" for k in VERDICTS) + " | "
                     + " / ".join(f"{v['uncertain'][k]:,}" for k in VERDICTS) + f" | {t['made_uncertain']:,} | {t['left_out']:,} | "
                     f"{t['records_left_without_facts']:,} | {changed} |")
    lines += ["", "- 答拒只分拒答和非拒答（部分作答算作答）。",
              "- evidence 的答拒由定义“有支持”的同一套判定决定，所以最后一列 evidence 的数有一部分是构造出来的；align 的是数据集自己的。",
              "- 同一组文档（同一个 evidence_key）的几条记录只算一组文档。",
              "- 第三张表：(1)(2)(3) 是方法节写后核对的三步；“答拒因核对改变”比的是同一条目标不看核对结果（when_check_fails: keep）时的答拒。"]
    return lines


def report(args, cfg):
    with open(args.export_stats, encoding="utf-8") as f:
        stats = json.load(f)
    if stats.get("run") and os.path.normpath(stats["run"]) != os.path.normpath(args.run_dir):
        print(f"导出统计来自 {stats['run']}，不是 {args.run_dir}。", file=sys.stderr)
        return 1
    left_out = {i for ids in stats["left_out"].values() for i in ids}
    with open(os.path.join(args.run_dir, "targets.jsonl"), encoding="utf-8") as f:
        targets = [json.loads(line) for line in f if line.strip()]
    rows = train_rows(targets, left_out, stats["test_fraction"], cfg["targets"])
    counts = dict(collections.Counter(r["behaviour"] for r in rows))
    expected = stats["train"]["all"]["behaviour"]
    if len(rows) != stats["train"]["all"]["records"] or counts != expected:
        print(f"重建的训练划分和导出不一致，停下：{len(rows)} 条 {counts}，导出是 {stats['train']['all']['records']} 条 {expected}。", file=sys.stderr)
        return 1
    support = support_by_key(read_records(os.path.join(args.run_dir, "labels.jsonl")).values())
    absent = sorted({r["key"] for r in rows} - set(support))
    if absent:
        print(f"有 {len(absent)} 组文档没有标注，停下。", file=sys.stderr)
        return 1
    out = {"run": args.run_dir, "export_stats": args.export_stats, "table_one": no_support_table(rows, support),
           "table_two": contrast_table(rows, support), "table_three": check_table(rows)}
    lines = report_lines(out)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, text in (("report.json", json.dumps(out, indent=2, ensure_ascii=False)), ("report.md", "\n".join(lines) + "\n")):
        tmp = os.path.join(args.out_dir, name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, os.path.join(args.out_dir, name))
    print("\n".join(lines))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("run_dir", nargs="?", default="outputs_label_full", help="the run the export was made from")
    parser.add_argument("--export-stats", default=os.path.join("outputs_train", "evidence", "export_stats.json"))
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    return report(args, load_config(args.config, args.set))


if __name__ == "__main__":
    sys.exit(main())
