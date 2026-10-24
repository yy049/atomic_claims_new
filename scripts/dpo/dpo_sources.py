"""Step 18: how many records of Trust-Align's SFT set our SFT models have not seen, for DPO pairs.

    python scripts/dpo/dpo_sources.py --match outputs_full outputs_extra --out outputs_dpo/sources.json

Read-only, CPU only, a few minutes (stage 1's claims are read once per split). Our SFT models were
trained on the Align records, and on those they mostly repeat their targets (plan, section 32).
Trust-Align trained its SFT on the other set it published, SFT_Cited_Text (paths.evidence.sft), and
its DPO on Align. This takes the SFT_Cited_Text records the way stage 2 would take them
(`atomic.label.select_items`: every record, questions of the evaluation sets left out, a question
only when stage 1 has claims for it) and sorts each question by whether our models have seen it:

  trained     in our SFT training split (<data-root>/<version>/sft/train.jsonl)
  validation  in our validation split (.../test.jsonl), where step 14b picks checkpoints
  new         in neither

Per split of SFT_Cited_Text and dataset it reports the questions and records of each kind and how
many of those records have a refusal as the positive response (Trust-Align's own); the questions
stage 1 has no claims for are counted apart.

DPO would take from these records only the prompt (our SFT models answer it, and their wrong
answers are the rejected side) and the positive response (the align group's chosen side, and one
source of facts for the evidence group's target). `--compare` checks those two parts against the
Align records our SFT models were trained on, per dataset: the prompt as the model sees it with the
question and documents taken out (instruction and layout, `skeleton`), the documents, and what the
positive responses look like (refusal sentence, sentences, words, citations); and, as a rough check
of the refusals, whether a gold short answer occurs in the documents (ASQA's short answers, QAMPARI's
answer items; ELI5 has none). `--examples FILE` writes randomly drawn records of unseen questions
(and a few of the Align ones) to read.

`--draw N --draw-out FILE` draws N records of unseen questions per dataset (fixed `--seed`) for the
DPO pilot on them, one jsonl line each: id, dataset, question, whether the positive refuses and
`gold_in_docs`. `atomic.label --only FILE` labels just those, and `dpo_pairs.py report --records
FILE` reads `gold_in_docs` back. `--align-records FILE` writes the same line for every record of
Align's training part (our SFT training and validation splits both come from it): the --records
file of pairs on Align records. Use the --match and --any-split of the labelling run.
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.checks import contains_term, normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.data import DATASETS  # noqa: E402
from atomic.evidence import REFUSAL, citations, is_refusal, parse_prompt, plain_prompt, record_texts  # noqa: E402
from atomic.label import select_items  # noqa: E402
from atomic.segment import split_sentences  # noqa: E402
from scripts.evaluation.select_checkpoint import _jsonl, _write  # noqa: E402
from scripts.train.export_training import raw_records  # noqa: E402

KINDS = ("trained", "validation", "new")
KIND_NAMES = {"trained": "训练过的题", "validation": "验证集的题", "new": "没见过的题"}


def split_questions(path):
    """The normalised questions of one split of our SFT export."""
    return {normalize(line["question"]) for line in _jsonl(path)}


def kind_of(question, trained, validation):
    key = normalize(question)
    return "trained" if key in trained else "validation" if key in validation else "new"


def tally(items, missing, trained, validation):
    """Per dataset and all: for each kind of question, its questions, records, and records whose
    positive response is a refusal; and the questions stage 1 has no claims for."""
    found = collections.defaultdict(lambda: {kind: {"questions": set(), "records": 0, "positive_refuses": 0}
                                             for kind in KINDS})
    for item in items:
        key = normalize(item["question"])
        kind = kind_of(item["question"], trained, validation)
        for dataset in (item["dataset"], "all"):
            entry = found[dataset][kind]
            entry["questions"].add(key)
            entry["records"] += 1
            entry["positive_refuses"] += is_refusal(item["chosen"])
    figures = {dataset: {kind: {**entry, "questions": len(entry["questions"])} for kind, entry in kinds.items()}
               for dataset, kinds in found.items()}
    figures["no_stage1_claims"] = {"questions": len(missing),
                                   "records": sum(len(entry["records"]) for entry in missing)}
    return figures


def report(name, figures):
    print(f"\n===== {name} =====")
    print("  每格是 题 / 记录 / 正例是拒答的记录；三列依次是" + "、".join(KIND_NAMES[kind] for kind in KINDS))
    for dataset in [d for d in DATASETS if d in figures] + ["all"]:
        if dataset not in figures:
            continue
        cells = []
        for kind in KINDS:
            entry = figures[dataset][kind]
            refuses = entry["positive_refuses"]
            share = f"{refuses / entry['records']:.0%}" if entry["records"] else "—"
            cells.append(f"{entry['questions']:5} / {entry['records']:5} / {refuses:5}（{share}）")
        print(f"  {dataset:8} " + "  |  ".join(cells))
    missing = figures["no_stage1_claims"]
    print(f"  第一阶段没有可用陈述（不能标）：{missing['questions']} 题、{missing['records']} 条记录")


def skeleton(prompt):
    """The prompt as the model sees it (`plain_prompt`, the user message of the SFT export) with
    the question and each document's title and text replaced by a placeholder: what is left is
    the instruction and the layout."""
    text = plain_prompt(prompt)
    _, question, docs = parse_prompt(prompt)
    pieces = [(question, "{question}")] + [piece for doc in docs
                                           for piece in ((doc.title, "{title}"), (doc.text, "{text}"))]
    kept, at = [], 0
    for piece, name in pieces:
        found = text.find(piece, at) if piece else -1
        if found >= 0:
            kept.append(text[at:found] + name)
            at = found + len(piece)
    return "".join(kept) + text[at:]


def gold_in_docs(item):
    """Does a gold short answer occur in the record's documents: ASQA's short answers of its
    sub-questions, QAMPARI's answer items (of the claims kept, labeling.max_claims); None where
    there is nothing to look for (ELI5)."""
    if item["dataset"] == "asqa":
        return any(item["reference_in_docs"]) if item["reference_in_docs"] else None
    answers = [claim["answer"] for claim in item["claims"] if claim.get("answer")]
    if item["dataset"] != "qampari" or not answers:
        return None
    text = " ".join(f"{doc.title} {doc.text}" for doc in item["docs"])
    return any(contains_term(text, answer) for answer in answers)


def _mean(values):
    return round(sum(values) / len(values), 2) if values else None


def profile(items, prompts):
    """Per dataset and all: the layouts of the prompts (skeleton -> records), the documents, the
    positive responses, and the positive's refusal against `gold_in_docs`."""
    groups = collections.defaultdict(list)
    for item in items:
        for dataset in (item["dataset"], "all"):
            groups[dataset].append(item)
    found = {}
    for dataset, group in groups.items():
        answered = [item for item in group if not is_refusal(item["chosen"])]
        refusals = [item["chosen"].strip() for item in group if is_refusal(item["chosen"])]
        sentences = [sentence for item in answered for sentence in split_sentences(item["chosen"])]
        check = collections.Counter()
        for item in group:
            gold = gold_in_docs(item)
            side = "refuses" if is_refusal(item["chosen"]) else "answers"
            check[f"{side}/{'unknown' if gold is None else 'in_docs' if gold else 'not_in_docs'}"] += 1
        found[dataset] = {
            "records": len(group),
            "skeletons": collections.Counter(skeleton(prompts[item["id"]]) for item in group).most_common(),
            "words_per_doc": _mean([len(doc.text.split()) for item in group for doc in item["docs"]]),
            "refusals": len(refusals),
            "refusals_not_verbatim": sum(text != REFUSAL for text in refusals),
            "answers": len(answered),
            "sentences_per_answer": _mean([len(split_sentences(item["chosen"])) for item in answered]),
            "words_per_answer": _mean([len(item["chosen"].split()) for item in answered]),
            "docs_cited_per_answer": _mean([len(citations(item["chosen"])) for item in answered]),
            "sentences": len(sentences),
            "sentences_uncited": sum(not citations(sentence) for sentence in sentences),
            "sentences_over_three_docs": sum(len(citations(sentence)) > 3 for sentence in sentences),
            "answers_citing_missing_docs": sum(any(not 1 <= n <= len(item["docs"]) for n in citations(item["chosen"]))
                                               for item in answered),
            "refusal_vs_gold_in_docs": dict(check),
        }
    return found


def _share(part, whole):
    return f"{part}（{part / whole:.0%}）" if whole else str(part)


def report_profiles(profiles):
    """The groups side by side, per dataset; every layout printed once, named A, B, ..."""
    names = list(profiles)
    layouts = collections.Counter()
    for figures in profiles.values():
        layouts.update(dict(figures["all"]["skeletons"]))
    letter = {text: chr(ord("A") + n) if n < 26 else f"#{n}" for n, (text, _) in enumerate(layouts.most_common())}
    print(f"\n===== 提示词和正例：{'  对  '.join(names)} =====")
    print(f"  提示词的版式（模型看到的用户消息，问题和文档换成占位符）：共 {len(layouts)} 种")
    for text, count in layouts.most_common(4):
        print(f"\n  --- 版式 {letter[text]}（{count} 条记录）---\n    " + text.replace("\n", "\n    "))
    rows = [
        ("记录", lambda f: str(f["records"])),
        ("版式", lambda f: " ".join(f"{letter[t]} {n / f['records']:.0%}" for t, n in f["skeletons"][:3])
         + (f" 另 {len(f['skeletons']) - 3} 种" if len(f["skeletons"]) > 3 else "")),
        ("每篇文档词数", lambda f: str(f["words_per_doc"])),
        ("正例拒答", lambda f: _share(f["refusals"], f["records"])),
        ("拒答句和原句不同", lambda f: str(f["refusals_not_verbatim"])),
        ("作答：句 / 词 / 引用文档", lambda f: f"{f['sentences_per_answer']} / {f['words_per_answer']} / "
                                        f"{f['docs_cited_per_answer']}"),
        ("没有引用的句子", lambda f: _share(f["sentences_uncited"], f["sentences"])),
        ("引用超过 3 篇的句子", lambda f: _share(f["sentences_over_three_docs"], f["sentences"])),
        ("引用了不存在的文档", lambda f: str(f["answers_citing_missing_docs"])),
    ]
    cells = (("refuses", "in_docs"), ("refuses", "not_in_docs"), ("answers", "in_docs"), ("answers", "not_in_docs"))
    for dataset in [d for d in DATASETS if all(d in figures for figures in profiles.values())] + ["all"]:
        print(f"\n  [{dataset}]  " + "  |  ".join(names))
        for label, cell in rows:
            print(f"    {label}：" + "  |  ".join(cell(figures[dataset]) for figures in profiles.values()))
        if dataset in ("asqa", "qampari"):
            print("    拒答且文档里有标准答案 / 拒答且没有 / 作答且有 / 作答且没有（无从查）：" + "  |  ".join(
                " / ".join(str(figures[dataset]["refusal_vs_gold_in_docs"].get(f"{side}/{gold}", 0))
                           for side, gold in cells)
                + f"（{sum(n for key, n in figures[dataset]['refusal_vs_gold_in_docs'].items() if key.endswith('unknown'))}）"
                for figures in profiles.values()))


def write_examples(path, groups, draws, seed=0):
    """`draws[name]`: how many records to draw per dataset and positive (answer / refusal) from
    each group, at random with a fixed seed; written out as text to read."""
    rng = random.Random(seed)
    lines = []
    for name, items in groups.items():
        for dataset in DATASETS:
            for refuses in (False, True):
                pool = [item for item in items if item["dataset"] == dataset and is_refusal(item["chosen"]) == refuses]
                for item in rng.sample(pool, min(draws[name], len(pool))):
                    answers = [claim["answer"] for claim in item["claims"] if claim.get("answer")]
                    lines += [f"===== {name} | {dataset} | {'正例拒答' if refuses else '正例作答'} | {item['id']} =====",
                              f"问题：{item['question']}"]
                    lines += [f"文档[{doc.idx}] {doc.title}\n    {doc.text[:400]}{' ...' if len(doc.text) > 400 else ''}"
                              for doc in item["docs"]]
                    if answers:
                        lines.append(f"标准答案（前 {min(len(answers), 15)} 个）：{'; '.join(answers[:15])}")
                    elif item["reference_points"]:
                        lines.append("子问题（短答案在不在文档里）：" + "; ".join(
                            f"{point} -> {'在' if hit else '不在'}"
                            for point, hit in zip(item["reference_points"], item["reference_in_docs"])))
                    lines += [f"标准答案在文档里：{ {True: '是', False: '否', None: '无从查'}[gold_in_docs(item)] }",
                              f"正例：{item['chosen']}", ""]
    _write(path, "\n".join(lines) + "\n")


def draw(items, per_dataset, seed):
    """`per_dataset` records of each dataset at random (all of a smaller one), in the order of
    their ids within a dataset."""
    rng = random.Random(seed)
    drawn = []
    for dataset in DATASETS:
        pool = sorted((item for item in items if item["dataset"] == dataset), key=lambda item: item["id"])
        drawn += sorted(rng.sample(pool, min(per_dataset, len(pool))), key=lambda item: item["id"])
    return [record_line(item) for item in drawn]


def record_line(item):
    """A record as --draw-out and --align-records write it."""
    return {"id": item["id"], "dataset": item["dataset"], "question": item["question"],
            "positive_refuses": is_refusal(item["chosen"]), "gold_in_docs": gold_in_docs(item)}


def write_lines(path, lines):
    """Write record lines as jsonl, with a count per dataset of the positive's refusal against gold_in_docs."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _write(path, "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    tally = collections.Counter((line["dataset"], line["positive_refuses"], line["gold_in_docs"]) for line in lines)
    for dataset in DATASETS:
        mine = {key[1:]: n for key, n in tally.items() if key[0] == dataset}
        if mine:
            print(f"  {dataset:8} {sum(mine.values())} 条；正例拒答 {sum(n for (r, _), n in mine.items() if r)} 条；"
                  f"拒答且文档里有标准答案 {mine.get((True, True), 0)}、拒答且没有 {mine.get((True, False), 0)}、"
                  f"作答且有 {mine.get((False, True), 0)}、作答且没有 {mine.get((False, False), 0)}；"
                  f"查不了 {sum(n for (_, g), n in mine.items() if g is None)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--match", nargs="+", default=["outputs_full", "outputs_extra"], metavar="DIR",
                        help="stage 1's output roots, as the full labelling run used them")
    parser.add_argument("--data-root", default="outputs_train", help="where <version>/sft/{train,test}.jsonl are")
    parser.add_argument("--version", default="evidence", help="whose split (every version shares it)")
    parser.add_argument("--splits", nargs="+", default=["train", "test"], help="splits of SFT_Cited_Text")
    parser.add_argument("--any-split", action="store_true",
                        help="stage-1 claims of any split, as atomic.label --any-split (the full labelling run)")
    parser.add_argument("--out", help="also write the figures here as JSON")
    parser.add_argument("--compare", action="store_true",
                        help="also put the prompts and positives of the unseen records against the Align "
                             "records our SFT models were trained on")
    parser.add_argument("--examples", metavar="FILE",
                        help="write randomly drawn unseen records (and some Align ones) here to read")
    parser.add_argument("--draw", type=int, metavar="N", help="draw N unseen records per dataset for the DPO pilot")
    parser.add_argument("--draw-out", metavar="FILE", help="where --draw writes them (jsonl)")
    parser.add_argument("--seed", type=int, default=0, help="seed of --draw")
    parser.add_argument("--align-records", metavar="FILE",
                        help="write every record of Align's training part with its gold_in_docs (jsonl)")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    if bool(args.draw) != bool(args.draw_out):
        parser.error("--draw 和 --draw-out 要一起给")
    if args.draw_out and os.path.exists(args.draw_out):
        print(f"{args.draw_out} 已经存在：抽样一旦用来标注就不能换，要重抽先删掉它或换个文件名。", file=sys.stderr)
        return 1

    cfg = load_config(args.config, args.set)
    export = os.path.join(args.data_root, args.version, "sft")
    trained = split_questions(os.path.join(export, "train.jsonl"))
    validation = split_questions(os.path.join(export, "test.jsonl"))
    print(f"我们的划分（{export}）：训练 {len(trained)} 题，验证 {len(validation)} 题")
    found, unseen = {}, []
    for split in args.splits:
        items, missing = select_items(cfg, _selection("sft", split, args.match, args.any_split))
        found[f"sft/{split}"] = tally(items, missing, trained, validation)
        unseen += [item for item in items if kind_of(item["question"], trained, validation) == "new"]
    for name, figures in found.items():
        report(name, figures)
    result = {"match": args.match, "any_split": args.any_split, "split_of": export, "sources": found}
    if args.compare or args.examples or args.align_records:
        align, _ = select_items(cfg, _selection("align", "train", args.match, args.any_split))
    if args.compare or args.examples:
        groups = {"Align（我们训练过的记录）": [item for item in align
                                       if kind_of(item["question"], trained, validation) == "trained"],
                  "SFT_Cited_Text（没见过的题）": unseen}
        if args.compare:
            prompts = {record_id: record_texts(record)[0] for record_id, record in raw_records(
                cfg["paths"]["evidence"], [item["id"] for group in groups.values() for item in group]).items()}
            profiles = {name: profile(group, prompts) for name, group in groups.items()}
            report_profiles(profiles)
            result["compare"] = profiles
        if args.examples:
            os.makedirs(os.path.dirname(args.examples) or ".", exist_ok=True)
            write_examples(args.examples, groups, dict(zip(groups, (2, 4))))
            print(f"\n抽出的记录 -> {args.examples}")
    if args.draw:
        drawn = draw(unseen, args.draw, args.seed)
        print(f"\n抽出 {len(drawn)} 条没见过的题的记录（种子 {args.seed}）-> {args.draw_out}")
        write_lines(args.draw_out, drawn)
        result["draw"] = {"per_dataset": args.draw, "seed": args.seed, "file": args.draw_out, "records": len(drawn)}
    if args.align_records:
        print(f"\nAlign 训练部分的 {len(align)} 条记录 -> {args.align_records}")
        write_lines(args.align_records, [record_line(item) for item in align])
        result["align_records"] = {"file": args.align_records, "records": len(align)}
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        _write(args.out, json.dumps(result, indent=2, ensure_ascii=False))
        print(f"\n详细结果 -> {args.out}")
    return 0


def _selection(source, split, match, any_split=False):
    """select_items' arguments for every record of every question stage 1 has claims for."""
    return argparse.Namespace(eval=False, source=source, split=split, keep_eval_overlap=False,
                              match=match, any_split=any_split, per_dataset=0, all_records=True)


if __name__ == "__main__":
    sys.exit(main())
