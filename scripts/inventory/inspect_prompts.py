"""Second inventory: what is inside the prompt-style training sets and the evaluation files.

    python scripts/inventory/inspect_prompts.py --match outputs_full > inventory2.txt 2>&1

Read-only, CPU only. The training sets (paths.evidence.align / .sft) keep the question
and the retrieved documents only inside an ALCE prompt, so this script parses the
prompts and reports, per split: how many parse, how many documents each has, how often
the positive response is a refusal, and how many questions we already decomposed in
the first stage (and from which split of which dataset). For the Trust-Score files it
reports how many questions are answerable from the top-5 documents.
"""
import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.config import load_config  # noqa: E402
from atomic.evidence import citations, is_refusal, iter_eval_samples, iter_prompt_samples  # noqa: E402
from atomic.segment import split_sentences  # noqa: E402


def load_ours(root):
    """normalised question -> [(dataset, split, sample id), ...] for everything decomposed so far."""
    ours = collections.defaultdict(list)
    for dataset in ("asqa", "qampari", "eli5"):
        path = os.path.join(root, dataset, "claims.jsonl")
        if not os.path.exists(path):
            print(f"（没有 {path}，跳过 {dataset}）")
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line)
                ours[normalize(sample["question"])].append(
                    (dataset, sample.get("split") or "-", sample["id"]))
    return ours


def pct(part, whole):
    return f"{part} ({100 * part / whole:.1f}%)" if whole else str(part)


def report_prompt_set(name, path, ours, eval_questions):
    print(f"\n{'=' * 100}\n{name}: {path}\n{'=' * 100}")
    if not os.path.isdir(path):
        print("  路径不存在")
        return {}
    questions_by_split = {}
    for split in ("train", "test"):
        samples = list(iter_prompt_samples(path, name, splits=(split,)))
        if not samples:
            print(f"\n  [{split}] 没有数据文件")
            continue
        parsed = [s for s in samples if not s.meta.get("parse_error")]
        failed = [s for s in samples if s.meta.get("parse_error")]
        print(f"\n  [{split}] 记录 {len(samples)}，解析成功 {pct(len(parsed), len(samples))}")
        for sample in failed[:2]:
            print(f"    解析失败：{sample.meta['parse_error']}")
            print("    提示词开头：" + repr(sample.meta["prompt"][:300]))
        if not parsed:
            continue

        doc_counts = collections.Counter(len(s.docs) for s in parsed)
        words = [len(d.text.split()) for s in parsed[:500] for d in s.docs]
        print(f"    每条提示词的文档数：{dict(sorted(doc_counts.items()))}；"
              f"文档平均 {sum(words) / len(words):.0f} 词")
        instructions = collections.Counter(s.instruction for s in parsed)
        print(f"    指令文本的不同版本数：{len(instructions)}")
        unique = {normalize(s.question) for s in parsed}
        questions_by_split[split] = unique
        print(f"    不同的问题数：{len(unique)}（平均每个问题 {len(parsed) / len(unique):.2f} 条记录）")

        refused = [s for s in parsed if s.chosen_refuses]
        answered = [s for s in parsed if not s.chosen_refuses]
        print(f"    正例回答是拒答的：{pct(len(refused), len(parsed))}")
        if answered:
            sentences = [len(split_sentences(s.chosen)) for s in answered]
            cited = [len(citations(s.chosen)) for s in answered]
            print(f"    非拒答的正例：平均 {sum(sentences) / len(sentences):.1f} 句，"
                  f"引用 {sum(cited) / len(cited):.1f} 篇不同文档，"
                  f"完全没有引用的 {pct(sum(1 for c in cited if c == 0), len(answered))}")
        with_negative = [s for s in parsed if s.rejected]
        if with_negative:
            neg_refused = sum(1 for s in with_negative if is_refusal(s.rejected))
            both = collections.Counter(
                ("拒答" if s.chosen_refuses else "回答", "拒答" if is_refusal(s.rejected) else "回答")
                for s in with_negative)
            print(f"    有负例的记录：{len(with_negative)}，其中负例是拒答的 {pct(neg_refused, len(with_negative))}")
            print(f"    （正例, 负例）组合：{dict(both)}")

        if ours:
            hits = collections.Counter()
            hit_splits = collections.defaultdict(collections.Counter)
            unmatched = []
            for question in unique:
                found = ours.get(question)
                if not found:
                    unmatched.append(question)
                    continue
                for dataset in {d for d, _, _ in found}:
                    hits[dataset] += 1
                    for _, their_split, _ in {(d, sp, "") for d, sp, _ in found if d == dataset}:
                        hit_splits[dataset][their_split] += 1
            print(f"    已在第一阶段拆过的问题：{pct(len(unique) - len(unmatched), len(unique))}")
            for dataset in ("asqa", "qampari", "eli5"):
                print(f"      {dataset:8} {hits[dataset]:6}  来自的数据划分：{dict(hit_splits[dataset])}")
            print(f"    没拆过的问题：{len(unmatched)}，例如：")
            for question in sorted(unmatched)[:6]:
                print(f"      · {question[:110]}")
        if eval_questions:
            for dataset, questions in eval_questions.items():
                overlap = len(unique & questions)
                if overlap:
                    print(f"    注意：有 {overlap} 个问题同时出现在评测集 {dataset} 里")
            if not any(unique & q for q in eval_questions.values()):
                print("    与四个评测集的问题没有重合")

        if split == "train":
            print(f"\n    指令全文（最常见的版本，{instructions.most_common(1)[0][1]} 条记录使用）：")
            print("      " + instructions.most_common(1)[0][0].replace("\n", "\n      "))
            for label, pool in (("回答的例子", answered), ("拒答的例子", refused)):
                if not pool:
                    continue
                sample = pool[0]
                print(f"\n    --- {label}（{sample.id}）---")
                print(f"    问题：{sample.question}")
                for doc in sample.docs:
                    print(f"    文档[{doc.idx}] 标题：{doc.title}\n      {doc.text[:260]}"
                          + (" ..." if len(doc.text) > 260 else ""))
                print(f"    正例：{sample.chosen}")
                if sample.rejected:
                    print(f"    负例：{sample.rejected}")
    return questions_by_split


def report_eval(path, top_k):
    print(f"\n{'=' * 100}\nTrust-Score 评测集: {path}\n{'=' * 100}")
    questions = {}
    for file in sorted(glob.glob(os.path.join(path, "*_eval_*.json"))):
        samples = list(iter_eval_samples(file, "trust_score", top_k=None))
        if not samples:
            continue
        name = samples[0].split
        questions[name] = {normalize(s.question) for s in samples}
        answerable = found_share = 0
        consistent = 0
        for sample in samples:
            flags = sample.meta["answers_found"][:top_k]
            n_answers = len(sample.answers)
            consistent += all(len(f) == n_answers for f in sample.meta["answers_found"])
            covered = {i for f in flags for i, hit in enumerate(f) if hit}
            answerable += bool(covered)
            found_share += len(covered) / n_answers if n_answers else 0
        n = len(samples)
        print(f"\n  {os.path.basename(file)}：{n} 题，平均 {sum(len(s.docs) for s in samples) / n:.0f} 篇文档，"
              f"平均 {sum(len(s.answers) for s in samples) / n:.1f} 个标准答案")
        print(f"    前 {top_k} 篇文档里至少含一个标准答案的题：{pct(answerable, n)}；"
              f"平均含 {100 * found_share / n:.1f}% 的标准答案")
        print(f"    answers_found 与标准答案个数一致的题：{pct(consistent, n)}")
    return questions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--match", help="our outputs root, e.g. outputs_full")
    parser.add_argument("--top-k", type=int, default=5, help="documents a model sees (default 5)")
    for name in ("align", "sft", "trust-score"):
        parser.add_argument(f"--{name}", help=f"override paths.evidence.{name.replace('-', '_')}")
    args = parser.parse_args(argv)

    paths = dict(load_config()["paths"].get("evidence") or {})
    for name in ("align", "sft", "trust_score"):
        if getattr(args, name):
            paths[name] = getattr(args, name)

    ours = load_ours(args.match) if args.match else {}
    if ours:
        print(f"第一阶段已拆分的不同问题：{len(ours)}")
    eval_questions = report_eval(paths["trust_score"], args.top_k) if paths.get("trust_score") else {}
    seen = {}
    for name in ("align", "sft"):
        if paths.get(name):
            seen[name] = report_prompt_set(name, paths[name], ours, eval_questions)

    if seen.get("align") and seen.get("sft"):
        print(f"\n{'=' * 100}\n两份训练数据之间\n{'=' * 100}")
        for a in ("train", "test"):
            for b in ("train", "test"):
                if a in seen["sft"] and b in seen["align"]:
                    shared = len(seen["sft"][a] & seen["align"][b])
                    print(f"  sft/{a} 与 align/{b} 共有的问题：{pct(shared, len(seen['sft'][a]))}")
        for name in ("align", "sft"):
            if {"train", "test"} <= set(seen[name]):
                print(f"  {name} 的 train 与 test 共有的问题：{len(seen[name]['train'] & seen[name]['test'])}")
    return seen


if __name__ == "__main__":
    main()
