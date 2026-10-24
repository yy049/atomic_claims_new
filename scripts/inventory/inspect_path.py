"""Inventory of arbitrary data directories: files, record layout, and overlap with our outputs.

    python scripts/inventory/inspect_path.py /data/t_2014041/datasets/ALCE /data/t_2014041/datasets/Trust-Score \\
        --match outputs_full --models /data/t_2014041/models

Read-only, CPU only. For every data file (json / jsonl / parquet / arrow) it prints the
number of records, the first record with long values shortened, and how the fields are
filled. With --match it also reports how many records share an id or a question with
the samples we already decomposed (outputs_full/<dataset>/claims.jsonl), which tells us
whether existing atomic claims can be reused for that file.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.checks import normalize  # noqa: E402
from atomic.data import _EXTENSIONS, _HF_META, _read_file  # noqa: E402

QUESTION_KEYS = ("question", "ambiguous_question", "question_text", "query", "input", "title")
ID_KEYS = ("sample_id", "id", "qid", "q_id", "question_id", "_id")
TREE_LIMIT = 80          # files listed per path
FILE_LIMIT = 16          # data files opened per path
STATS_RECORDS = 200      # records used for the field statistics


def shorten(obj, text_limit=400):
    """Long strings keep their beginning and end: prompt templates put the instruction first
    and the question or documents last."""
    if isinstance(obj, str):
        if len(obj) <= text_limit:
            return obj
        return f"{obj[:300]} ...<共 {len(obj)} 字符>... {obj[-200:]}"
    if isinstance(obj, dict):
        return {key: shorten(value, text_limit) for key, value in list(obj.items())[:30]}
    if isinstance(obj, (list, tuple)):
        head = [shorten(value, text_limit) for value in obj[:2]]
        return head + ([f"... <{len(obj)} items>"] if len(obj) > 2 else [])
    return obj


def describe(value):
    if isinstance(value, dict):
        return "dict(" + ", ".join(list(value)[:8]) + (", ..." if len(value) > 8 else "") + ")"
    if isinstance(value, (list, tuple)):
        inner = describe(value[0]) if value else "empty"
        return f"list[{inner}]"
    return type(value).__name__


def load_ours(root):
    """dataset -> (base ids, normalised questions) of the samples already decomposed."""
    ours = {}
    for dataset in ("asqa", "qampari", "eli5"):
        path = os.path.join(root, dataset, "claims.jsonl")
        if not os.path.exists(path):
            continue
        ids, questions = set(), set()
        with open(path, encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line)
                ids.add(sample["id"].split("#")[0])
                questions.add(normalize(sample["question"]))
        ours[dataset] = (ids, questions)
        print(f"已拆分的 {dataset}: {len(ids)} 个问题 id，{len(questions)} 个不同的问题")
    return ours


def inspect_file(path, ours):
    count = 0
    first = None
    filled = collections.Counter()
    kinds = {}
    lengths = collections.defaultdict(list)
    by_id = collections.Counter()
    by_question = collections.Counter()
    found_id = found_question = None
    try:
        for record in _read_file(path, None):
            count += 1
            if first is None:
                first = record
                found_id = next((k for k in ID_KEYS if record.get(k) not in (None, "")), None)
                found_question = next((k for k in QUESTION_KEYS
                                       if isinstance(record.get(k), str) and record[k].strip()), None)
            if count <= STATS_RECORDS:
                for key, value in record.items():
                    kinds.setdefault(key, describe(value))
                    if value not in (None, "", [], {}):
                        filled[key] += 1
                    if isinstance(value, (list, tuple, str)):
                        lengths[key].append(len(value))
            for dataset, (ids, questions) in ours.items():
                if found_id and str(record.get(found_id)).split("#")[0] in ids:
                    by_id[dataset] += 1
                if found_question and normalize(str(record.get(found_question) or "")) in questions:
                    by_question[dataset] += 1
    except Exception as err:
        print(f"    读取失败：{err!r}")
        return
    print(f"    记录数：{count}")
    if first is None:
        return
    seen = min(count, STATS_RECORDS)
    print(f"    字段（前 {seen} 条的非空比例；列表/字符串给出平均长度）：")
    for key, kind in kinds.items():
        size = f"，平均长度 {sum(lengths[key]) / len(lengths[key]):.1f}" if lengths.get(key) else ""
        print(f"      {key:24} {kind:60.60} 非空 {filled[key] / seen:.0%}{size}")
    print("    第一条记录：")
    for line in json.dumps(shorten(first), indent=2, ensure_ascii=False, default=str).splitlines():
        print("      " + line)
    if ours:
        print(f"    与已拆分数据的重合（id 字段：{found_id}，问题字段：{found_question}）：")
        for dataset in ours:
            print(f"      {dataset:8} 按 id 匹配 {by_id[dataset]}，按问题文本匹配 {by_question[dataset]}")


def inspect_path(path, ours):
    print(f"\n{'=' * 100}\n{path}\n{'=' * 100}")
    if not os.path.exists(path):
        print("  路径不存在")
        return
    files = []
    if os.path.isfile(path):
        files = [path]
    else:
        for root, dirs, names in os.walk(path):
            dirs.sort()
            for name in sorted(names):
                files.append(os.path.join(root, name))
    print(f"  文件（共 {len(files)} 个）：")
    for file in files[:TREE_LIMIT]:
        shown = os.path.relpath(file, path) if os.path.isdir(path) else os.path.basename(file)
        print(f"    {os.path.getsize(file):>15,}  {shown}")
    if len(files) > TREE_LIMIT:
        print(f"    ... 其余 {len(files) - TREE_LIMIT} 个未列出")
    data_files = [f for f in files if f.lower().endswith(_EXTENSIONS)
                  and os.path.basename(f) not in _HF_META and not os.path.basename(f).startswith(".")]
    for file in data_files[:FILE_LIMIT]:
        shown = os.path.relpath(file, path) if os.path.isdir(path) else os.path.basename(file)
        print(f"\n  --- {shown} ---")
        inspect_file(file, ours)
    if len(data_files) > FILE_LIMIT:
        print(f"\n  ... 其余 {len(data_files) - FILE_LIMIT} 个数据文件未展开")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="directories or files to inspect")
    parser.add_argument("--match", help="our outputs root (e.g. outputs_full) to compare ids and questions with")
    parser.add_argument("--models", help="a directory whose entries are listed (available models)")
    args = parser.parse_args(argv)

    ours = load_ours(args.match) if args.match else {}
    for path in args.paths:
        inspect_path(path, ours)
    if args.models:
        print(f"\n{'=' * 100}\n模型目录 {args.models}\n{'=' * 100}")
        if os.path.isdir(args.models):
            for name in sorted(os.listdir(args.models)):
                print("  " + name)
        else:
            print("  路径不存在")


if __name__ == "__main__":
    main()
