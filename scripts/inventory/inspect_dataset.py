"""Print what a dataset directory contains and how the loader reads it.

Usage (run on the cluster, read-only):
    python scripts/inventory/inspect_dataset.py asqa /data/t_2014041/datasets/asqa_dataset
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.data import DATASETS, iter_records, iter_samples  # noqa: E402
from atomic.segment import split_sentences  # noqa: E402


def shorten(obj, depth=0):
    if isinstance(obj, str):
        return obj if len(obj) <= 120 else obj[:120] + f"... <{len(obj)} chars>"
    if isinstance(obj, dict):
        return {k: shorten(v, depth + 1) for k, v in list(obj.items())[:20]}
    if isinstance(obj, list):
        head = [shorten(v, depth + 1) for v in obj[:2]]
        return head + ([f"... <{len(obj)} items>"] if len(obj) > 2 else [])
    return obj


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in DATASETS:
        sys.exit(__doc__)
    dataset, path = sys.argv[1], sys.argv[2]
    print("== files ==")
    for root, _, names in os.walk(path):
        for name in sorted(names):
            full = os.path.join(root, name)
            print(f"{os.path.getsize(full):>14,}  {os.path.relpath(full, path)}")
    cfg = load_config()["datasets"][dataset]
    print("\n== first raw record ==")
    for record in iter_records(path, cfg.get("files") or "*", cfg.get("split")):
        print(json.dumps(shorten(record), indent=2, ensure_ascii=False, default=str))
        break
    terminators = cfg.get("sentence_terminators") or ".!?"
    print("\n== loader result ==")
    count = units = 0
    for sample in iter_samples(dataset, path, cfg):
        if count == 0:
            print("first sample:", json.dumps(shorten(sample.__dict__), indent=2, ensure_ascii=False))
            if sample.answer:
                print("sentences:", json.dumps(split_sentences(sample.answer, terminators)[:5], indent=2))
        count += 1
        units += (len(sample.answers) if dataset == "qampari"
                  else len(split_sentences(sample.answer, terminators)))
    print(f"\nsamples: {count:,}   units (LLM decomposition calls, before repairs): {units:,}")


if __name__ == "__main__":
    main()
