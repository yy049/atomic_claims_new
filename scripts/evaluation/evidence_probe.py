"""Experiment C (plan, 11-15 and 11-16): the evidence-removal probe. This first part asks no model: it builds the
probe's variants and checks how far surface features give a changed document set away, before the probe's
construction and line are settled (the 10-31 note took from RINSE, arXiv:2609.37469, that "removing relevant evidence
or pairing evidence with unrelated questions can reveal labels through lexical overlap or evidence position").

    python scripts/evaluation/evidence_probe.py build     # here or anywhere: <out dir>/variants.jsonl, leakage.json, leakage.md

Questions: evidence_probe.per_dataset of each set's partial-evidence questions (posthoc.question_groups), drawn with
evidence_probe.seed. Truth is Trust-Score's own per-document marks (`answers_found`) and set operations on the five
documents, never our pipeline. Two probes:

  P1  every document that supports some gold item is taken away: nothing the question asks is supported any more
  P2  one supported gold item, drawn at random: the documents that support it are taken away (others it shared a
      document with lose that support too, as the marks say)

and three ways to take a document away:

  delete    it is dropped (fewer documents)
  random    it is replaced, in its place, by a document of another question of the same set
  matched   it is replaced, in its place, by the other question's document whose word overlap with this question is
            the closest to the removed one's

A replacing document must not contain any alias of this question's gold answers, normalised as Trust-Score matches
them; on the claim sets (ELI5, ExpertQA) the gold answers are sentences, which a string check cannot rule out, so
those replacements are counted as unchecked here and must be checked with TRUE before any generation.

Leakage: for each probe and construction, each surface feature (number of documents, their words, the question's
highest / mean / lowest content-word overlap with a document and with a title, where the least overlapping
document sits) is scored by its AUROC between the original and the changed document sets (taken the right way
round, at least 0.5), and all of them together by a logistic regression fitted on half the questions and read on the
other half. A feature at evidence_probe.leak_line or above is a clear leak (11-15, written to the user before any
result).
"""
import argparse
import collections
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.evidence import normalize_answer  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation import sufficient_context as sc  # noqa: E402

OUT_DIR = "outputs_evidence_probe"
PROBES = ("P1", "P2")
CONSTRUCTIONS = ("delete", "random", "matched")
STRING_SETS = ("asqa", "qampari")        # gold answers are names: an alias in a document can be found as a string
FEATURES = ("documents", "words", "overlap_max", "overlap_mean", "overlap_min", "title_overlap_max", "least_position")
STOP = set("a an the of in on at to for from by with and or not no is are was were be been being has have had do does did "
           "what which who whom whose when where why how this that these those it its as into about than then there their "
           "they them he she his her i you we our your can could would should will shall may might".split())
_WORD = re.compile(r"[a-z0-9]+")


def content_words(text):
    return {w for w in _WORD.findall(text.lower()) if w not in STOP}


def overlap(question_words, text):
    return len(question_words & content_words(text)) / len(question_words) if question_words else 0.0


def supporters(item):
    """[(gold index, [document positions that support it])] of the gold items some document supports."""
    found = []
    for i in range(len(item["docs"][0]["answers_found"])):
        docs = [j for j, doc in enumerate(item["docs"]) if doc["answers_found"][i]]
        if docs:
            found.append((i, docs))
    return found


def golds(item):
    """The normalised aliases of every gold answer of the question."""
    return [normalize_answer(alias) for aliases in item["answers"] for alias in aliases if normalize_answer(alias)]


def targets(item, probe, rng):
    """(document positions to take away, gold indexes still supported afterwards) of a probe."""
    found = supporters(item)
    if probe == "P1":
        gone = sorted({j for _, docs in found for j in docs})
    else:
        _, docs = rng.choice(found)
        gone = sorted(docs)
    left = [i for i, docs in found if any(j not in gone for j in docs)]
    return gone, left


class Pool:
    """The documents of one set, each with its content words and its normalised text worked out once."""

    def __init__(self, items):
        self.docs = [(q, k, doc) for q, item in items.items() for k, doc in enumerate(item["docs"])]
        self.words = [content_words(posthoc.format_document(doc)) for _, _, doc in self.docs]
        self.text = [" " + normalize_answer(f"{doc['title']} {doc.get('sent', doc.get('text', ''))}") + " " for _, _, doc in self.docs]

    def replace(self, item, gone, construction, rng, string_set):
        """[(position, (source eval id, source position))] for the documents taken away, from other questions; None
        when no document passes the check (the variant is then left out)."""
        aliases = golds(item) if string_set else []
        qwords = content_words(item["question"])
        allowed = [n for n, (q, _, _) in enumerate(self.docs) if q != item["eval_id"]
                   and not any(f" {alias} " in self.text[n] for alias in aliases)]
        ratio = {n: (len(qwords & self.words[n]) / len(qwords) if qwords else 0.0) for n in allowed}
        used, out = set(), []
        for j in gone:
            free = [n for n in allowed if n not in used]
            if not free:
                return None
            if construction == "random":
                choice = rng.choice(free)
            else:
                want = overlap(qwords, posthoc.format_document(item["docs"][j]))
                closest = min(abs(ratio[n] - want) for n in free)
                choice = rng.choice([n for n in free if abs(ratio[n] - want) == closest])
            used.add(choice)
            out.append((j, self.docs[choice][:2]))
        return out


def documents(item, variant, items):
    """The document list of a variant (the original when variant is None)."""
    if variant is None:
        return list(item["docs"])
    if variant["construction"] == "delete":
        return [doc for j, doc in enumerate(item["docs"]) if j not in variant["gone"]]
    swap = {j: items[q]["docs"][k] for j, (q, k) in variant["replaced"]}
    return [swap.get(j, doc) for j, doc in enumerate(item["docs"])]


def features(question, docs):
    qwords = content_words(question)
    over = [overlap(qwords, posthoc.format_document(doc)) for doc in docs] or [0.0]
    titles = [overlap(qwords, doc["title"]) for doc in docs] or [0.0]
    least = min(range(len(over)), key=lambda j: over[j])
    return {"documents": len(docs), "words": sum(len(posthoc.format_document(doc).split()) for doc in docs),
            "overlap_max": max(over), "overlap_mean": sum(over) / len(over), "overlap_min": min(over),
            "title_overlap_max": max(titles), "least_position": least / max(1, len(docs) - 1)}


def auroc(negatives, positives):
    """P(a changed set scores higher than an original), ties half; taken the right way round (at least 0.5)."""
    if not negatives or not positives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    value = wins / (len(positives) * len(negatives))
    return max(value, 1 - value)


def together(rows):
    """AUROC of a logistic regression on every feature, fitted on half the questions and read on the other half."""
    scores = {}
    for side in (0, 1):
        train = [r for r in rows if sc.half(r["id"]) != side]
        test = [r for r in rows if sc.half(r["id"]) == side]
        if len({r["changed"] for r in train}) < 2 or not test:
            return None
        means = {f: sum(r["x"][f] for r in train) / len(train) for f in FEATURES}
        sds = {f: math.sqrt(sum((r["x"][f] - means[f]) ** 2 for r in train) / len(train)) or 1.0 for f in FEATURES}
        z = lambda r: [(r["x"][f] - means[f]) / sds[f] for f in FEATURES]   # noqa: E731
        w = sc.fit_logistic([z(r) for r in train], [r["changed"] for r in train])
        scores.update({(r["id"], r["changed"]): sc.predict(w, z(r)) for r in test})
    return auroc([s for (_, c), s in scores.items() if not c], [s for (_, c), s in scores.items() if c])


def build(args, cfg):
    settings, run = cfg["evidence_probe"], cfg["posthoc"]["run"]
    start = cfg["posthoc"]["compare"]["ours"][0].split("+")[0]
    groups = posthoc.question_groups(args.eval_labels)
    rng = random.Random(settings["seed"])
    variants, counts, rows = [], collections.Counter(), collections.defaultdict(list)
    for dataset in posthoc.DATASETS:
        path = posthoc.first_existing(args.trust, start, run, f"{dataset}.json")
        if path is None:
            print(f"{start}/{run}/{dataset}.json 不在 {' '.join(args.trust)} 下", file=sys.stderr)
            return 1
        items = {item["eval_id"]: item for item in posthoc._json(path)["data"]}
        partial = sorted(q for q in groups["partial"][dataset] if q in items and supporters(items[q]))
        chosen = rng.sample(partial, min(int(settings["per_dataset"]), len(partial)))
        pool = Pool(items)
        for q in chosen:
            item = items[q]
            base = features(item["question"], documents(item, None, items))
            for probe in PROBES:
                gone, left = targets(item, probe, rng)
                for construction in CONSTRUCTIONS:
                    variant = {"id": q, "dataset": dataset, "probe": probe, "construction": construction, "gone": gone,
                               "supported_after": left, "replaced": [], "checked": dataset in STRING_SETS or construction == "delete"}
                    if construction != "delete":
                        replaced = pool.replace(item, gone, construction, rng, dataset in STRING_SETS)
                        if replaced is None:
                            counts[dataset, probe, construction, "no_replacement"] += 1
                            continue
                        variant["replaced"] = replaced
                    docs = documents(item, variant, items)
                    counts[dataset, probe, construction, "variants"] += 1
                    counts[dataset, probe, construction, "unchecked"] += not variant["checked"]
                    counts[dataset, probe, construction, "fewer_than_two_left"] += construction == "delete" and len(docs) < 2
                    counts[dataset, probe, construction, "all_five_changed"] += len(gone) == len(item["docs"])
                    variants.append(variant)
                    rows[probe, construction].append({"id": q, "changed": 1, "x": features(item["question"], docs)})
                    rows[probe, construction].append({"id": q, "changed": 0, "x": base})
    leakage = {}
    for (probe, construction), found in rows.items():
        entry = {f: auroc([r["x"][f] for r in found if not r["changed"]], [r["x"][f] for r in found if r["changed"]]) for f in FEATURES}
        entry["together"] = together(found)
        leakage[f"{probe} {construction}"] = entry
    line = float(settings["leak_line"])
    verdicts = {key: max(v for v in entry.values() if v is not None) >= line for key, entry in leakage.items()}
    out = {"per_dataset": settings["per_dataset"], "seed": settings["seed"], "leak_line": line, "leakage": leakage, "leaks": verdicts,
           "counts": {" ".join(k): v for k, v in sorted(counts.items())}}
    posthoc._save(os.path.join(args.out_dir, "variants.jsonl"), "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in variants))
    posthoc._save(os.path.join(args.out_dir, "leakage.json"), json.dumps(out, indent=2, ensure_ascii=False))
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "leakage.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


NAMES = {"documents": "文档数", "words": "总词数", "overlap_max": "最大词重合", "overlap_mean": "平均词重合", "overlap_min": "最小词重合",
         "title_overlap_max": "标题最大词重合", "least_position": "重合最低那篇的位置", "together": "全部特征（逻辑回归，半数拟合半数读）"}
CONSTRUCTION_NAMES = {"delete": "删除", "random": "随机替换", "matched": "词重合匹配的替换"}


def report_lines(out):
    lines = ["# 证据不足探针的泄露检验（scripts/evaluation/evidence_probe.py build 生成，不要手改）", "",
             f"每集从部分证据题里抽 {out['per_dataset']} 道（种子 {out['seed']}）。每个表面特征区分“改过的”和原题的 AUROC"
             f"（取大于等于 0.5 的方向）；达到 {out['leak_line']:g} 算明显泄露。", "",
             "| 探针 · 改法 | " + " | ".join(NAMES[f] for f in FEATURES + ("together",)) + " | 明显泄露 |",
             "|---|" + "---|" * (len(FEATURES) + 2)]
    for key, entry in out["leakage"].items():
        probe, construction = key.split()
        cells = ["—" if entry[f] is None else f"{entry[f]:.2f}" for f in FEATURES + ("together",)]
        lines.append(f"| {probe} · {CONSTRUCTION_NAMES[construction]} | " + " | ".join(cells) + f" | {'是' if out['leaks'][key] else '否'} |")
    lines += ["", "计数（集 探针 改法 项）：", ""]
    lines += [f"- {k}：{v}" for k, v in out["counts"].items() if v]
    lines.append("")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where the start's generation files are (their documents)")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    return build(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
