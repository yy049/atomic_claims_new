"""E17 (plan, 11-02, done 11-16): how much of what readers see is copied from the documents, and is the gate's drop
in unsupported sentences more than keeping copied ones? Shown, not judged.

    python scripts/evaluation/copy_rate.py report     # anywhere (NLTK): <out dir>/report.json, report.md

Copy share as ASC defines it (Pham et al., "Copying Is Not Grounding", arXiv:2610.18442, sections 3 and 6.1): the
share of a sentence's words inside verbatim matches of at least copy_rate.min_words words (m = 5) with the passages
in the prompt (all of the question's documents, title and text, as main_table.format_document writes them); a sentence
is copied when that share is at least copy_rate.threshold (tau = 1/2), authored otherwise. Words are lower-cased runs of
letters and digits (ASC's tokenisation, in its appendix B, was not read; this choice is ours). The sentences are the
unmarked ones the unsupported rate reads (posthoc.risk_pairs over posthoc._sentences: gap sentences out, citations
and marks taken off), judged by MiniCheck as the unsupported rate is (citing nothing: unsupported).

Per answered question: the copy share of its words, the share of copied sentences, and the unsupported share among its
authored and among its copied sentences; per set the mean over the questions that have such sentences, per scope the
mean over its sets. Only the prose sets: on QAMPARI a unit is "question + item" and an item is a name, rarely five
words. Each pair of copy_rate.pairs (before, after) is differenced after - before over posthoc.report's questions and
draws. ASC's point is that a measure of support rewards copying; the readout here is whether the gate (X -> X+gated)
also lowers the unsupported share of authored sentences, and whether it raises the copy share.
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, format_document, nltk_splitter  # noqa: E402

OUT_DIR = "outputs_copy_rate"
SCOPE = ("长答案三集", posthoc.PROSE_SETS)
KEYS = ("answered", "copy", "copied", "unsupported_authored", "unsupported_copied", "unsupported")
_WORD = re.compile(r"[a-z0-9]+")


def words(text):
    return _WORD.findall(text.lower())


def passage_grams(docs, m):
    """Every run of m words in the question's documents."""
    grams = set()
    for doc in docs:
        tokens = words(format_document(doc))
        grams.update(tuple(tokens[i:i + m]) for i in range(len(tokens) - m + 1))
    return grams


def covered(tokens, grams, m):
    """How many of the tokens lie inside a run of at least m words that the documents also have."""
    inside = [False] * len(tokens)
    for i in range(len(tokens) - m + 1):
        if tuple(tokens[i:i + m]) in grams:
            for j in range(i, i + m):
                inside[j] = True
    return sum(inside)


def answer_figures(item, sentences, minicheck, hedge, m, threshold):
    """The copy figures of one answer, None for an answer with no unmarked sentence."""
    grams = passage_grams(item["docs"], m)
    total = inside = sentences_seen = copied = unjudged = 0
    judged = {"authored": [0, 0], "copied": [0, 0]}          # [unsupported, judged]
    for marked, passage, claim in posthoc.risk_pairs(item, sentences, hedge):
        if marked:
            continue
        tokens = words(claim)
        if not tokens:
            continue
        hit = covered(tokens, grams, m)
        total, inside, sentences_seen = total + len(tokens), inside + hit, sentences_seen + 1
        kind = "copied" if hit / len(tokens) >= threshold else "authored"
        copied += kind == "copied"
        verdict = 0 if passage is None else minicheck.get(passage, claim)
        if verdict is None:
            unjudged += 1
            continue
        judged[kind][0] += 1 - verdict
        judged[kind][1] += 1
    if not sentences_seen:
        return None, unjudged
    n = judged["authored"][1] + judged["copied"][1]
    share = lambda k: judged[k][0] / judged[k][1] if judged[k][1] else None   # noqa: E731
    return {"answered": 1, "copy": inside / total, "copied": copied / sentences_seen,
            "unsupported_authored": share("authored"), "unsupported_copied": share("copied"),
            "unsupported": (judged["authored"][0] + judged["copied"][0]) / n if n else None}, unjudged


def scope_mean(rows, datasets):
    """{key: mean over the sets of the per-set mean (percent) over questions that have the key}; answered over all."""
    out = {}
    for key in KEYS:
        per_set = []
        for d in datasets:
            values = [r[key] for r in rows[d] if r is not None and r.get(key) is not None] if key != "answered" else \
                     [0 if r is None else r["answered"] for r in rows[d]]
            per_set.append(100 * sum(values) / len(values) if values else None)
        out[key] = None if any(v is None for v in per_set) else sum(per_set) / len(per_set)
    return out


def differences(figures, before, after, partial, datasets, draws):
    def at(name, picks=None):
        return scope_mean({d: [figures[name][d][partial[d][i]] for i in (picks[d] if picks else range(len(partial[d])))]
                           for d in datasets}, datasets)
    a, b = at(after), at(before)
    seen = {k: [] for k in KEYS}
    for draw in draws:
        x, y = at(after, draw), at(before, draw)
        for k in KEYS:
            if x[k] is not None and y[k] is not None:
                seen[k].append(x[k] - y[k])

    def span(values):
        values = sorted(values)
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None
    return {k: {"point": None if a[k] is None or b[k] is None else a[k] - b[k], "span": span(seen[k])} for k in KEYS}


def report(args, cfg):
    settings, run, hedge, gap = cfg["copy_rate"], cfg["posthoc"]["run"], cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg)
    m, threshold = int(settings["min_words"]), float(settings["threshold"])
    pairs = [tuple(p) for p in settings["pairs"]]
    split, refusal = args.split or nltk_splitter(), posthoc.refusal_reader(cfg)
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    if not mc_folders:
        print("还没有 MiniCheck 的判定（<trust 根目录>/minicheck_cache/）。", file=sys.stderr)
        return 1
    minicheck = TrueVerdicts(mc_folders)
    scope, datasets = SCOPE
    figures, problems, unjudged = {}, [], 0
    for name in dict.fromkeys(n for pair in pairs for n in pair):
        figures[name] = {}
        for dataset in datasets:
            result = posthoc.first_existing(args.trust, name, run, f"{dataset}.result.json")
            if result is None:
                problems.append(f"{name}/{dataset} 还没打分")
                continue
            by_id = {}
            for item, plain in posthoc.scored_items(os.path.dirname(result), dataset):
                if refusal(plain["output"]):
                    by_id[item["eval_id"]] = {"answered": 0}
                    continue
                found, short = answer_figures(item, posthoc._sentences(item, dataset, split, gap), minicheck, hedge, m, threshold)
                unjudged += short
                by_id[item["eval_id"]] = found if found is not None else {"answered": 1}
            figures[name][dataset] = by_id
    if unjudged:
        problems.append(f"{unjudged} 句没有 MiniCheck 的判定")
    if problems:
        print("不能出表：" + "；".join(dict.fromkeys(problems)), file=sys.stderr)
        return 1
    groups = posthoc.question_groups(args.eval_labels)
    partial = {d: sorted(q for q in groups["partial"][d] if all(q in figures[n][d] for n in figures)) for d in datasets}
    rng = random.Random(cfg["posthoc"]["seed"])
    draws = [{d: [rng.randrange(len(partial[d])) for _ in partial[d]] for d in posthoc.DATASETS if d in partial}
             for _ in range(args.resamples)]
    rows = {name: scope_mean({d: [figures[name][d][q] for q in partial[d]] for d in datasets}, datasets) for name in figures}
    out = {"scope": scope, "questions": {d: len(partial[d]) for d in datasets}, "resamples": args.resamples, "min_words": m,
           "threshold": threshold, "rows": rows,
           "pairs": [{"before": a, "after": b, "difference": differences(figures, a, b, partial, datasets, draws)} for a, b in pairs]}
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _num(value):
    return "—" if value is None else f"{value:.1f}"


def _span(entry):
    return "—" if entry["span"] is None or entry["point"] is None else f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


def report_lines(out):
    lines = ["# 复制度（E17；scripts/evaluation/copy_rate.py 生成，不要手改）", "",
             f"{out['scope']}的部分证据题（{sum(out['questions'].values())} 题），重抽样 {out['resamples']} 次，同 posthoc 的报告。只报不判。"
             f"照抄：一句里落在和文档至少连续 {out['min_words']} 个词逐字相同的片段里的词，占比不小于 {out['threshold']:g}（ASC 的定义）；"
             "否则是自写。只看不带标记的句子，MiniCheck 判有没有依据（没有引用算无据）。", "",
             "| 行 | 作答率 | 复制份额（按词） | 照抄句占比 | 自写句无据率 | 照抄句无据率 | 全部无据率 |", "|---|---|---|---|---|---|---|"]
    for name, r in out["rows"].items():
        lines.append(f"| {name} | {_num(r['answered'])} | {_num(r['copy'])} | {_num(r['copied'])} | {_num(r['unsupported_authored'])} | "
                     f"{_num(r['unsupported_copied'])} | {_num(r['unsupported'])} |")
    lines += ["", "差：后一行 − 前一行。", "",
              "| 比较 | 复制份额差 | 照抄句占比差 | 自写句无据率差 | 照抄句无据率差 | 全部无据率差 |", "|---|---|---|---|---|---|"]
    for p in out["pairs"]:
        d = p["difference"]
        lines.append(f"| {p['after']} − {p['before']} | {_span(d['copy'])} | {_span(d['copied'])} | {_span(d['unsupported_authored'])} | "
                     f"{_span(d['unsupported_copied'])} | {_span(d['unsupported'])} |")
    lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"])
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
