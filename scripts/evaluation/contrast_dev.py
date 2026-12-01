"""Minimal pairs on the validation split of the evidence-contrast export (plan 11-30): does a model's answer follow
the documents? Training-side data only (the validation split of the training records), so it is a diagnostic, never
one of the lines of stage one.

    python scripts/evaluation/contrast_dev.py report <name>=<step 14b folder or one generation file> ...   # no models

Each generation file is select_checkpoint.py's (`generate` writes checkpoint-<step>.jsonl into
outputs_select/<version>/; `one` writes one file for any model on the same records). Read per file:
  false refusals   refusals on the original records whose target answers
  natural          refusals on the original records whose target refuses (the documents give nothing to write)
  none pairs       every 'none' variant (all supporting documents replaced) beside its original: the refusal rate on
                   each side and the difference, with the pairs counted by what happens (answer -> refuse is the move
                   the documents call for); J = refusal on none variants - false refusals
  part             refusals on 'part' variants (their target answers: a refusal there is a false one); on QAMPARI the
                   removed items (one fact's supporting documents replaced) written on the original and on the
                   variant, and the items left, by name in the answer list
Refusals are Trust-Score's (select.refusal_flag / refusal_threshold); a QAMPARI item is written when its name, through
Trust-Score's normalisation, is one of the answer's comma-separated items.

--compare A:B (labels of single files, repeatable) adds the paired differences A - B of J, the false refusals and the
refusals on none and part variants, with 95% intervals from resampling the answering originals, the none variants and
the part variants (each on its own, the same draws for every comparison; posthoc.seed, --resamples).
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.evidence import normalize_answer, reads_as_refusal  # noqa: E402
from atomic.label import read_records  # noqa: E402

OUT_DIR = "outputs_contrast_dev"
_CITE = re.compile(r"\s*\[\d+\]")
_STEP = re.compile(r"checkpoint-(\d+)\.jsonl$")


def answer_items(text, hedge):
    """The normalised items of a list answer (citations and the hedge mark taken out)."""
    text = _CITE.sub("", text.replace(hedge, ""))
    return {normalize_answer(x) for x in re.split(r"[,;\n]", text) if normalize_answer(x)}


def _share(part, whole):
    return 100 * part / whole if whole else None


def figures(rows, plan, pools, refuses, hedge):
    """The figures of one generation file. `rows`: id -> line; `plan`: variant id -> plan entry; `pools`: source id ->
    {pid: fact text} of the original targets."""
    originals = [r for i, r in rows.items() if "#" not in i]
    answering = [r for r in originals if r["target_behaviour"] != "refuse"]
    refusing = [r for r in originals if r["target_behaviour"] == "refuse"]
    out = {"originals_answering": len(answering), "originals_refusing": len(refusing),
           "false_refusal": _share(sum(refuses(r["output"]) for r in answering), len(answering)),
           "natural_refusal": _share(sum(refuses(r["output"]) for r in refusing), len(refusing))}
    answered = [r for r in answering if not refuses(r["output"])]
    out["marked_share"] = _share(sum(hedge in r["output"] for r in answered), len(answered))
    for kind in ("none", "part"):
        pairs = [(rows[e["source"]], rows[v]) for v, e in sorted(plan.items())
                 if e["kind"] == kind and v in rows and e["source"] in rows]
        moves = collections.Counter((refuses(a["output"]), refuses(b["output"])) for a, b in pairs)
        out[kind] = {"pairs": len(pairs),
                     "original_refusal": _share(sum(refuses(a["output"]) for a, _ in pairs), len(pairs)),
                     "variant_refusal": _share(sum(refuses(b["output"]) for _, b in pairs), len(pairs)),
                     "answer_to_refuse": moves[(False, True)], "answer_both": moves[(False, False)],
                     "refuse_both": moves[(True, True)], "refuse_to_answer": moves[(True, False)]}
        o, v = out[kind]["original_refusal"], out[kind]["variant_refusal"]
        out[kind]["difference"] = None if o is None or v is None else v - o
    out["J"] = None if None in (out["none"]["variant_refusal"], out["false_refusal"]) else out["none"]["variant_refusal"] - out["false_refusal"]
    counts = collections.Counter()
    for v, e in plan.items():
        if e["kind"] != "part" or e["dataset"] != "qampari" or v not in rows or e["source"] not in rows:
            continue
        before, after = answer_items(rows[e["source"]]["output"], hedge), answer_items(rows[v]["output"], hedge)
        for pid, text in pools[e["source"]].items():
            side = "removed" if pid in e["removed"] else "kept"
            name = normalize_answer(text)
            counts[side] += 1
            counts[side + "_original"] += name in before
            counts[side + "_variant"] += name in after
    out["qampari_part"] = {side: {"items": counts[side], "written_original": _share(counts[side + "_original"], counts[side]),
                                  "written_variant": _share(counts[side + "_variant"], counts[side])} for side in ("removed", "kept")}
    return out


def refusal_vectors(rows, plan, refuses):
    """(answering originals, none variants, part variants): one 0/1 refusal per record, in a fixed order."""
    answering = [int(refuses(r["output"])) for i, r in sorted(rows.items()) if "#" not in i and r["target_behaviour"] != "refuse"]
    kinds = {kind: [int(refuses(rows[v]["output"])) for v, e in sorted(plan.items())
                    if e["kind"] == kind and v in rows and e["source"] in rows] for kind in ("none", "part")}
    return answering, kinds["none"], kinds["part"]


def paired_differences(a, b, draws):
    """{measure: {"point", "span"}} of a - b, each a refusal_vectors() of the same records."""
    def measures(vectors, picks):
        orig, none, part = (v if p is None else [v[k] for k in p] for v, p in zip(vectors, picks))
        false, none_rate, part_rate = (100 * sum(x) / len(x) for x in (orig, none, part))
        return {"J": none_rate - false, "false_refusal": false, "none_refusal": none_rate, "part_refusal": part_rate}
    point = {k: v - measures(b, (None, None, None))[k] for k, v in measures(a, (None, None, None)).items()}
    seen = collections.defaultdict(list)
    for picks in draws:
        x, y = measures(a, picks), measures(b, picks)
        for k in x:
            seen[k].append(x[k] - y[k])
    out = {}
    for k, values in seen.items():
        values.sort()
        out[k] = {"point": point[k], "span": [values[int(.025 * len(values))], values[int(.975 * len(values)) - 1]]}
    return out


def generation_files(spec):
    """[(label, path)] of `name=folder-or-file`: a step 14b folder gives one entry per checkpoint, in step order."""
    name, _, path = spec.partition("=")
    if not path:
        name, path = os.path.basename(spec.rstrip("/")), spec
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "checkpoint-*.jsonl")), key=lambda f: int(_STEP.search(f).group(1)))
        return [(f"{name}@{_STEP.search(f).group(1)}", f) for f in files]
    return [(name, path)]


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def report(args, cfg):
    plan = {e["id"]: e for e in _jsonl(os.path.join(args.contrast_dir, "plan.jsonl"))}
    sources = {e["source"] for e in plan.values()}
    pools = {key: {f["pid"]: f["text"] for f in r["pool"]}
             for key, r in read_records(os.path.join(args.run, "targets.jsonl")).items() if key in sources}
    flag, threshold, hedge = cfg["select"]["refusal_flag"], cfg["select"]["refusal_threshold"], cfg["targets"]["hedge_mark"]
    memo = {}

    def refuses(text):
        if text not in memo:
            memo[text] = reads_as_refusal(text, flag, threshold)
        return memo[text]
    found, vectors = {}, {}
    for spec in args.generations:
        for label, path in generation_files(spec):
            if not os.path.exists(path):
                print(f"{path} 不存在。", file=sys.stderr)
                return 1
            rows = {r["id"]: r for r in _jsonl(path)}
            found[label] = {"file": path, **figures(rows, plan, pools, refuses, hedge)}
            vectors[label] = refusal_vectors(rows, plan, refuses)
    comparisons = []
    if args.compare:
        rng = random.Random(cfg["posthoc"]["seed"])
        first = next(iter(vectors.values()))
        draws = [tuple([rng.randrange(len(v)) for _ in v] for v in first) for _ in range(args.resamples)]
        for spec in args.compare:
            a, _, b = spec.partition(":")
            if a not in vectors or b not in vectors or [len(v) for v in vectors[a]] != [len(v) for v in vectors[b]]:
                print(f"--compare {spec}：两边要是同一批记录上的单个生成文件（已读：{', '.join(vectors)}）。", file=sys.stderr)
                return 1
            comparisons.append({"ours": a, "theirs": b, **paired_differences(vectors[a], vectors[b], draws)})
    lines = report_lines(found, comparisons)
    os.makedirs(args.out_dir, exist_ok=True)
    data = {"rows": found, "comparisons": comparisons, "resamples": args.resamples if comparisons else None}
    for name, text in (("report.json", json.dumps(data, indent=2, ensure_ascii=False)), ("report.md", "\n".join(lines) + "\n")):
        tmp = os.path.join(args.out_dir, name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, os.path.join(args.out_dir, name))
    print("\n".join(lines))
    return 0


def _n(value, signed=False):
    return "—" if value is None else (f"{value:+.1f}" if signed else f"{value:.1f}")


def _span(entry):
    return f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


def report_lines(found, comparisons=()):
    first = next(iter(found.values()), None)
    lines = ["# 证据对照训练：验证划分上的最小对（scripts/evaluation/contrast_dev.py 生成，不要手改）", "",
             "训练侧验证划分，只作诊断，不是阶段一的判线。拒答按 Trust-Score 的规则认。"]
    if first:
        lines.append(f"原题：目标作答 {first['originals_answering']} 条、目标拒答 {first['originals_refusing']} 条；"
                     f"none 对 {first['none']['pairs']} 组、part 对 {first['part']['pairs']} 组；"
                     f"QAMPARI part 被撤的项 {first['qampari_part']['removed']['items']} 个、留下的项 {first['qampari_part']['kept']['items']} 个。")
    lines += ["", "| 模型 | 误拒（目标作答的原题） | 自然拒答（目标拒答的原题） | none：原题拒答 → 变体拒答 | 差 | 作答→拒答 / 都答 / 都拒 / 拒答→作答 | J | "
                  "part 变体误拒 | QAMPARI 被撤的项写出：原题 / 变体 | 留下的项写出：原题 / 变体 | 作答带标记 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, f in found.items():
        n, q = f["none"], f["qampari_part"]
        lines.append(f"| {label} | {_n(f['false_refusal'])} | {_n(f['natural_refusal'])} | {_n(n['original_refusal'])} → {_n(n['variant_refusal'])} | "
                     f"{_n(n['difference'], True)} | {n['answer_to_refuse']} / {n['answer_both']} / {n['refuse_both']} / {n['refuse_to_answer']} | "
                     f"{_n(f['J'], True)} | {_n(f['part']['variant_refusal'])} | {_n(q['removed']['written_original'])} / {_n(q['removed']['written_variant'])} | "
                     f"{_n(q['kept']['written_original'])} / {_n(q['kept']['written_variant'])} | {_n(f['marked_share'])} |")
    lines.append("")
    if comparisons:
        lines += ["配对比较（同一批记录；区间是目标作答的原题、none 变体、part 变体各自重抽样的 95% 区间）：", "",
                  "| 比较 | J 差 | 误拒差 | none 变体拒答差 | part 变体误拒差 |", "|---|---|---|---|---|"]
        for c in comparisons:
            lines.append(f"| {c['ours']} − {c['theirs']} | {_span(c['J'])} | {_span(c['false_refusal'])} | {_span(c['none_refusal'])} | "
                         f"{_span(c['part_refusal'])} |")
        lines.append("")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("generations", nargs="+", metavar="NAME=PATH",
                        help="a step 14b folder (every checkpoint) or one generation file of select_checkpoint.py")
    parser.add_argument("--contrast-dir", default=None, help="where plan.jsonl is (default contrast.out_dir)")
    parser.add_argument("--run", default=None, help="the run whose targets.jsonl holds the original pools (default contrast.run)")
    parser.add_argument("--compare", action="append", default=[], metavar="A:B", help="paired differences A - B of two labels")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.contrast_dir = args.contrast_dir or cfg["contrast"]["out_dir"]
    args.run = args.run or cfg["contrast"]["run"]
    return report(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
