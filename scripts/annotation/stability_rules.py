"""Can the stability gate mark more precisely? (plan, 11-09; goal (a), the candidates, the margin and the rule
that both conditions must hold were set by the user before any result.)

    python scripts/annotation/stability_rules.py report     # here (the sheets are local), no GPU: <out dir>/report.json, report.md

A claim's mark is read from what the records already store about it (per-document NLI verdicts), so no model
is asked. The candidates, beside the rule in use:
  R0    no document that supports it supports it clearly (fact.unstable: both NLI models, no arbitration, no
        score in the grey zone)
  R1    R0, and only one document supports it
  R2    its support score below a threshold t; the score is, over the documents that support it, the largest of
        the two NLI models' smaller entailment probability
  +C    either of R1, R2, and also marked when a document contradicts it
Chosen on task two (annotation/claims_full): the claims labelled 1 or 4 whose fact the annotator judged, each
weighted by its stratum as the gate figures are; R2's and R2+C's thresholds each the one with the fewest marks
among those keeping the share of the unmarked claims the annotator did not find supported no higher than R0's;
of the candidates that keep it so, the one with the fewest marks (ties in the order above). None: R0 stays.
Confirmed on task ten (annotation/system_check), which plays no part in choosing: the sentences of the complete
system, weighted and resampled as task ten's report does (export_annotation.score_system_sentences), each
sentence's mark under the chosen rule read from the claims verifying kept it by (posthoc.verify); in each scope
(the prose sets' mean, QAMPARI), it passes when the share of marked sentences is reliably lower (the interval of
chosen - R0 below 0) and the share of the unmarked sentences not wholly supported is not higher by 2 points or
more (that interval's upper end below MARGIN). A rule that passes is a variant beside the main system, which
stays (plan, the adjustment rule).

With --probes (stability_probe.py's output), C and D are judged the same way, among PROBE_CANDIDATES: a mark R0
sets is taken away where the probe finds the support stable (see `stable`); no claim gains one. Task ten is
their confirmation set a second time (after R2; user, 11-09).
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
from atomic.model_outputs import UNSUPPORTED  # noqa: E402
from scripts.annotation import export_annotation as ea  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402

CANDIDATES = ("R1", "R1+C", "R2", "R2+C")
PROBE_CANDIDATES = ("C5", "C4", "D100", "D80", "C5+D100")     # stability_probe.py's C and D (user, 11-09)
MARGIN = 0.02
OUT_DIR = "outputs_stability"
WRITTEN = ("1", "4")


# ------------------------------------------------------------------ the rules

def support_score(fact):
    """Over the documents that support a claim, the largest of the two NLI models' smaller entailment
    probability; None when none supports it."""
    found = [min(score["entail"] for score in doc["scores"].values()) for doc in fact.get("docs", []) if doc.get("support")]
    return max(found) if found else None


def unclear(fact):
    """R0 read again from the documents: supported, and no supporting document supports it clearly."""
    docs = [doc for doc in fact.get("docs", []) if doc.get("support")]
    return fact["status"] == "supported" and not any(doc.get("clear") for doc in docs)


def marked(fact, rule, threshold=None):
    """Whether `rule` marks a claim of this fact."""
    if fact["status"] != "supported":
        return False
    base, conflict = rule.split("+")[0], rule.endswith("+C")
    if base == "R0":
        mark = bool(fact["unstable"])
    elif base == "R1":
        mark = bool(fact["unstable"]) and len(fact.get("supporting_docs", [])) <= 1
    else:
        score = support_score(fact)
        mark = score is None or score < threshold
    return mark or (conflict and bool(fact.get("contradicting_docs")))


def key_of(entry):
    """A claim's key in stability_probe.py's id list and probes."""
    return "|".join(str(entry.get(name) or "-") for name in ("set", "kind", "row", "record", "cid"))


def stable(probe, rule, min_kept):
    """Whether a probe finds the support of a marked claim stable under `rule`, which then takes its mark away.
    C5 / C4: on some supporting document every one (at least four) of the five judgements entails; D100 / D80: on
    some supporting document every one (at least 80%) of the kept rewrites is clearly supported, with at least
    `min_kept` rewrites kept; C5+D100 both."""
    def judge(least):
        return any(sum(v) >= least for v in probe["judge"].values())

    def rewrites(share):
        return len(probe["kept"]) >= min_kept and any(v and sum(v) / len(v) >= share - 1e-12 for v in probe["clear"].values())
    found = {"C5": lambda: judge(5), "C4": lambda: judge(4), "D100": lambda: rewrites(1.0), "D80": lambda: rewrites(0.8),
             "C5+D100": lambda: judge(5) and rewrites(1.0)}
    return found[rule]()


def probe_marked(fact, probe, rule, min_kept):
    """A claim's mark under a probe rule: R0's, taken away where the probe finds the support stable. A claim R0
    marks must have a probe (None: missing)."""
    if not (fact["status"] == "supported" and fact["unstable"]):
        return False
    if probe is None:
        return None
    return not stable(probe, rule, min_kept)


def choose_fixed(rows, weight, marks, candidates):
    """As choose, for rules without a threshold: (the chosen rule or None, {rule: what it gives}). `marks`:
    {rule: {row: bool}}, R0 among them."""
    r0 = figures(rows, weight, marks["R0"])
    found = {"R0": r0}
    for rule in candidates:
        got = figures(rows, weight, marks[rule])
        found[rule] = {**got, "keeps": got["unmarked_not_supported"] is not None
                       and got["unmarked_not_supported"] <= r0["unmarked_not_supported"] + 1e-12}
    keeping = [rule for rule in candidates if found[rule]["keeps"]]
    chosen = min(keeping, key=lambda r: (found[r]["marked"], candidates.index(r))) if keeping else None
    return chosen, found


# ------------------------------------------------------------------ task two: choosing

def claim_facts(run_dir):
    """{(record id, source, cid): fact} of a stage-2 run, gold side and response side."""
    found = {}
    for record_id, record in read_records(os.path.join(run_dir, "labels.jsonl")).items():
        for claim in record.get("claims", []):
            found[record_id, "gold", claim["cid"]] = claim["fact"]
    for record_id, record in read_records(os.path.join(run_dir, "responses.jsonl")).items():
        for side in ("chosen", "rejected"):
            for claim in (record.get(side) or {}).get("claims", []):
                found[record_id, side, claim["cid"]] = claim["fact"]
    return found


def figures(rows, weight, marks):
    """Weighted share of the claims marked, and of the unmarked (marked) ones the annotator did not find
    supported. `rows`: [(entry, not supported)]; `marks`: {row: bool}."""
    def share(test, among):
        whole = sum(weight[e["row"]] for e, ns in rows if among(e, ns))
        return sum(weight[e["row"]] for e, ns in rows if among(e, ns) and test(e, ns)) / whole if whole else None
    return {"marked": share(lambda e, ns: marks[e["row"]], lambda e, ns: True),
            "unmarked_not_supported": share(lambda e, ns: ns, lambda e, ns: not marks[e["row"]]),
            "marked_not_supported": share(lambda e, ns: ns, lambda e, ns: marks[e["row"]])}


def auroc(rows, weight, scores):
    """Weighted chance that a claim the annotator did not find supported scores lower than one they did
    (ties count half); a claim without a score counts as the lowest."""
    low = lambda s: -1.0 if s is None else s       # noqa: E731
    pos = [(low(scores[e["row"]]), weight[e["row"]]) for e, ns in rows if ns]
    neg = [(low(scores[e["row"]]), weight[e["row"]]) for e, ns in rows if not ns]
    total = sum(w for _, w in pos) * sum(w for _, w in neg)
    if not total:
        return None
    won = sum(wp * wn * (1.0 if sp < sn else 0.5 if sp == sn else 0.0) for sp, wp in pos for sn, wn in neg)
    return won / total


def choose(rows, weight, facts):
    """(the chosen rule or None, its threshold, {candidate: what it gives}). `facts`: {row: fact}."""
    r0 = figures(rows, weight, {e["row"]: marked(facts[e["row"]], "R0") for e, _ in rows})
    target = r0["unmarked_not_supported"]
    found = {"R0": {"threshold": None, **r0}}
    scores = sorted({s for s in (support_score(facts[e["row"]]) for e, _ in rows) if s is not None})
    for rule in CANDIDATES:
        if rule.startswith("R1"):
            got = figures(rows, weight, {e["row"]: marked(facts[e["row"]], rule) for e, _ in rows})
            found[rule] = {"threshold": None, **got, "keeps": got["unmarked_not_supported"] <= target + 1e-12}
            continue
        best = None
        for threshold in [0.0] + scores + [scores[-1] + 1e-6 if scores else 1.0]:
            got = figures(rows, weight, {e["row"]: marked(facts[e["row"]], rule, threshold) for e, _ in rows})
            keeps = got["unmarked_not_supported"] is not None and got["unmarked_not_supported"] <= target + 1e-12
            if keeps and (best is None or got["marked"] < best["marked"] - 1e-12):
                best = {"threshold": threshold, **got, "keeps": True}
        found[rule] = best or {"threshold": None, "marked": None, "unmarked_not_supported": None,
                               "marked_not_supported": None, "keeps": False}
    keeping = [rule for rule in CANDIDATES if found[rule]["keeps"]]
    chosen = min(keeping, key=lambda r: (found[r]["marked"], CANDIDATES.index(r))) if keeping else None
    return chosen, found[chosen]["threshold"] if chosen else None, found


def task_two(sheet_dir, run_dir):
    """([(entry, not supported)], weight, {row: fact}, how many were left out and why)."""
    key = {entry["row"]: entry for entry in map(json.loads, open(os.path.join(sheet_dir, "key.jsonl"), encoding="utf-8"))}
    humans, _ = ea.read_annotations(sheet_dir)
    with open(os.path.join(sheet_dir, "sampling.json"), encoding="utf-8") as f:
        sampling = json.load(f)
    facts_by_claim = claim_facts(run_dir or sampling["run_dir"])
    rows, facts, left = [], {}, collections.Counter()
    for row, entry in key.items():
        human = humans.get(row)
        if entry["label"] not in WRITTEN:
            continue
        if not human or human["fact"] is None:
            left["没有填事实关"] += 1
            continue
        fact = facts_by_claim.get((entry["id"], entry["source"], entry["cid"]))
        if fact is None:
            left["记录里找不到这条陈述"] += 1
            continue
        rows.append((entry, human["fact"] != "supported"))
        facts[row] = fact
    weight = ea.row_weights([(e, None) for e, _ in rows], sampling["datasets"])
    return rows, weight, facts, dict(left)


# ------------------------------------------------------------------ task ten: confirming

def kept_with_claims(record):
    """posthoc.verify's kept sentences (marks on), each with the claims its mark is read from."""
    claims = record["claims"] if record["behaviour"] != "refuse" else []
    if not any(claim["label"] in posthoc.ON_TOPIC for claim in claims):
        return []
    by_sentence = collections.defaultdict(list)
    for claim in claims:
        for idx in claim["sources"]:
            by_sentence[idx].append(claim)
    out, seen = [], set()
    for sentence in record["sentences"]:
        found = by_sentence.get(sentence["idx"], [])
        useful = [claim for claim in found if claim["label"] in posthoc.ON_TOPIC]
        unsupported = any(claim["label"] in UNSUPPORTED for claim in found)
        if not found or not useful or (unsupported and record.get("form") == "list"):
            continue
        if unsupported:
            for claim in useful:
                if normalize(claim["text"]) not in seen:
                    seen.add(normalize(claim["text"]))
                    out.append(({"text": claim["text"], "citations": sentence["citations"], "marked": claim["fact"]["unstable"]}, [claim]))
        else:
            out.append(({"text": sentence["text"], "citations": sentence["citations"],
                         "marked": any(claim["fact"]["unstable"] for claim in found)}, found))
    return out


def task_ten(sheet_dir, mark_claim):
    """([(entry with "marked_new", "claims", "base", human)], weight, stratum, problems). `mark_claim(claim,
    base row, record id)`: whether the rule tried marks a claim; a sentence is marked when one of its claims is."""
    key = {e["row"]: e for e in map(json.loads, open(os.path.join(sheet_dir, ea.SYSTEM_MARKS_KEY), encoding="utf-8"))}
    humans, _ = ea.read_sentence_annotations(os.path.join(sheet_dir, ea.SYSTEM_MARKS_SHEET))
    with open(os.path.join(sheet_dir, ea.SYSTEM_SAMPLING), encoding="utf-8") as f:
        sampling = json.load(f)
    records, rows, problems = {}, [], []
    for row, entry in key.items():
        human = humans.get(row)
        if not human or not human["supported"]:
            continue
        base = entry["run"].split("+")[0]
        if base not in records:
            records[base] = read_records(os.path.join(sampling["run_dir"], base, sampling["run"], "outputs.jsonl"))
        record = records[base][entry["id"]]
        kept = kept_with_claims(record)
        verified = posthoc.verify(record)[0] or []
        if [item for item, _ in kept] != verified:
            problems.append(f"{row}：这里读出的留下的句子和 posthoc.verify 的不一样")
            continue
        item, claims = kept[entry["position"]]
        if item["text"] != entry["sentence"] or bool(item["marked"]) != bool(entry["marked"]):
            problems.append(f"{row}：第 {entry['position']} 句和标注表的不一样")
            continue
        rows.append(({**entry, "base": base, "claims": [c["cid"] for c in claims],
                      "marked_new": any(mark_claim(c, base, entry["id"]) for c in claims)}, human))

    def stratum(entry):
        return entry["dataset"], str(entry["training"]), "marked" if entry["marked"] else "unmarked"
    weight, _ = ea.folded_weights(rows, ea._population(sampling["sentences"]), stratum)
    return rows, weight, stratum, problems


def confirm_figures(rows, weight):
    """Both rules on the same sentences: the share marked, and of the unmarked (marked) not wholly supported."""
    out = {}
    for name, field in (("r0", "marked"), ("new", "marked_new")):
        def share(test, among):
            whole = sum(weight[e["row"]] for e, h in rows if among(e))
            return sum(weight[e["row"]] for e, h in rows if among(e) and test(h)) / whole if whole else None
        total = sum(weight[e["row"]] for e, _ in rows)
        out[f"marked_{name}"] = sum(weight[e["row"]] for e, _ in rows if e[field]) / total if total else None
        out[f"unmarked_not_supported_{name}"] = share(lambda h: h["supported"] != "yes", lambda e: not e[field])
        out[f"marked_not_supported_{name}"] = share(lambda h: h["supported"] != "yes", lambda e: e[field])
    for name in ("marked", "unmarked_not_supported", "marked_not_supported"):
        a, b = out[f"{name}_new"], out[f"{name}_r0"]
        out[f"{name}_diff"] = None if a is None or b is None else a - b
    return out


def verdict(part):
    marks, unmarked = part["intervals"].get("marked_diff"), part["intervals"].get("unmarked_not_supported_diff")
    fewer = bool(marks and marks[1] < 0)
    as_reliable = bool(unmarked and unmarked[1] < MARGIN)
    return {"fewer_marks": fewer, "unmarked_as_reliable": as_reliable, "passed": fewer and as_reliable}


# ------------------------------------------------------------------ report

def report(args):
    rows, weight, facts, left = task_two(args.claims, args.claims_run)
    if not rows:
        print("任务二里没有可用的陈述。", file=sys.stderr)
        return 1
    stale = sum(bool(f["unstable"]) != unclear(f) for f in facts.values())
    chosen, threshold, found = choose(rows, weight, facts)
    scores = {e["row"]: support_score(facts[e["row"]]) for e, _ in rows}
    out = {"task_two": {"n": len(rows), "left_out": left, "r0_read_again_differs": stale, "candidates": found,
                        "chosen": chosen, "threshold": threshold, "auroc_r2_score": auroc(rows, weight, scores)}}
    if chosen is not None:
        confirm, cweight, stratum, problems = task_ten(args.system, lambda c, base, rid: marked(c["fact"], chosen, threshold))
        if problems:
            print("任务十的句子对不上，停下：\n  " + "\n  ".join(problems[:20]), file=sys.stderr)
            return 1
        part = ea.summary_with_intervals(confirm, cweight, confirm_figures, stratum, summary=ea.scope_summary)
        out["task_ten"] = {"n": len(confirm), "questions": len({e["id"] for e, _ in confirm}),
                           "changed": sum(e["marked_new"] != bool(e["marked"]) for e, _ in confirm),
                           "scopes": {scope: {**part[scope], "verdict": verdict(part[scope])}
                                      for scope in ("prose", "qampari") if scope in part},
                           "mean": part.get("mean")}
    if args.probes:
        found = probe_section(args, rows, weight, facts)
        if found is None:
            return 1
        out["probes"] = found
    lines = report_lines(out)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def probe_section(args, rows, weight, facts):
    """C and D: chosen on task two among PROBE_CANDIDATES, confirmed on task ten, by the lines R1 and R2 have."""
    from scripts.annotation.stability_probe import read_probes
    probes, min_kept = read_probes(args.probes), load_config(None)["stability_probe"]["min_kept"]
    keys = {e["row"]: key_of({"set": "claims_full", "kind": e["source"], "record": e["id"], "cid": e["cid"]}) for e, _ in rows}
    marks = {"R0": {e["row"]: marked(facts[e["row"]], "R0") for e, _ in rows}}
    for rule in PROBE_CANDIDATES:
        marks[rule] = {e["row"]: probe_marked(facts[e["row"]], probes.get(keys[e["row"]]), rule, min_kept) for e, _ in rows}
    lacking = sorted(keys[r] for r, m in marks["C5"].items() if m is None)
    if lacking:
        print(f"{args.probes} 里缺 {len(lacking)} 条任务二的陈述（先跑完 run_job.sh probe）：{lacking[:3]}", file=sys.stderr)
        return None
    chosen, found = choose_fixed(rows, weight, marks, PROBE_CANDIDATES)
    kept = [len(p["kept"]) for p in probes.values()]
    out = {"task_two": {"candidates": found, "chosen": chosen, "probes": len(probes),
                        "kept_rewrites": {"mean": sum(kept) / len(kept) if kept else None,
                                          "below_min": sum(k < min_kept for k in kept)}}}
    if chosen is None:
        return out
    missing = []

    def mark_claim(claim, base, record_id):
        probe = probes.get(key_of({"set": "system_check", "kind": "output", "row": base, "record": record_id, "cid": claim["cid"]}))
        found = probe_marked(claim["fact"], probe, chosen, min_kept)
        if found is None:
            missing.append(f"{base}/{record_id}/{claim['cid']}")
            return True
        return found
    confirm, cweight, stratum, problems = task_ten(args.system, mark_claim)
    if problems or missing:
        print("任务十：" + "；".join((problems + [f"缺探查 {m}" for m in missing])[:20]), file=sys.stderr)
        return None
    part = ea.summary_with_intervals(confirm, cweight, confirm_figures, stratum, summary=ea.scope_summary)
    out["task_ten"] = {"n": len(confirm), "questions": len({e["id"] for e, _ in confirm}),
                       "changed": sum(e["marked_new"] != bool(e["marked"]) for e, _ in confirm),
                       "scopes": {scope: {**part[scope], "verdict": verdict(part[scope])}
                                  for scope in ("prose", "qampari") if scope in part}}
    return out


def _pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def _pts(value, interval=None):
    if value is None:
        return "—"
    text = f"{100 * value:+.1f}"
    return text + (f" [{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}]" if interval else "")


def report_lines(out):
    two = out["task_two"]
    auc = "—" if two["auroc_r2_score"] is None else f"{two['auroc_r2_score']:.3f}"
    lines = ["# 稳定关能不能标得更准（scripts/annotation/stability_rules.py 生成，不要手改）", "",
             "判法见计划“11-09 指标的口径、创新点一和下一步 1、2、6 的判法”最后一段。", "",
             f"## 任务二：挑规则（{two['n']} 条 ①④ 陈述，按层加权）", "",
             f"没算进来的：{two['left_out'] or '无'}；R0 按逐篇判定重算和记录不一样的：{two['r0_read_again_differs']} 条。"
             f"R2 支持分数的 AUROC（人工判不支持的分数更低）：{auc}。", "",
             "| 规则 | 阈值 | 加标记的比例 | 不带标记里不支持的 | 带标记里不支持的 | 不比 R0 差 |", "|---|---|---|---|---|---|"]
    for rule, c in two["candidates"].items():
        threshold = "—" if c.get("threshold") is None else f"{c['threshold']:.4f}"
        keeps = "" if rule == "R0" else ("是" if c.get("keeps") else "否")
        lines.append(f"| {rule} | {threshold} | {_pct(c['marked'])} | {_pct(c['unmarked_not_supported'])} | "
                     f"{_pct(c['marked_not_supported'])} | {keeps} |")
    lines += ["", f"选中：{two['chosen'] or '没有一条不比 R0 差，保留 R0'}"
              + ("" if two["threshold"] is None else f"（阈值 {two['threshold']:.4f}）"), ""]
    if out.get("task_ten"):
        lines += confirm_lines(out["task_ten"])
    probes = out.get("probes")
    if probes:
        two = probes["task_two"]
        mean = "—" if two["kept_rewrites"]["mean"] is None else f"{two['kept_rewrites']['mean']:.2f}"
        lines += ["", f"## C、D：任务二挑（探查了 {two['probes']} 条陈述；保留的改写平均 {mean} 条，"
                      f"不到下限的 {two['kept_rewrites']['below_min']} 条）", "",
                  "| 规则 | 加标记的比例 | 不带标记里不支持的 | 带标记里不支持的 | 不比 R0 差 |", "|---|---|---|---|---|"]
        for rule, c in two["candidates"].items():
            keeps = "" if rule == "R0" else ("是" if c.get("keeps") else "否")
            lines.append(f"| {rule} | {_pct(c['marked'])} | {_pct(c['unmarked_not_supported'])} | {_pct(c['marked_not_supported'])} | {keeps} |")
        lines += ["", f"选中：{two['chosen'] or '没有一条不比 R0 差，保留 R0'}", ""]
        if probes.get("task_ten"):
            lines += confirm_lines(probes["task_ten"], "C、D：")
    return lines


def confirm_lines(ten, title=""):
    lines = [f"## {title}任务十：确认（{ten['n']} 句，{ten['questions']} 道题；标记变了的 {ten['changed']} 句）", "",
             "| 范围 | 加标记的比例 R0 → 新 | 差 [95%] | 不带标记里不完全有据 R0 → 新 | 差 [95%] | 带标记里不完全有据 R0 → 新 | 主条件 | 副条件 | 判定 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for scope, p in ten["scopes"].items():
        v, iv = p["verdict"], p["intervals"]
        lines.append(f"| {ea.SYSTEM_SCOPES[scope]} | {_pct(p['marked_r0'])} → {_pct(p['marked_new'])} | {_pts(p['marked_diff'], iv.get('marked_diff'))} | "
                     f"{_pct(p['unmarked_not_supported_r0'])} → {_pct(p['unmarked_not_supported_new'])} | "
                     f"{_pts(p['unmarked_not_supported_diff'], iv.get('unmarked_not_supported_diff'))} | "
                     f"{_pct(p['marked_not_supported_r0'])} → {_pct(p['marked_not_supported_new'])} | "
                     f"{'过' if v['fewer_marks'] else '不过'} | {'过' if v['unmarked_as_reliable'] else '不过'} | "
                     f"{'标得更准：带标记的更少，不带标记的同样可靠' if v['passed'] else '不过，如实写'} |")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--claims", default="annotation/claims_full", help="task two's sheets")
    parser.add_argument("--claims-run", default=None, help="the run task two was drawn from (default: its sampling.json)")
    parser.add_argument("--system", default="annotation/system_check", help="task ten's sheets")
    parser.add_argument("--probes", default=None, help="stability_probe.py's output: judge C and D as well")
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args(argv)
    return report(args)


if __name__ == "__main__":
    sys.exit(main())
