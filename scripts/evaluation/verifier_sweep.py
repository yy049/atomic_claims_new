"""An NLI verifier that deletes sentences, against the gate at the same answer completeness (plan, 11-09, next
step 2; the opponents, the line and the judge were set before any result).

    python scripts/evaluation/verifier_sweep.py score [verifiers]   # GPU node, trust_eval: each sentence against each document
    python scripts/evaluation/verifier_sweep.py true                # GPU node, trust_eval: TRUE on the texts the thresholds leave
    python scripts/evaluation/verifier_sweep.py report              # anywhere (NLTK): <out dir>/report.json, report.md

The opponent: on each start (our generator as it is, the starts of posthoc.compare.ours: <ours> without its
"+gated"), every sentence of an answer as the risk reads it (posthoc._sentences: gap sentences out; on QAMPARI
"question + item"; the claim without citations and mark) is scored against each of the question's five documents
(main_table.format_document) and gets the best of the five; a sentence below the threshold goes, an answer with
none left is the refusal, and no sentence is marked (the model's own marks go too). The verifiers
(verifier_sweep.verifiers): DeBERTa-v3-large and TRUE as the gates' NLIService loads them (their entailment
probability), HHEM and AlignScore as verifiers.py runs them; a verifier that cannot be loaded is left out and said
so. The thresholds: verifier_sweep.thresholds, and 0 (nothing deleted).

The gate it is set against: the same start verified and deleted, without marks (<start>+delete); <start>+gated, with
marks, stands beside. Per scope (posthoc.SCOPES), training and verifier, the threshold is the one whose answer
completeness is the lowest of those at least the gate's; then the unsupported rate of the opponent minus the
gate's, by MiniCheck, the judge no verifier here is: reliably above 0 (the interval's lower end) in both trainings
is written "at the same answer completeness the gate leaves fewer unsupported sentences". TRUE's figures stand
beside (where TRUE is the opponent, it judges itself). The questions and draws are posthoc.report's.

Figures need no model: a kept sentence is a sentence of the answer as generated, which TRUE and MiniCheck already
judged (a sentence they have not is counted and stops the report). Only the answer completeness of the claim sets
(ELI5, ExpertQA) asks TRUE about the new texts; `true` asks it exactly as trust_eval does (its own
_run_nli_autoais, through trust_score.install_true_cache), for the pairs not in true_cache yet.
"""
import argparse
import asyncio
import json
import os
import random
import sys
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation.main_table import (KIND, TrueVerdicts, correctness, format_document, nltk_splitter,  # noqa: E402
                                           remove_citations)

OUT_DIR = "outputs_verifier_sweep"
NLI_NAMES = {"deberta": "deberta", "true": "t5_true"}       # verifier -> NLIService model name
CLAIM_SETS = tuple(d for d in posthoc.DATASETS if KIND.get(d, "cm") == "cm")


def trainings(cfg):
    """[(start, its gate without marks, with marks)] in the order of posthoc.compare.ours."""
    out = []
    for ours in cfg["posthoc"]["compare"]["ours"]:
        start = ours.split("+")[0]
        out.append((start, f"{start}+delete", ours))
    return out


KNOWN = ("deberta", "true", "hhem", "alignscore")


def verifier_names(names):
    """The verifiers asked for, checked: YAML reads an unquoted true as a boolean, not the name "true"."""
    bad = [n for n in names if not isinstance(n, str) or n not in KNOWN]
    if bad:
        raise ValueError(f"不认识的校验器 {bad}：只能是 {'、'.join(KNOWN)}（YAML 里 true 要写成 \"true\"）")
    return list(names)


def thresholds(cfg):
    return [0.0] + [float(t) for t in cfg["verifier_sweep"]["thresholds"]]


# ------------------------------------------------------------------ the units

def units(item, dataset, split, gap, hedge):
    """[(sentence as the risk reads it, the claim a verifier is asked about)] of an answer, [] for a refusal."""
    sentences = posthoc._sentences(item, dataset, split, gap)
    return [(sentence, claim) for sentence, (_, _, claim) in zip(sentences, posthoc.risk_pairs(item, sentences, hedge))]


def unmarked(sentence, hedge):
    return sentence.replace(" " + hedge, "").replace(hedge, "")


def kept_text(item, plain, dataset, sentences, keep, hedge):
    """The answer a verifier leaves: the kept sentences without marks (QAMPARI: the kept items, a list); the answer
    as scored with the fixed forms out when every sentence stays, so that it reads as the start does; None when
    none is left (the refusal)."""
    if sentences and all(keep):
        return plain["output"]
    kept = [unmarked(s, hedge) for s, k in zip(sentences, keep) if k]
    if not kept:
        return None
    if dataset == "qampari":
        items = [s[len(item["question"]) + 1:].strip() for s in kept]
        return ", ".join(items) + "."
    return " ".join(kept)


def keeps(scores, threshold):
    """Which sentences stay: the best of a sentence's document scores at least the threshold."""
    return [max(s) >= threshold for s in scores]


# ------------------------------------------------------------------ loading the starts

def start_items(cfg, roots, eval_labels):
    """({start: {set: {eval id: (item as generated, item as scored)}}}, {set: [partial-evidence ids]})."""
    run = cfg["posthoc"]["run"]
    groups = posthoc.question_groups(eval_labels)
    found = {}
    for start, _, _ in trainings(cfg):
        found[start] = {}
        for dataset in posthoc.DATASETS:
            path = posthoc.first_existing(roots, start, run, f"{dataset}.json")
            if path is None:
                raise FileNotFoundError(f"{start}/{run}/{dataset}.json 不在 {' '.join(roots)} 下")
            found[start][dataset] = {item["eval_id"]: (item, plain) for item, plain in posthoc.scored_items(os.path.dirname(path), dataset)}
    partial = {d: sorted(q for q in groups["partial"][d] if all(q in found[s][d] for s in found)) for d in posthoc.DATASETS}
    return found, partial


def score_path(out_dir, verifier, start, dataset):
    return os.path.join(out_dir, "scores", verifier, start, f"{dataset}.jsonl")


def read_scores(out_dir, verifier, start, dataset):
    """{eval id: [[score of each document] per sentence]}, None when the file is not there."""
    path = score_path(out_dir, verifier, start, dataset)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return {entry["id"]: entry["scores"] for entry in map(json.loads, f)}


# ------------------------------------------------------------------ score (cluster)

def scorer(verifier, cfg):
    """A function [(premise, claim)] -> [score]; None when the verifier cannot be loaded (said why)."""
    from scripts.evaluation import verifiers
    settings = cfg["verifiers"].get(verifier, {})
    try:
        if verifier == "hhem":
            model = verifiers.HHEM(settings)
            return lambda pairs: model(pairs, batch=settings.get("batch", 32))
        if verifier == "alignscore":
            model = verifiers.AlignScore(settings)
            return lambda pairs: model(pairs, batch=settings.get("batch", 32))
    except Exception as error:
        print(f"{verifier} 载入失败（{type(error).__name__}：{error}），这次不用它。", file=sys.stderr)
        return None
    raise ValueError(verifier)


def nli_scores(pairs, cfg):
    """{verifier: [score]} of DeBERTa and TRUE as the gates load them (entailment probabilities)."""
    from atomic.nli import NLIService

    async def run():
        nli = NLIService(cfg["nli"], {})
        try:
            found = []
            for start in range(0, len(pairs), 2048):
                found += await asyncio.gather(*(nli.score(p, c) for p, c in pairs[start:start + 2048]))
            return found
        finally:
            nli.close()
    verdicts = asyncio.run(run())
    return {verifier: [v[name]["score"] for v in verdicts] for verifier, name in NLI_NAMES.items()}


def write_scores(path, shape, values):
    """One score file: per question its sentences' scores against each document. `shape`: [(id, sentences, documents)]."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    position = 0
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for q, n, docs in shape:
            flat = values[position:position + n * docs]
            position += n * docs
            f.write(json.dumps({"id": q, "scores": [[round(x, 6) for x in flat[i * docs:(i + 1) * docs]] for i in range(n)]}) + "\n")
    if position != len(values):
        raise ValueError(f"{path}：{len(values)} 个分数，按句子和文档该有 {position} 个")
    os.replace(path + ".tmp", path)


def score(args, cfg):
    settings, hedge, gap = cfg["verifier_sweep"], cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg)
    wanted = verifier_names(args.names or settings["verifiers"])
    split = args.split or nltk_splitter()
    found, partial = start_items(cfg, args.trust, args.eval_labels)
    jobs = []                                  # (verifiers to do, start, set, [(id, sentences, documents)], pairs)
    for start in found:
        for dataset in posthoc.DATASETS:
            todo = [v for v in wanted if read_scores(args.out_dir, v, start, dataset) is None]
            if not todo:
                continue
            shape, pairs = [], []
            for q in partial[dataset]:
                item, plain = found[start][dataset][q]
                answer = [] if args.refusal(plain["output"]) else units(item, dataset, split, gap, hedge)
                docs = [format_document(doc) for doc in item["docs"]]
                shape.append((q, len(answer), len(docs)))
                pairs += [(doc, claim) for _, claim in answer for doc in docs]
            jobs.append((todo, start, dataset, shape, pairs))
    if not jobs:
        print("全部打过分了。")
        return 0
    started = time.time()
    nli = [v for v in NLI_NAMES if any(v in todo for todo, *_ in jobs)]
    if nli:                                    # the NLI models loaded once, for every pair of every job
        everything = [pair for todo, _, _, _, pairs in jobs if set(nli) & set(todo) for pair in pairs]
        scores, position = nli_scores(everything, cfg), 0
        for todo, start, dataset, shape, pairs in jobs:
            if set(nli) & set(todo):
                for verifier in nli:
                    if verifier in todo:
                        write_scores(score_path(args.out_dir, verifier, start, dataset), shape,
                                     scores[verifier][position:position + len(pairs)])
                position += len(pairs)
        print(f"DeBERTa、TRUE：{len(everything)} 对，{time.time() - started:.0f} 秒", flush=True)
    for verifier in dict.fromkeys(v for todo, *_ in jobs for v in todo if v not in NLI_NAMES):
        model = scorer(verifier, cfg)
        if model is None:
            continue
        started = time.time()
        for todo, start, dataset, shape, pairs in jobs:
            if verifier in todo:
                write_scores(score_path(args.out_dir, verifier, start, dataset), shape, model(pairs))
        print(f"{verifier}：{sum(len(j[4]) for j in jobs if verifier in j[0])} 对，{time.time() - started:.0f} 秒", flush=True)
    return 0


# ------------------------------------------------------------------ true (cluster)

def needed_pairs(cfg, found, partial, out_dir, split, refusal, known):
    """The (premise, claim) pairs TRUE is asked about for the claim sets' completeness that true_cache lacks."""
    from scripts.evaluation.trust_score import true_key
    hedge, gap = cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg)
    pairs = {}
    for verifier in verifier_names(cfg["verifier_sweep"]["verifiers"]):
        for start in found:
            for dataset in CLAIM_SETS:
                scores = read_scores(out_dir, verifier, start, dataset)
                if scores is None:
                    continue
                for q in partial[dataset]:
                    item, plain = found[start][dataset][q]
                    if refusal(plain["output"]):
                        continue
                    sentences = [s for s, _ in units(item, dataset, split, gap, hedge)]
                    for threshold in thresholds(cfg):
                        text = kept_text(item, plain, dataset, sentences, keeps(scores[q], threshold), hedge)
                        if text is None:
                            continue
                        premise = remove_citations(remove_citations(text))     # as main_table.correctness reads it
                        for claim in plain["answers"]:
                            key = true_key(premise, claim[0])
                            if key not in known and key not in pairs:
                                pairs[key] = (premise, claim[0])
    return list(pairs.values())


def true(args, cfg):
    from scripts.evaluation import trust_score
    problems = trust_score.check_scoring(cfg)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    cache_dir = os.path.join(args.trust[0], "true_cache", os.path.basename(cfg["trust"]["true_model"].rstrip("/")))
    known = TrueVerdicts(posthoc.judge_folders(args.trust, "true_cache", None)).known
    found, partial = start_items(cfg, args.trust, args.eval_labels)
    pairs = needed_pairs(cfg, found, partial, args.out_dir, args.split or nltk_splitter(), args.refusal, known)
    print(f"要问 TRUE 的新对：{len(pairs)}（缓存写到 {cache_dir}）", flush=True)
    if not pairs:
        return 0
    counts = trust_score.install_true_cache(cache_dir)
    import trust_eval.metrics as metrics
    settings = types.SimpleNamespace(autoais_model=cfg["trust"]["true_model"])
    started = time.time()
    for n, (premise, claim) in enumerate(pairs, 1):
        metrics._run_nli_autoais(premise, claim, settings)
        if n % 1000 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(pairs)}", flush=True)
    print(f"问了 {counts['asked']} 对、复用 {counts['reused']} 对，{time.time() - started:.0f} 秒", flush=True)
    return 0


# ------------------------------------------------------------------ report (anywhere)

def opponent_figures(item, plain, dataset, sentences, keep, true_judge, minicheck, refusal, hedge):
    """A question's figures (as posthoc.row_figures has them) once the verifier has deleted its sentences."""
    if refusal(plain["output"]):
        return posthoc.refused_figures()
    text = kept_text(item, plain, dataset, sentences, keep, hedge)
    if text is None:
        return posthoc.refused_figures()
    supported = [0] * len(plain["docs"][0]["answers_found"])
    for doc in plain["docs"]:
        supported = [a | b for a, b in zip(supported, doc["answers_found"])]
    ac = correctness({**plain, "output": text}, KIND.get(dataset, "cm"), true_judge, any(supported),
                     refusal(remove_citations(text)), supported)
    kept = [unmarked(s, hedge) for s, k in zip(sentences, keep) if k]
    found = posthoc.sentence_support(item, kept, true_judge, hedge)
    other = posthoc.sentence_support(item, kept, minicheck, hedge)
    return {"answered": 1, "ac": ac, "unjudged": found["unjudged"], "sentences": found["all"][1],
            "unmarked": found["unmarked"][1], **posthoc._support(found, ""), **posthoc._support(other, "_minicheck"),
            "unjudged_minicheck": other["unjudged"]}


def filtered(items, ids, scores, threshold, dataset, split, gap, hedge, true_judge, minicheck, refusal):
    """({eval id: figures}, [ids whose scores and sentences differ in number]) of one set of a start once the
    verifier at `threshold` has deleted its sentences. `items`: {eval id: (item as generated, item as scored)};
    `scores`: read_scores of the verifier, start and set."""
    out, short = {}, []
    for q in ids:
        item, plain = items[q]
        sentences = [s for s, _ in units(item, dataset, split, gap, hedge)] if not refusal(plain["output"]) else []
        if len(scores.get(q, [])) != len(sentences):
            short.append(q)
            continue
        out[q] = opponent_figures(item, plain, dataset, sentences, keeps(scores[q], threshold) if sentences else [],
                                  true_judge, minicheck, refusal, hedge)
    return out, short


def match(points, gate):
    """The threshold whose coverage is the lowest of those at least the gate's (ties: the higher threshold), or
    None when none reaches it. `points`: {threshold: scope measures}."""
    feasible = [t for t, m in points.items() if m["coverage"] >= gate - 1e-9]
    return min(feasible, key=lambda t: (points[t]["coverage"], -t)) if feasible else None


def line(spans):
    """(passed, why) by MiniCheck: in every training the opponent's unsupported rate minus the gate's reliably above 0."""
    if any(s["risk_minicheck"]["span"] is None for s in spans):
        return None, "MiniCheck 没判全"
    if all(s["risk_minicheck"]["span"][0] > 0 for s in spans):
        return True, "同样回答完整度下，闸门的无据率可靠地更低"
    return False, "没有可靠地更低"


def report(args, cfg):
    settings, hedge, gap, run = cfg["verifier_sweep"], cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg), cfg["posthoc"]["run"]
    split = args.split or nltk_splitter()
    true_judge = TrueVerdicts(posthoc.judge_folders(args.trust, "true_cache", None))
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    if not mc_folders:
        print("还没有 MiniCheck 的判定。", file=sys.stderr)
        return 1
    minicheck = TrueVerdicts(mc_folders)
    found, partial = start_items(cfg, args.trust, args.eval_labels)
    figures, problems = {}, []
    for start, gate, gated in trainings(cfg):
        for name in (gate, gated):
            figures[name] = {}
            for dataset in posthoc.DATASETS:
                result = posthoc.first_existing(args.trust, name, run, f"{dataset}.result.json")
                if result is None:
                    problems.append(f"{name}/{dataset} 还没打分")
                    continue
                figures[name][dataset], _ = posthoc.row_figures(os.path.dirname(result), dataset, true_judge, split, args.refusal,
                                                                hedge, gap, minicheck)
    done = {v for v in verifier_names(settings["verifiers"]) if all(read_scores(args.out_dir, v, s, d) is not None for s in found for d in posthoc.DATASETS)}
    left_out = [v for v in verifier_names(settings["verifiers"]) if v not in done]
    for verifier in sorted(done):
        for start in found:
            for dataset in posthoc.DATASETS:
                scores = read_scores(args.out_dir, verifier, start, dataset)
                for threshold in thresholds(cfg):
                    name = f"{start}+{verifier}@{threshold:.2f}"
                    figures.setdefault(name, {})[dataset], short = filtered(found[start][dataset], partial[dataset], scores, threshold, dataset,
                                                                            split, gap, hedge, true_judge, minicheck, args.refusal)
                    problems += [f"{verifier}/{start}/{dataset}/{q}：分数和句子数对不上" for q in short]
    short = sum(f["unjudged"] + f["unjudged_minicheck"] for rows in figures.values() for by_id in rows.values() for f in by_id.values())
    if true_judge.missing:
        problems.append(f"{true_judge.missing} 条 TRUE 判定不在缓存里（先跑 true）")
    if short:
        problems.append(f"{short} 句没有 TRUE 或 MiniCheck 的判定")
    if problems:
        print("不能出表：" + "；".join(dict.fromkeys(problems[:20])), file=sys.stderr)
        return 1
    rng = random.Random(cfg["posthoc"]["seed"])
    draws = [{d: [rng.randrange(len(partial[d])) for _ in partial[d]] for d in posthoc.DATASETS} for _ in range(args.resamples)]
    out = {"questions": {d: len(partial[d]) for d in posthoc.DATASETS}, "verifiers": sorted(done), "left_out": left_out,
           "resamples": args.resamples, "scopes": {}}
    for scope, datasets in posthoc.SCOPES:
        entry = {"gates": {}, "verifiers": {}}
        for start, gate, gated in trainings(cfg):
            entry["gates"][start] = {name: posthoc.scope_measure({d: [figures[name][d][q] for q in partial[d]] for d in datasets}, datasets)
                                     for name in (gate, gated)}
        for verifier in sorted(done):
            rows, spans = [], []
            for start, gate, gated in trainings(cfg):
                points = {t: posthoc.scope_measure({d: [figures[f"{start}+{verifier}@{t:.2f}"][d][q] for q in partial[d]] for d in datasets}, datasets)
                          for t in thresholds(cfg)}
                gate_m = entry["gates"][start][gate]
                chosen = match(points, gate_m["coverage"])
                reached = chosen is not None
                chosen = chosen if reached else 0.0         # not even deleting nothing reaches the gate's completeness
                name = f"{start}+{verifier}@{chosen:.2f}"
                vs_gate = posthoc.difference_spans(figures, name, gate, partial, datasets, draws)
                vs_gated = posthoc.difference_spans(figures, name, gated, partial, datasets, draws)
                spans.append(vs_gate)
                at = {}
                for fixed in settings.get("also", []):      # descriptive: the verifier at its own decision point
                    other = f"{start}+{verifier}@{float(fixed):.2f}"
                    found_at = posthoc.difference_spans(figures, other, gate, partial, datasets, draws)
                    at[f"{float(fixed):.2f}"] = {"measures": points[float(fixed)],
                                                 "vs_gate": {k: found_at[k] for k in ("coverage", "risk", "risk_minicheck")}}
                rows.append({"start": start, "threshold": chosen, "reached": reached, "measures": points[chosen], "gate": gate_m, "at": at,
                             "vs_gate": {k: vs_gate[k] for k in ("coverage", "risk", "risk_minicheck", "risk_all_minicheck")},
                             "vs_gated": {k: vs_gated[k] for k in ("coverage", "risk", "risk_minicheck")},
                             "sweep": {f"{t:.2f}": {k: points[t][k] for k in ("answered", "coverage", "risk", "risk_minicheck")} for t in points}})
            passed, why = line(spans) if all(r["reached"] for r in rows) else (None, "不删也到不了闸门的回答完整度，不能在同样完整度下比")
            entry["verifiers"][verifier] = {"trainings": rows, "passed": passed, "why": why,
                                            "self_judged_by_true": verifier == "true"}
        out["scopes"][scope] = entry
    lines = report_lines(out)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _num(value):
    return "—" if value is None else f"{value:.1f}"


def _span(entry):
    return "—" if entry["span"] is None else f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


NAMES = {"deberta": "DeBERTa-v3-large", "true": "TRUE（T5-xxl）", "hhem": "HHEM-2.1-Open", "alignscore": "AlignScore-large"}


def report_lines(out):
    lines = ["# NLI 校验器删句子，对闸门（scripts/evaluation/verifier_sweep.py 生成，不要手改）", "",
             f"部分证据 {sum(out['questions'].values())} 题，重抽样 {out['resamples']} 次。对手的阈值取回答完整度不低于闸门（只删、不加标记）"
             "里最低的一个；判定看 MiniCheck 判的无据率（对手减闸门），两次训练区间下界都 > 0 才过。判法见计划 11-09。", ""]
    if out["left_out"]:
        lines += [f"这次没有的校验器：{'、'.join(out['left_out'])}", ""]
    for scope, entry in out["scopes"].items():
        lines += [f"## {scope}", "", "| 校验器 | 训练 | 阈值 | 回答完整度：它 / 闸门 | 作答率：它 / 闸门 | 无据率差 MiniCheck | 无据率差 TRUE | "
                  "回答完整度差 | 对加标记的闸门：无据率差 MiniCheck | 判定 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for verifier, v in entry["verifiers"].items():
            for n, row in enumerate(v["trainings"]):
                m, g = row["measures"], row["gate"]
                verdict = ("过" if v["passed"] else "不过" if v["passed"] is False else "—") + f"（{v['why']}）" if n == 0 else ""
                true_note = "（自判）" if v["self_judged_by_true"] else ""
                lines.append(f"| {NAMES.get(verifier, verifier)} | {row['start']} | {row['threshold']:.2f} | {_num(m['coverage'])} / {_num(g['coverage'])} | "
                             f"{_num(m['answered'])} / {_num(g['answered'])} | {_span(row['vs_gate']['risk_minicheck'])} | "
                             f"{_span(row['vs_gate']['risk'])}{true_note} | {_span(row['vs_gate']['coverage'])} | "
                             f"{_span(row['vs_gated']['risk_minicheck'])} | {verdict} |")
        lines.append("")
        fixed = [(v, row) for v, ve in entry["verifiers"].items() for row in ve["trainings"] if row.get("at")]
        if fixed:
            lines += [f"{scope}：校验器在自己的默认阈值上（只报不判，不改上面的判定）", "",
                      "| 校验器 | 训练 | 阈值 | 回答完整度：它 / 闸门 | 回答完整度差 | 无据率差 MiniCheck | 无据率差 TRUE |", "|---|---|---|---|---|---|---|"]
            for verifier, row in fixed:
                for threshold, a in row["at"].items():
                    lines.append(f"| {NAMES.get(verifier, verifier)} | {row['start']} | {threshold} | {_num(a['measures']['coverage'])} / "
                                 f"{_num(row['gate']['coverage'])} | {_span(a['vs_gate']['coverage'])} | {_span(a['vs_gate']['risk_minicheck'])} | "
                                 f"{_span(a['vs_gate']['risk'])} |")
            lines.append("")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("score", "true", "report"))
    parser.add_argument("names", nargs="*", help="score: these verifiers only (default verifier_sweep.verifiers)")
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are scored; the first that has a file wins")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    args.refusal = posthoc.refusal_reader(cfg)
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    return {"score": score, "true": true, "report": report}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
