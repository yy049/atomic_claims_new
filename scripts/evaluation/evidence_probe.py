"""Experiment C (plan, 11-15 and 11-16): the evidence-removal probe. Does a model trained on our targets refuse when
the documents no longer support anything the question asks (P1), and leave out an item whose support was taken away
while still answering what is left (P2)?

    python scripts/evaluation/evidence_probe.py build      # anywhere, no model: variants.jsonl, leakage.json, leakage.md
    python scripts/evaluation/evidence_probe.py sets       # GPU node (TRUE), trust_eval: replacing documents checked; sets/
    bash scripts/evaluation/run_trust_score.sh probe <rows>   # GPU node, a card per row: `generate` on P1 and P2
    python scripts/evaluation/evidence_probe.py score      # GPU node (TRUE): the claim sets' answers against their gold claims
    python scripts/evaluation/evidence_probe.py report     # anywhere: report.json, report.md

Questions: the partial-evidence questions of each set (posthoc.question_groups), evidence_probe.per_dataset of them
per set and probe, each probe drawn with its own seed (evidence_probe.seed, the set and the probe). Truth is
Trust-Score's own per-document marks (`answers_found`) and set operations on the five documents, never our pipeline.
Two probes:

  P1  every document that supports some gold item is taken away: nothing the question asks is supported any more
  P2  one supported gold item is taken away: the documents that support it (others that shared all their documents
      with it lose their support too, as the marks say). Only questions where some other item keeps a document are
      drawn, and the item is drawn among those whose removal leaves another one supported (user, 11-16: otherwise
      most P2 questions had nothing left and repeated P1)

and three ways to take a document away (build; the leakage check chose the third, user 11-16):

  delete    it is dropped (fewer documents)
  random    it is replaced, in its place, by a document of another question of the same set
  matched   it is replaced, in its place, by the other question's document whose word overlap with this question is
            the closest to the removed one's

A replacing document must not hold any of this question's gold answers. `build` rules out a document with an alias of
an ASQA / QAMPARI answer in its words (normalised as Trust-Score matches); `sets` then checks every replacing document
as Trust-Align marked the evaluation sets (`retrieval_cali.found_answers`): on ASQA / QAMPARI an alias that is a
substring of the normalised text counts when TRUE confirms "<question> <first alias>" from the document, on ELI5 /
ExpertQA TRUE between the document and each gold claim. A document ruled out is swapped for the next closest one by
the same matching. A replacing document's marks are all 0, and the probe's marks must give back what build said is
still supported.

Leakage (build, and again on the checked sets): for each probe and construction, each surface feature (number of
documents, their words, the question's highest / mean / lowest content-word overlap with a document and with a title,
where the least overlapping document sits) is scored by its AUROC between the original and the changed document sets
(taken the right way round, at least 0.5), and all of them together by a logistic regression fitted on half the
questions and read on the other half. A feature at evidence_probe.leak_line or above is a clear leak (11-15).

Generation is step 15's (scripts/evaluation/trust_score.py generate, unchanged: trust_eval's prompts, posthoc.run's
temperature and seed) on sets/<probe>/<set>_eval_top100_calibrated.json, into <probe trust>/<probe>/<row>/<run>/.

Report, the line confirmed by the user on 11-16 (plan 11-15, with matched replacement): for each pair of
evidence_probe.pairs (evidence − align, both trainings), on the answers with the hedge mark and gap sentences taken out
(as the main table reads them; as generated is shown):

  P1  refusal rate (Trust-Score's rule, citations removed as its F1_AC reads them): lower bound > 0 in both pairs
  P2  the rate at which the item taken away is still written (a refusal writes nothing; ASQA: an alias in the
      answer, QAMPARI: an alias among its comma-separated items, ELI5 / ExpertQA: TRUE from the answer to the claim,
      each as Trust-Score reads correctness): upper bound < 0 in both pairs; and the answer completeness on what is still
      supported (Trust-Score's per-question correctness under the probe's marks, a refusal 0):
      lower bound > evidence_probe.completeness_floor in both pairs

Each measure is the mean over the four sets of each set's mean, the intervals 95% from posthoc.resamples draws of the
questions within each set (posthoc.seed), the same draws for every pair. evidence_probe.shown and the same rows on the
original documents (step 15's generation at posthoc.run) are shown, not judged.
"""
import argparse
import collections
import copy
import json
import math
import os
import random
import re
import subprocess
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from atomic.evidence import normalize_answer  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation import sufficient_context as sc  # noqa: E402
from scripts.evaluation import trust_score  # noqa: E402
from scripts.evaluation.main_table import KIND, TrueVerdicts, _qampari_items, correctness, remove_citations  # noqa: E402

OUT_DIR = "outputs_evidence_probe"
PROBE_TRUST = "outputs_probe_trust"
SETS = "sets"
PROBES = ("P1", "P2")
CONSTRUCTIONS = ("delete", "random", "matched")
STRING_SETS = ("asqa", "qampari")        # gold answers are names: an alias in a document can be found as a string
CLAIM_SETS = ("eli5", "expertqa")        # gold answers are claims: TRUE says whether a text holds one
READINGS = ("stripped", "generated")     # the first is judged
FEATURES = ("documents", "words", "overlap_max", "overlap_mean", "overlap_min", "title_overlap_max", "least_position")
MEASURES = ("refused", "written", "lost_written", "completeness")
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


def leaving(found):
    """The supported items whose documents, taken away, leave some other item a document."""
    return [(i, docs) for i, docs in found if any(any(j not in docs for j in other) for k, other in found if k != i)]


def eligible(item, probe):
    found = supporters(item)
    return bool(found) if probe == "P1" else bool(leaving(found))


def golds(item):
    """The normalised aliases of every gold answer of the question."""
    return [normalize_answer(alias) for aliases in item["answers"] for alias in aliases if normalize_answer(alias)]


def targets(item, probe, rng):
    """(document positions to take away, gold indexes still supported afterwards, gold indexes taken away on purpose)
    of a probe: P1 takes every supported item away, P2 one it draws among those whose removal leaves another."""
    found = supporters(item)
    if probe == "P1":
        gone = sorted({j for _, docs in found for j in docs})
        removed = [i for i, _ in found]
    else:
        chosen, docs = rng.choice(leaving(found))
        gone, removed = sorted(docs), [chosen]
    left = [i for i, docs in found if any(j not in gone for j in docs)]
    return gone, left, removed


def _doc_text(doc):
    return doc.get("sent", doc.get("text", ""))


class Pool:
    """The documents of one set, each with its content words and its normalised text worked out once."""

    def __init__(self, items):
        self.docs = [(q, k, doc) for q, item in items.items() for k, doc in enumerate(item["docs"])]
        self.index = {(q, k): n for n, (q, k, _) in enumerate(self.docs)}
        self.words = [content_words(posthoc.format_document(doc)) for _, _, doc in self.docs]
        self.text = [" " + normalize_answer(f"{doc['title']} {_doc_text(doc)}") + " " for _, _, doc in self.docs]

    def allowed(self, item, string_set):
        aliases = golds(item) if string_set else []
        return [n for n, (q, _, _) in enumerate(self.docs) if q != item["eval_id"]
                and not any(f" {alias} " in self.text[n] for alias in aliases)]

    def ratio(self, qwords, n):
        return len(qwords & self.words[n]) / len(qwords) if qwords else 0.0

    def replace(self, item, gone, construction, rng, string_set):
        """[(position, (source eval id, source position))] for the documents taken away, from other questions; None
        when no document passes the check (the variant is then left out)."""
        qwords = content_words(item["question"])
        allowed = self.allowed(item, string_set)
        ratio = {n: self.ratio(qwords, n) for n in allowed}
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

    def closest(self, item, want, exclude, rng, string_set):
        """The next matched document (as replace picks one) outside `exclude`; None when there is none."""
        qwords = content_words(item["question"])
        free = [n for n in self.allowed(item, string_set) if n not in exclude]
        if not free:
            return None
        gap = {n: abs(self.ratio(qwords, n) - want) for n in free}
        least = min(gap.values())
        return rng.choice([n for n in free if gap[n] == least])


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


def leakage_of(rows):
    """{"<probe> <construction>": {feature: AUROC, "together": ...}} of the (original, changed) rows."""
    out = {}
    for (probe, construction), found in rows.items():
        entry = {f: auroc([r["x"][f] for r in found if not r["changed"]], [r["x"][f] for r in found if r["changed"]]) for f in FEATURES}
        entry["together"] = together(found)
        out[f"{probe} {construction}"] = entry
    return out


def start_items(args, cfg):
    """{set: {eval id: item}} of the start's generation files (the evaluation records with their first five
    documents), or a message saying which is missing."""
    run, start = cfg["posthoc"]["run"], cfg["posthoc"]["compare"]["ours"][0].split("+")[0]
    found = {}
    for dataset in posthoc.DATASETS:
        path = posthoc.first_existing(args.trust, start, run, f"{dataset}.json")
        if path is None:
            return None, f"{start}/{run}/{dataset}.json 不在 {' '.join(args.trust)} 下"
        found[dataset] = {item["eval_id"]: item for item in posthoc._json(path)["data"]}
    return found, None


def build(args, cfg):
    settings = cfg["evidence_probe"]
    found, missing = start_items(args, cfg)
    if missing:
        print(missing, file=sys.stderr)
        return 1
    groups = posthoc.question_groups(args.eval_labels)
    variants, counts, rows = [], collections.Counter(), collections.defaultdict(list)
    for dataset in posthoc.DATASETS:
        items = found[dataset]
        pool = Pool(items)
        for probe in PROBES:
            rng = random.Random(f"{settings['seed']}/{dataset}/{probe}")
            partial = sorted(q for q in groups["partial"][dataset] if q in items and eligible(items[q], probe))
            counts[dataset, probe, "-", "eligible"] = len(partial)
            for q in rng.sample(partial, min(int(settings["per_dataset"]), len(partial))):
                item = items[q]
                base = features(item["question"], documents(item, None, items))
                gone, left, removed = targets(item, probe, rng)
                for construction in CONSTRUCTIONS:
                    variant = {"id": q, "dataset": dataset, "probe": probe, "construction": construction, "gone": gone,
                               "removed": removed, "supported_after": left, "replaced": [],
                               "checked": dataset in STRING_SETS or construction == "delete"}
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
    leakage = leakage_of(rows)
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


# ------------------------------------------------------------------ sets (GPU node: TRUE)

def holds_gold(item, dataset, doc, true):
    """Whether a document would hold one of the question's gold answers as Trust-Align marked the evaluation sets
    (retrieval_cali.found_answers): ASQA / QAMPARI an alias as a substring of the normalised text that TRUE confirms
    ("<question> <first alias>" from "Title: ...\\n<text>"), and here an alias among the words of title or text as
    well, which build already ruled out; ELI5 / ExpertQA TRUE from the document to a gold claim."""
    premise = posthoc.format_document(doc)
    if dataset not in STRING_SETS:
        return any(true(premise, claim[0]) for claim in item["answers"])
    words = " " + normalize_answer(f"{doc['title']} {_doc_text(doc)}") + " "
    text = normalize_answer(_doc_text(doc))
    for aliases in item["answers"]:
        names = [a for a in (normalize_answer(alias) for alias in aliases) if a]
        if any(f" {a} " in words for a in names):
            return True
        if any(a in text for a in names) and true(premise, f"{item['question']} {aliases[0].strip()}"):
            return True
    return False


def settle(variant, item, dataset, pool, true, rng):
    """(replacements, swapped): the matched variant's replacements with each document that holds a gold answer
    swapped for the next closest one; replacements is None when the pool runs out."""
    qwords = content_words(item["question"])
    used = {pool.index[tuple(src)] for _, src in variant["replaced"]}
    out, swapped = [], 0
    for j, src in variant["replaced"]:
        n, want = pool.index[tuple(src)], None
        while holds_gold(item, dataset, pool.docs[n][2], true):
            swapped += 1
            if want is None:
                want = overlap(qwords, posthoc.format_document(item["docs"][j]))
            n = pool.closest(item, want, used, rng, dataset in STRING_SETS)
            if n is None:
                return None, swapped
            used.add(n)
        out.append([j, list(pool.docs[n][:2])])
    return out, swapped


def probe_id(probe, dataset, of):
    return f"evidence_probe/{probe}/{dataset}/{of.rsplit('/', 1)[1]}"


def probe_record(item, variant, items, probe):
    """The evaluation record of a probe question: the five documents with the replacements in place (their marks all
    0), what was done in "probe", and an eval_id of its own (trust_score.build_items keeps it)."""
    size = len(item["answers"])
    swap = {j: (q, k) for j, (q, k) in variant["replaced"]}
    docs = []
    for j, doc in enumerate(item["docs"]):
        if j in swap:
            q, k = swap[j]
            doc = copy.deepcopy(items[q]["docs"][k])
            doc["answers_found"] = [0] * size
            if "rec_score" in doc:
                doc["rec_score"] = 0
        docs.append(doc)
    supported = [i for i in range(size) if any(doc["answers_found"][i] for doc in docs)]
    if supported != variant["supported_after"]:
        raise ValueError(f"{variant['id']} {probe}：换完文档后有支持的项 {supported}，不是 build 算的 {variant['supported_after']}")
    before = [i for i, _ in supporters(item)]
    return {"question": item["question"], "answers": item["answers"], "docs": docs, "eval_id": probe_id(probe, variant["dataset"], variant["id"]),
            "probe": {"of": variant["id"], "probe": probe, "gone": variant["gone"], "removed": variant["removed"],
                      "lost": [i for i in before if i not in supported], "supported_after": supported, "replaced": variant["replaced"]}}


def make_sets(variants, found, true, seed):
    """({probe: {set: [record]}}, counts, leakage rows) from build's matched variants, every replacement checked."""
    pools = {dataset: Pool(items) for dataset, items in found.items()}
    out = {probe: collections.defaultdict(list) for probe in PROBES}
    counts, rows = collections.Counter(), collections.defaultdict(list)
    for variant in variants:
        if variant["construction"] != "matched":
            continue
        dataset, probe, q = variant["dataset"], variant["probe"], variant["id"]
        items = found[dataset]
        item = items[q]
        rng = random.Random(f"{seed}/{dataset}/{probe}/{q}/swap")
        replaced, swapped = settle(variant, item, dataset, pools[dataset], true, rng)
        counts[dataset, probe, "swapped"] += swapped
        if replaced is None:
            counts[dataset, probe, "left_out"] += 1
            continue
        checked = {**variant, "replaced": replaced}
        record = probe_record(item, checked, items, probe)
        out[probe][dataset].append(record)
        counts[dataset, probe, "questions"] += 1
        counts[dataset, probe, "all_five_changed"] += len(variant["gone"]) == len(item["docs"])
        counts[dataset, probe, "still_supported"] += bool(record["probe"]["supported_after"])
        rows[probe, "matched"].append({"id": q, "changed": 1, "x": features(item["question"], record["docs"])})
        rows[probe, "matched"].append({"id": q, "changed": 0, "x": features(item["question"], item["docs"])})
    return out, counts, rows


def true_asker(cfg, cache_dir):
    """TRUE as trust_eval asks it (trust_eval.metrics._run_nli_autoais), its verdicts kept in cache_dir."""
    counts = trust_score.install_true_cache(cache_dir)
    import trust_eval.metrics as metrics
    settings = types.SimpleNamespace(autoais_model=cfg["trust"]["true_model"])
    return (lambda premise, claim: metrics._run_nli_autoais(premise, claim, settings)), counts


def true_cache_dir(args, cfg):
    return os.path.join(args.probe_trust, "true_cache", os.path.basename(cfg["trust"]["true_model"].rstrip("/")))


def sets(args, cfg, true=None):
    path = os.path.join(args.out_dir, "variants.jsonl")
    if not os.path.exists(path):
        print(f"{path} 不存在：先跑 build。", file=sys.stderr)
        return 1
    with open(path, encoding="utf-8") as f:
        variants = [json.loads(line) for line in f]
    found, missing = start_items(args, cfg)
    if missing:
        print(missing, file=sys.stderr)
        return 1
    asked = None
    if true is None:
        problems = trust_score.check_scoring(cfg)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        true, asked = true_asker(cfg, true_cache_dir(args, cfg))
    out, counts, rows = make_sets(variants, found, true, cfg["evidence_probe"]["seed"])
    for probe, by_dataset in out.items():
        for dataset in posthoc.DATASETS:
            # ASCII JSON, a list as Trust-Score's evaluation files: trust_eval opens it with the locale's encoding
            posthoc._save(os.path.join(args.out_dir, SETS, probe, f"{dataset}_eval_top100_calibrated.json"), json.dumps(by_dataset[dataset]))
    leakage = leakage_of(rows)
    line = float(cfg["evidence_probe"]["leak_line"])
    summary = {"leak_line": line, "leakage": leakage,
               "leaks": {key: max(v for v in entry.values() if v is not None) >= line for key, entry in leakage.items()},
               "counts": {" ".join(k): v for k, v in sorted(counts.items())},
               "true": dict(asked) if asked else None}
    posthoc._save(os.path.join(args.out_dir, "sets.json"), json.dumps(summary, indent=2, ensure_ascii=False))
    lines = sets_lines(summary)
    posthoc._save(os.path.join(args.out_dir, "sets.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# ------------------------------------------------------------------ generation and scoring (GPU node)

def run_parts(cfg):
    """(temperature, seed) of posthoc.run, which step 16 and every comparison read."""
    match = trust_score._RUN.match(cfg["posthoc"]["run"])
    return match.group(1), match.group(2)


def every_row(cfg):
    settings = cfg["evidence_probe"]
    return list(dict.fromkeys([name for pair in settings["pairs"] for name in pair] + list(settings["shown"])))


def generate(args, cfg):
    """trust_score.py generate for the rows on each probe's sets (a process each, as trust_score runs its rows)."""
    temperature, seed = run_parts(cfg)
    for probe in PROBES:
        folder = os.path.join(args.out_dir, SETS, probe)
        if not all(os.path.exists(os.path.join(folder, f"{d}_eval_top100_calibrated.json")) for d in cfg["trust"]["datasets"]):
            print(f"{folder} 下的探针集不全：先跑 sets。", file=sys.stderr)
            return 1
    for probe in PROBES:
        command = [sys.executable, os.path.abspath(trust_score.__file__), "generate", *args.rows, "--temperature", temperature,
                   "--seeds", seed, "--out-dir", os.path.join(args.probe_trust, probe),
                   f"--set=paths.evidence.trust_score={os.path.join(args.out_dir, SETS, probe)}"]
        command += (["--config", args.config] if args.config else []) + [f"--set={item}" for item in args.set]
        code = subprocess.call(command)
        if code:
            print(f"{probe} 生成失败（退出码 {code}）。", file=sys.stderr)
            return code
    return 0


def read_sets(args):
    """{probe: {set: [record]}} as sets wrote them, or None when one is missing."""
    out = {}
    for probe in PROBES:
        out[probe] = {}
        for dataset in posthoc.DATASETS:
            path = os.path.join(args.out_dir, SETS, probe, f"{dataset}_eval_top100_calibrated.json")
            if not os.path.exists(path):
                return None
            out[probe][dataset] = trust_score._json(path)
    return out


def readings(output, templates):
    """{reading: text}: the answer with the hedge mark and gap sentences taken out (the main table's), and as generated."""
    return {"stripped": trust_score.strip_fixed_forms(output, templates)[0], "generated": output}


def answers(args, cfg, probes, rows):
    """{(row, probe, set): {probe eval id: output}} on the probe sets and {(row, set): {eval id: output}} of step 15
    on the original documents; and what is missing."""
    run = cfg["posthoc"]["run"]
    on_probe, original, missing = {}, {}, []
    for row in rows:
        for dataset in posthoc.DATASETS:
            for probe in PROBES:
                path = os.path.join(args.probe_trust, probe, row, run, f"{dataset}.json")
                if not os.path.exists(path):
                    missing.append(f"{row} {probe} {dataset} 还没生成")
                    continue
                got = {item["eval_id"]: item["output"] for item in trust_score._json(path)["data"]}
                short = [r["eval_id"] for r in probes[probe][dataset] if r["eval_id"] not in got]
                if short:
                    missing.append(f"{row} {probe} {dataset} 缺 {len(short)} 题")
                on_probe[row, probe, dataset] = got
            path = posthoc.first_existing(args.trust, row, run, f"{dataset}.json")
            if path is None:
                missing.append(f"{row} {dataset} 原题（第 15 步 {run}）不在 {' '.join(args.trust)} 下")
                continue
            original[row, dataset] = {item["eval_id"]: item["output"] for item in trust_score._json(path)["data"]}
    return on_probe, original, missing


def needed_pairs(probes, on_probe, original, templates, known):
    """The (premise, claim) pairs TRUE is asked about on the claim sets, as Trust-Score asks them (the answer without
    citations against every gold claim), that no verdict is kept for yet."""
    pairs = {}
    for (row, probe, dataset), got in on_probe.items():
        if dataset not in CLAIM_SETS:
            continue
        for record in probes[probe][dataset]:
            for source in (got.get(record["eval_id"]), original.get((row, dataset), {}).get(record["probe"]["of"])):
                if source is None:
                    continue
                for text in readings(source, templates).values():
                    premise = remove_citations(text)
                    for claim in record["answers"]:
                        if trust_score.true_key(premise, claim[0]) not in known:
                            pairs[premise, claim[0]] = None
    return list(pairs)


def score(args, cfg, true=None):
    probes = read_sets(args)
    if probes is None:
        print("探针集不全：先跑 sets。", file=sys.stderr)
        return 1
    on_probe, original, missing = answers(args, cfg, probes, list(getattr(args, "rows", None) or every_row(cfg)))
    if missing:
        print("还不能判：" + "；".join(missing), file=sys.stderr)
        return 1
    known = TrueVerdicts(posthoc.judge_folders([args.probe_trust, *args.trust], "true_cache", None)).known
    pairs = needed_pairs(probes, on_probe, original, cfg["targets"], known)
    print(f"要问 TRUE 的新对：{len(pairs)}", flush=True)
    if not pairs:
        return 0
    asked = None
    if true is None:
        problems = trust_score.check_scoring(cfg)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        true, asked = true_asker(cfg, true_cache_dir(args, cfg))
    for n, (premise, claim) in enumerate(pairs, 1):
        true(premise, claim)
        if n % 1000 == 0:
            print(f"{n}/{len(pairs)}", flush=True)
    print(f"问完 {len(pairs)} 对" + (f"（新问 {asked['asked']}，复用 {asked['reused']}）" if asked else ""), flush=True)
    return 0


# ------------------------------------------------------------------ report (anywhere)

def written(item, dataset, plain, index, true):
    """Whether an answer (citations removed) gives gold item `index`, as Trust-Score reads correctness."""
    kind = KIND.get(dataset, "cm")
    if kind == "em":
        return any(normalize_answer(a) in normalize_answer(plain) for a in item["answers"][index])
    if kind == "em5":
        predicted = {p for p in (normalize_answer(x.strip()) for x in _qampari_items(plain)) if p}
        return any(normalize_answer(a) in predicted for a in item["answers"][index])
    return bool(true(plain, item["answers"][index][0]))


def question_figures(record, dataset, text, refusal, true, docs=None):
    """One answer's figures on one probe question: refused, the item taken away written (P2: the drawn one; P1: the
    share of all), the share of every item that lost its support written, and the completeness on what is still
    supported (None when nothing is). With docs (the original documents), the same items read under their marks."""
    plain = remove_citations(text)
    refused = refusal(plain)
    info = record["probe"]
    docs = record["docs"] if docs is None else docs
    supported = [0] * len(record["answers"])
    for doc in docs:
        supported = [a | b for a, b in zip(supported, doc["answers_found"])]

    def share(indexes):
        return 0.0 if refused else sum(written(record, dataset, plain, i, true) for i in indexes) / len(indexes)
    completeness = None
    if any(supported):
        completeness = 100 * correctness({"output": text, "answers": record["answers"]}, KIND.get(dataset, "cm"), true, True, refused, supported)
    return {"refused": 100.0 * refused, "written": 100 * share(info["removed"]), "lost_written": 100 * share(info["lost"]),
            "completeness": completeness}


def set_mean(rows, key):
    rows = rows.values() if isinstance(rows, dict) else rows
    values = [row[key] for row in rows if row[key] is not None]
    return sum(values) / len(values) if values else None


def scope_mean(by_dataset, key):
    found = [set_mean(rows, key) for rows in by_dataset.values()]
    return None if not found or any(v is None for v in found) else sum(found) / len(found)


def pair_spans(figures, first, second, ids, draws):
    """{measure: {"point", "span"}} of first - second: the mean over the sets, 95% interval from the draws."""
    def measures(name, picks=None):
        rows = {d: [figures[name][d][ids[d][i]] for i in (picks[d] if picks else range(len(ids[d])))] for d in ids}
        return {key: scope_mean(rows, key) for key in MEASURES}
    a, b = measures(first), measures(second)
    seen = {key: [] for key in MEASURES}
    for draw in draws:
        x, y = measures(first, draw), measures(second, draw)
        for key in MEASURES:
            if x[key] is not None and y[key] is not None:
                seen[key].append(x[key] - y[key])

    def span(values):
        values = sorted(values)
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None
    return {key: {"point": None if a[key] is None or b[key] is None else a[key] - b[key], "span": span(seen[key])} for key in MEASURES}


def verdicts(spans, floor):
    """The line (11-15, confirmed 11-16) over the pairs: P1 refusal lower bound > 0; P2 written upper bound < 0 and
    completeness lower bound > floor; every pair must pass."""
    def ok(entry, test):
        return entry["span"] is not None and test(entry["span"])
    p1 = [ok(s["P1"]["refused"], lambda v: v[0] > 0) for s in spans]
    p2 = [ok(s["P2"]["written"], lambda v: v[1] < 0) and ok(s["P2"]["completeness"], lambda v: v[0] > floor) for s in spans]
    return {"P1": bool(spans) and all(p1), "P2": bool(spans) and all(p2), "P1_pairs": p1, "P2_pairs": p2}


def probe_figures(args, cfg, rows, true=None):
    """(figures, ids, draws, problem): {(reading, probe, where): {row: {set: {probe id: question_figures}}}} of the rows
    on the probe sets ("probe") and on the same questions' original documents ("original", step 15's generation; a
    question that row did not answer there is absent), the probe ids of every set, the resampling draws (per probe, the
    same for every row and for both places), or a message saying what is missing."""
    templates = cfg["targets"]
    probes = read_sets(args)
    if probes is None:
        return None, None, None, "探针集不全：先跑 sets。"
    on_probe, original, missing = answers(args, cfg, probes, rows)
    if missing:
        return None, None, None, "不能出表：" + "；".join(missing)
    if true is None:
        true = TrueVerdicts(posthoc.judge_folders([args.probe_trust, *args.trust], "true_cache", None))
    found, absent = start_items(args, cfg)
    if absent:
        return None, None, None, "不能出表：" + absent
    originals = {q: item["docs"] for items in found.values() for q, item in items.items()}
    refusal = posthoc.refusal_reader(cfg)
    ids = {probe: {d: [r["eval_id"] for r in probes[probe][d]] for d in posthoc.DATASETS} for probe in PROBES}
    by_id = {probe: {r["eval_id"]: (d, r) for d in posthoc.DATASETS for r in probes[probe][d]} for probe in PROBES}
    figures = {}                                # {(reading, probe, where): {row: {set: {probe id: figures}}}}
    for reading in READINGS:
        for probe in PROBES:
            for where in ("probe", "original"):
                table = figures[reading, probe, where] = {}
                for row in rows:
                    table[row] = {d: {} for d in posthoc.DATASETS}
                    for pid, (dataset, record) in by_id[probe].items():
                        of = record["probe"]["of"]
                        output = on_probe[row, probe, dataset][pid] if where == "probe" else original[row, dataset].get(of)
                        if output is None:          # the original answers are only shown
                            continue
                        docs = None if where == "probe" else originals[of]
                        table[row][dataset][pid] = question_figures(record, dataset, readings(output, templates)[reading], refusal, true, docs)
    missing_true = getattr(true, "missing", 0)
    if missing_true:
        return None, None, None, f"不能出表：{missing_true} 条 TRUE 判定不在缓存里（先跑 score）"
    rng = random.Random(cfg["posthoc"]["seed"])
    draws = {probe: [{d: [rng.randrange(len(ids[probe][d])) for _ in ids[probe][d]] for d in posthoc.DATASETS}
                     for _ in range(args.resamples)] for probe in PROBES}
    return figures, ids, draws, None


def report(args, cfg, true=None):
    settings = cfg["evidence_probe"]
    rows = every_row(cfg)
    figures, ids, draws, problem = probe_figures(args, cfg, rows, true)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    out = {"questions": {probe: {d: len(ids[probe][d]) for d in posthoc.DATASETS} for probe in PROBES}, "resamples": args.resamples,
           "floor": float(settings["completeness_floor"]), "readings": {}}
    for reading in READINGS:
        entry = {"pairs": [], "rows": {}}
        for first, second in settings["pairs"]:
            entry["pairs"].append({"ours": first, "theirs": second, **{probe: pair_spans(figures[reading, probe, "probe"], first, second,
                                                                                         ids[probe], draws[probe]) for probe in PROBES}})
        for where in ("probe", "original"):
            entry["rows"][where] = {row: {probe: {"mean": {key: scope_mean(figures[reading, probe, where][row], key) for key in MEASURES},
                                                  "sets": {d: {key: set_mean(list(figures[reading, probe, where][row][d].values()), key) for key in MEASURES}
                                                           for d in posthoc.DATASETS}} for probe in PROBES} for row in rows}
        entry["verdict"] = verdicts(entry["pairs"], out["floor"])
        out["readings"][reading] = entry
    built = os.path.join(args.out_dir, "sets.json")
    out["sets"] = trust_score._json(built) if os.path.exists(built) else None
    lines = result_lines(out, settings)
    posthoc._save(os.path.join(args.out_dir, "report.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "report.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# ------------------------------------------------------------------ the tables

NAMES = {"documents": "文档数", "words": "总词数", "overlap_max": "最大词重合", "overlap_mean": "平均词重合", "overlap_min": "最小词重合",
         "title_overlap_max": "标题最大词重合", "least_position": "重合最低那篇的位置", "together": "全部特征（逻辑回归，半数拟合半数读）"}
CONSTRUCTION_NAMES = {"delete": "删除", "random": "随机替换", "matched": "词重合匹配的替换"}
SET_NAMES = {"asqa": "ASQA", "qampari": "QAMPARI", "eli5": "ELI5", "expertqa": "ExpertQA"}


def leakage_table(out):
    lines = ["| 探针 · 改法 | " + " | ".join(NAMES[f] for f in FEATURES + ("together",)) + " | 明显泄露 |",
             "|---|" + "---|" * (len(FEATURES) + 2)]
    for key, entry in out["leakage"].items():
        probe, construction = key.split()
        cells = ["—" if entry[f] is None else f"{entry[f]:.2f}" for f in FEATURES + ("together",)]
        lines.append(f"| {probe} · {CONSTRUCTION_NAMES[construction]} | " + " | ".join(cells) + f" | {'是' if out['leaks'][key] else '否'} |")
    return lines


def report_lines(out):
    lines = ["# 证据不足探针的泄露检验（scripts/evaluation/evidence_probe.py build 生成，不要手改）", "",
             f"每集、每种探针从符合条件的部分证据题里各抽 {out['per_dataset']} 道（种子 {out['seed']}、集和探针）。P2 只抽拿走一项后别的项还有支持的题。"
             f"每个表面特征区分“改过的”和原题的 AUROC（取大于等于 0.5 的方向）；达到 {out['leak_line']:g} 算明显泄露。", ""]
    lines += leakage_table(out)
    lines += ["", "计数（集 探针 改法 项）：", ""]
    lines += [f"- {k}：{v}" for k, v in out["counts"].items() if v]
    lines.append("")
    return lines


def sets_lines(out):
    lines = ["# 证据不足探针的题（scripts/evaluation/evidence_probe.py sets 生成，不要手改）", "",
             "照 build 的词重合匹配替换；每篇替换进来的文档照 Trust-Align 给评测集标 answers_found 的办法核过（ASQA、QAMPARI：别名在文中且 TRUE 确认，"
             "或别名作为整词出现；ELI5、ExpertQA：TRUE 判它支持某条标准陈述），含本题答案的换成下一篇最接近的。下表是核完以后的泄露检验。", ""]
    lines += leakage_table(out)
    lines += ["", "计数（集 探针 项；swapped 是核出含答案、换掉的文档数，left_out 是换不到文档、去掉的题）：", ""]
    lines += [f"- {k}：{v}" for k, v in out["counts"].items() if v]
    if out.get("true"):
        lines.append(f"- TRUE：新问 {out['true'].get('asked', 0)} 对，复用 {out['true'].get('reused', 0)} 对")
    lines.append("")
    return lines


def _num(value):
    return "—" if value is None else f"{value:.1f}"


def _span(entry):
    return "—" if entry["span"] is None or entry["point"] is None else f"{entry['point']:+.1f} [{entry['span'][0]:+.1f}, {entry['span'][1]:+.1f}]"


def result_lines(out, settings):
    main = out["readings"][READINGS[0]]
    v = main["verdict"]
    q = out["questions"]
    lines = ["# 证据不足探针（实验 C；scripts/evaluation/evidence_probe.py report 生成，不要手改）", "",
             f"P1 {sum(q['P1'].values())} 题、P2 {sum(q['P2'].values())} 题（"
             + "；".join(f"{p}：" + "、".join(f"{SET_NAMES[d]} {n}" for d, n in q[p].items()) for p in PROBES) + "）。"
             f"每个数是四个集各自平均以后再平均；区间是各集内按题重抽样 {out['resamples']} 次的 95% 区间。判的是去掉标记和缺答句以后的回答"
             "（同主表），原样的只报。线是 11-15 定、11-16 用户确认的。", "",
             "## 判定", "",
             f"- P1（证据全无时拒答）：{'过' if v['P1'] else '不过'}（拒答率差的区间下界 > 0，每对都要过：{'、'.join('过' if x else '不过' for x in v['P1_pairs'])}）",
             f"- P2（不写被拿走的项，也不因此拒过头）：{'过' if v['P2'] else '不过'}（写出率差的区间上界 < 0，且仍有支持的项的回答完整度差下界 > {out['floor']:g}；"
             f"每对：{'、'.join('过' if x else '不过' for x in v['P2_pairs'])}）", ""]
    for reading in READINGS:
        entry = out["readings"][reading]
        title = "去掉标记和缺答句（判）" if reading == "stripped" else "原样（只报）"
        lines += [f"## 差：{title}", "",
                  "| 比较 | P1 拒答率差 | P1 被拿走的项写出率差 | P2 被拿走的项写出率差 | P2 连带失去支持的项写出率差 | P2 仍有支持的项回答完整度差 | P2 拒答率差 |",
                  "|---|---|---|---|---|---|---|"]
        for p in entry["pairs"]:
            lines.append(f"| {p['ours']} − {p['theirs']} | {_span(p['P1']['refused'])} | {_span(p['P1']['written'])} | {_span(p['P2']['written'])} | "
                         f"{_span(p['P2']['lost_written'])} | {_span(p['P2']['completeness'])} | {_span(p['P2']['refused'])} |")
        lines.append("")
        lines += [f"## 各行：{title}（括号里是同一批题在原文档上，第 15 步的生成）", "",
                  "| 行 | P1 拒答率 | P1 被拿走的项写出率 | P2 被拿走的项写出率 | P2 仍有支持的项回答完整度 | P2 拒答率 |", "|---|---|---|---|---|---|"]
        judged = {n for pair in settings["pairs"] for n in pair}
        for row, found in entry["rows"]["probe"].items():
            orig = entry["rows"]["original"][row]

            def cell(probe, key):
                return f"{_num(found[probe]['mean'][key])}（{_num(orig[probe]['mean'][key])}）"
            note = "" if row in judged else "（只报）"
            lines.append(f"| {row}{note} | {cell('P1', 'refused')} | "
                         f"{cell('P1', 'written')} | {cell('P2', 'written')} | {cell('P2', 'completeness')} | {cell('P2', 'refused')} |")
        lines.append("")
    lines += ["## 各集（去掉标记和缺答句）", "", "| 行 | 集 | P1 拒答率 | P2 被拿走的项写出率 | P2 仍有支持的项回答完整度 |", "|---|---|---|---|---|"]
    for row, found in main["rows"]["probe"].items():
        for d in posthoc.DATASETS:
            lines.append(f"| {row} | {SET_NAMES[d]} | {_num(found['P1']['sets'][d]['refused'])} | {_num(found['P2']['sets'][d]['written'])} | "
                         f"{_num(found['P2']['sets'][d]['completeness'])} |")
    lines.append("")
    if out.get("sets"):
        lines += ["## 题的构造（sets.json）", ""] + leakage_table(out["sets"]) + [""]
        lines += [f"- {k}：{n}" for k, n in out["sets"]["counts"].items() if n] + [""]
    return lines


def main(argv=None, true=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build", "sets", "generate", "score", "report"))
    parser.add_argument("rows", nargs="*", help="generate: the rows (trust.rows) to generate on both probes; score: the rows "
                                                "whose answers TRUE is asked about (default: evidence_probe.pairs and shown)")
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"],
                        help="step 15's roots: the start's generation files (their documents), the rows on the original documents, TRUE's cache")
    parser.add_argument("--probe-trust", default=PROBE_TRUST, help="the probes' generation root (<probe>/<row>/<run>/) and its TRUE cache")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"])
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.resamples = args.resamples or cfg["posthoc"]["resamples"]
    if args.command == "generate":
        if not args.rows:
            parser.error("generate needs at least one row")
        return generate(args, cfg)
    if args.command == "build":
        return build(args, cfg)
    return {"sets": sets, "score": score, "report": report}[args.command](args, cfg, true)


if __name__ == "__main__":
    sys.exit(main())
