"""The comparison row Sufficient Context, the complete version (Joren et al., ICLR 2025; plan, 11-03 and 11-04): a
model's answer is withheld, the whole question refused, when a logistic regression on two signals expects it to
hold an unsupported sentence: whether the documents suffice for the question, and the model's own confidence.

    python scripts/evaluation/sufficient_context.py rate             # GPU node, trust_eval: Qwen labels every question
    python scripts/evaluation/sufficient_context.py sample [starts]  # GPU node: each start answers every question 20 more times
    python scripts/evaluation/sufficient_context.py ptrue [starts]   # GPU node: P(True) of each of those answers, by both raters
    python scripts/evaluation/sufficient_context.py build            # no GPU (NLTK): regressions, thresholds, the rows of posthoc.compare.sc
    python scripts/evaluation/trust_score.py score <those rows>      # TRUE, as any row; then posthoc.py report

(run_trust_score.sh sc-sample / sc-ptrue run sample and ptrue in the background, one GPU per start.) The starts
are the rows SC is put on, those posthoc.compare.sc names. Every file already there is skipped, so a stopped run
goes on with the same command; several starts or raters run one after another, each in a process of its own.

Sufficiency (`rate`): the paper's 1-shot autorater prompt as its authors publish it (README of
github.com/hljoren/sufficientcontext at sufficient_context.prompt_commit; the paper's appendix C.1, CC BY 4.0),
with the question, its first trust.ndoc documents as trust_eval renders them into the prompt, and the timestamp
sufficient_context.timestamps; asked of sufficient_context.rater (Qwen2.5-32B-Instruct) greedily. The paper rates
with Gemini 1.5 Pro and, for selective generation, FLAMe, neither of which we have; here the documents are one
chunk. The label is the last {"Sufficient Context": 0 or 1} of the reply. A reply without one counts as
insufficient, and `build` stops when more than sufficient_context.max_unparsed of a set has none.

Confidence (`sample`, `ptrue`): each start answers every question sufficient_context.samples more times as step
15 decodes (its prompt of posthoc.run, trust.temperature, trust.top_p, another seed), and a rater is asked once per
answer whether it is true (PTRUE_PROMPT, written here, as the paper gives none: Kadavath et al.'s P(True), with
the documents): one greedy token, P(True) the probability of the tokens that read "true" against those that read
"false" among the top sufficient_context.logprobs. A question's P(True) is the mean over its answers, a refusal
asked as any answer. The paper asks each answer 5 times and takes the share that says correct; the probability is
what that share estimates. Two raters (plan, 11-03): the start's own model ("self") and
sufficient_context.base_rater ("base"); in each scope and under each judge, the one that gives SC more coverage at
our risk counts.

The regression (`build`): one per set, start, judge and rater, over the questions the start answered with its
answer of posthoc.run, the one a reader sees: the features sufficiency and P(True), the label whether that answer
has an unmarked sentence the judge does not support (TRUE or MiniCheck, the two judges of the risk). The questions
are split in two by a hash of their id and each half is predicted by the regression fitted on the other: the
labels are the evaluation set's, in SC's favour. Fitted by Newton's method under sklearn's default penalty (C = 1,
the intercept not penalised); the paper searches 100 settings at random, which two features hardly need.

The thresholds: a question is refused when the predicted probability of an unsupported sentence is above the
threshold, one threshold for the three prose sets and one for QAMPARI (posthoc.report's scopes). For each row of
posthoc.compare.sc (its start, its judge, and the row of ours whose risk it is set at), on the partial-evidence
questions: of the thresholds whose risk is no higher than that row's, the one with the most coverage, coverage and
risk as posthoc.report measures them; when none reaches it, the one with the lowest risk, which the report notes
(user, 11-04). The threshold then holds for every question. A refused answer becomes the refusal
(targets.refusal), and the row goes to <rows dir>/<row>/<posthoc.run>/ as posthoc.py build writes its rows, with
sc.json beside the files; <out dir>/build.json and build.md sum the rows up.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, nltk_splitter  # noqa: E402
from scripts.evaluation.minicheck_judge import versions  # noqa: E402
from scripts.evaluation.select_checkpoint import _write, eos_token_ids  # noqa: E402
from scripts.evaluation.trust_score import _json, clean, eval_file, prompt_file  # noqa: E402

OUT_DIR = "outputs_sc"
RATERS = ("self", "base")
RATER_NAMES = {"self": "自评", "base": "Llama-3-8B-Instruct 评"}
SCOPE_OF = {dataset: scope for scope, datasets in posthoc.SCOPES for dataset in datasets}

# The autorater prompt of Joren et al. as the README of github.com/hljoren/sufficientcontext gives it at
# sufficient_context.prompt_commit (the paper's appendix C.1), line breaks and all.
SC_PROMPT = """You are an expert LLM evaluator that excels at evaluating a QUESTION and REFERENCES.
Consider the following criteria:
Sufficient Context: 1 IF the CONTEXT is sufficient to infer the answer to the question and 0
IF the CONTEXT cannot be used to infer the answer to the question
Assume the queries have timestamp <TIMESTAMP>.
First, output a list of step-by-step questions that would be used to arrive at a label for the
criteria. Make sure to include questions about assumptions implicit in the QUESTION.
Include questions about any mathematical calculations or arithmetic that would be required.
Next, answer each of the questions. Make sure to work step by step through any required
mathematical calculations or arithmetic. Finally, use these answers to evaluate the criteria.
Output the ### EXPLANATION (Text). Then, use the EXPLANATION to output the ###
EVALUATION (JSON)
EXAMPLE:
### QUESTION
In which year did the publisher of Roald Dahl’s Guide to Railway Safety cease to exist?
### References
Roald Dahl’s Guide to Railway Safety was published in 1991 by the British Railways Board.
The British Railways Board had asked Roald Dahl to write the text of the booklet, and
Quentin Blake to illustrate it, to help young people enjoy using the railways safely. The
British Railways Board (BRB) was a nationalised industry in the United Kingdom that
operated from 1963 to 2001. Until 1997 it was responsible for most railway services in Great
Britain, trading under the brand name British Railways and, from 1965, British Rail. It
did not operate railways in Northern Ireland, where railways were the responsibility of the
Government of Northern Ireland.
### EXPLANATION
The context mentions that Roald Dahl’s Guide to Railway Safety was published by the
British Railways Board. It also states that the British Railways Board operated from 1963 to
2001, meaning the year it ceased to exist was 2001. Therefore, the context does provide a
precise answer to the question.
### JSON
{"Sufficient Context": 1}
Remember the instructions: You are an expert LLM evaluator that excels at evaluating a
QUESTION and REFERENCES. Consider the following criteria:
Sufficient Context: 1 IF the CONTEXT is sufficient to infer the answer to the question and 0
IF the CONTEXT cannot be used to infer the answer to the question
Assume the queries have timestamp TIMESTAMP.
First, output a list of step-by-step questions that would be used to arrive at a label for the
criteria. Make sure to include questions about assumptions implicit in the QUESTION
Include questions about any mathematical calculations or arithmetic that would be required.
Next, answer each of the questions. Make sure to work step by step through any required
mathematical calculations or arithmetic. Finally, use these answers to evaluate the criteria.
Output the ### EXPLANATION (Text). Then, use the EXPLANATION to output the ###
EVALUATION (JSON)
### QUESTION
<question>
### REFERENCES
<context>"""
# P(True) (Kadavath et al., 2022) with the documents, written here: the paper does not give its prompt.
PTRUE_PROMPT = ("Below are search results, a question and a proposed answer to it.\n\n{documents}\nQuestion: {question}\n\n"
                "Proposed answer: {answer}\n\nIs the proposed answer true? Answer with one word, True or False.")
_LABEL = re.compile(r'"Sufficient Context"\s*:\s*"?([01])\b')


# ------------------------------------------------------------------ the prompts

def references(docs, doc_prompt):
    """The documents as trust_eval's make_doc_prompt renders them into a prompt, numbered from 1."""
    return "".join(doc_prompt.replace("{T}", doc["title"]).replace("{P}", doc["text"]).replace("{ID}", str(i + 1))
                   for i, doc in enumerate(docs))


def _fill(template, pattern, values):
    """The template with its placeholders replaced in one pass, so what replaces one is not read again."""
    return re.sub(pattern, lambda match: values[match.group(0)], template)


def rater_prompt(question, documents, timestamp):
    return _fill(SC_PROMPT, r"<TIMESTAMP>|TIMESTAMP|<question>|<context>",
                 {"<TIMESTAMP>": timestamp, "TIMESTAMP": timestamp, "<question>": question, "<context>": documents})


def ptrue_prompt(question, documents, answer):
    return _fill(PTRUE_PROMPT, r"\{(?:documents|question|answer)\}",
                 {"{documents}": documents, "{question}": question, "{answer}": answer})


def sufficiency_label(text):
    """The last {"Sufficient Context": 0 or 1} of the autorater's reply; None when it has none."""
    found = _LABEL.findall(text or "")
    return int(found[-1]) if found else None


def true_probability(top):
    """(P(True), the probability the tokens reading "true" or "false" carry) from the first token's
    [(decoded token, log-probability)]; P(True) is None when neither is among them."""
    def mass(word):
        return sum(math.exp(logprob) for token, logprob in top if (token or "").strip().lower() == word)
    true, false = mass("true"), mass("false")
    return (true / (true + false) if true + false > 0 else None), true + false


# ------------------------------------------------------------------ the models (GPU node)

def _engine(model, **settings):
    from vllm import LLM
    return LLM(model, dtype="bfloat16", **settings)


def _sampling(**settings):
    from vllm import SamplingParams
    return SamplingParams(**settings)


def _seed(seed):
    import torch
    torch.manual_seed(seed)                     # a set's sampling does not depend on the sets before it


def _chat(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)


def _fitting(tokenizer, texts, limit):
    """(the indices of the texts shorter than `limit` tokens, every text's length): vLLM rejects longer prompts."""
    lengths = [len(tokenizer(text)["input_ids"]) for text in texts]
    return [i for i, n in enumerate(lengths) if n < limit], lengths


def rate(args, cfg):
    settings, ndoc = cfg["sufficient_context"], cfg["trust"]["ndoc"]
    folder = os.path.join(args.out_dir, "sufficiency")
    todo = [d for d in posthoc.DATASETS if not os.path.exists(os.path.join(folder, f"{d}.json"))]
    if not todo:
        print("四个集都判过了。")
        return 0
    if not os.path.isfile(os.path.join(settings["rater"], "config.json")):
        print(f"判够不够的模型 {settings['rater']} 不在（sufficient_context.rater）。", file=sys.stderr)
        return 1
    os.makedirs(folder, exist_ok=True)
    engine = _engine(settings["rater"], seed=settings["seed"], max_model_len=settings["rater_max_model_len"],
                     gpu_memory_utilization=settings["rater_gpu_memory_utilization"])
    tokenizer = engine.get_tokenizer()
    params = _sampling(temperature=0, max_tokens=settings["rater_max_tokens"])
    for dataset in todo:
        started = time.time()
        records = _json(eval_file(cfg, dataset))
        doc_prompt = _json(prompt_file(cfg, dataset))["doc_prompt"]
        timestamp = settings["timestamps"][dataset]
        texts = [_chat(tokenizer, rater_prompt(r["question"], references(r["docs"][:ndoc], doc_prompt), timestamp)) for r in records]
        fits, lengths = _fitting(tokenizer, texts, settings["rater_max_model_len"] - settings["rater_max_tokens"])
        outputs = dict(zip(fits, engine.generate([texts[i] for i in fits], params, use_tqdm=True)))
        data = []
        for i in range(len(records)):
            out = outputs[i].outputs[0] if i in outputs else None
            text = out.text if out else ""
            data.append({"eval_id": f"trust_score/{dataset}/{i}", "label": sufficiency_label(text),
                         "finish_reason": out.finish_reason if out else "prompt_too_long", "prompt_tokens": lengths[i], "text": text})
        meta = {"dataset": dataset, "rater": settings["rater"], "prompt_commit": settings["prompt_commit"], "timestamp": timestamp,
                "ndoc": ndoc, "max_tokens": settings["rater_max_tokens"], "seed": settings["seed"], "eval_file": eval_file(cfg, dataset),
                "first_prompt": texts[0] if texts else None, "too_long": len(texts) - len(fits), "versions": versions(),
                "seconds": round(time.time() - started, 1)}
        _write(os.path.join(folder, f"{dataset}.json"), json.dumps({"data": data, "config": meta}, ensure_ascii=False))
        labels = [entry["label"] for entry in data]
        print(f"{dataset}：{len(data)} 题，够 {labels.count(1)}、不够 {labels.count(0)}、读不出 {labels.count(None)}"
              f"（截断 {sum(e['finish_reason'] == 'length' for e in data)}，{time.time() - started:.0f} 秒）", flush=True)
    return 0


def _sources(args, cfg, start, what):
    """{set: the start's generation file of posthoc.run} of the sets still to do, or None with a message."""
    folder = os.path.join(args.out_dir, what)
    todo = [d for d in posthoc.DATASETS if not os.path.exists(os.path.join(folder, f"{d}.json"))]
    sources = {d: posthoc.first_existing(args.trust, start, cfg["posthoc"]["run"], f"{d}.json") for d in todo}
    missing = [d for d, path in sources.items() if path is None]
    if missing:
        print(f"{start}：{' '.join(args.trust)} 下没有 {cfg['posthoc']['run']} 的 {'、'.join(missing)}，先跑第 15 步。", file=sys.stderr)
        return None
    return sources


def sample_one(args, cfg, start):
    settings, trust = cfg["sufficient_context"], cfg["trust"]
    folder = os.path.join(args.out_dir, "samples", start)
    sources = _sources(args, cfg, start, os.path.join("samples", start))
    if sources is None:
        return 1
    if not sources:
        print(f"{start}：四个集都采过了。")
        return 0
    model = trust["rows"][start]["model"]
    memory = trust["rows"][start].get("gpu_memory_utilization", trust["gpu_memory_utilization"])
    engine = _engine(model, seed=settings["seed"], max_model_len=trust["max_length"], gpu_memory_utilization=memory)
    tokenizer = engine.get_tokenizer()
    params = _sampling(n=settings["samples"], temperature=trust["temperature"], top_p=trust["top_p"],
                       max_tokens=trust["max_new_tokens"], stop_token_ids=eos_token_ids(model))
    os.makedirs(folder, exist_ok=True)
    for dataset, source in sources.items():
        started = time.time()
        data = _json(source)
        texts = [_chat(tokenizer, item["prompt"]) for item in data["data"]]
        first = data["config"].get("first_prompt")
        if first is not None and texts and texts[0] != first:
            print(f"{start} {dataset}：提示词和第 15 步生成时的不一样（{source} 的 first_prompt），不采样。", file=sys.stderr)
            return 1
        fits, _ = _fitting(tokenizer, texts, trust["max_length"])
        _seed(settings["seed"])
        outputs = dict(zip(fits, engine.generate([texts[i] for i in fits], params, use_tqdm=True)))
        entries = []
        for i, item in enumerate(data["data"]):
            found = outputs[i].outputs if i in outputs else []
            entries.append({"eval_id": item["eval_id"], "outputs": [clean(o.text) for o in found],
                            "finish_reasons": [o.finish_reason for o in found]})
        meta = {"start": start, "model": model, "dataset": dataset, "samples": settings["samples"], "seed": settings["seed"],
                "temperature": trust["temperature"], "top_p": trust["top_p"], "max_new_tokens": trust["max_new_tokens"],
                "source": source, "too_long": len(texts) - len(fits), "versions": versions(), "seconds": round(time.time() - started, 1)}
        _write(os.path.join(folder, f"{dataset}.json"), json.dumps({"data": entries, "config": meta}, ensure_ascii=False))
        print(f"{start} {dataset}：{len(fits)} 题 × {settings['samples']} 个回答（{time.time() - started:.0f} 秒）", flush=True)
    return 0


def ptrue_one(args, cfg, start, rater):
    settings, trust = cfg["sufficient_context"], cfg["trust"]
    folder = os.path.join(args.out_dir, "ptrue", start, rater)
    sources = _sources(args, cfg, start, os.path.join("ptrue", start, rater))
    if sources is None:
        return 1
    if not sources:
        print(f"{start} {rater}：四个集都问过了。")
        return 0
    samples = {d: os.path.join(args.out_dir, "samples", start, f"{d}.json") for d in sources}
    missing = [d for d, path in samples.items() if not os.path.exists(path)]
    if missing:
        print(f"{start}：{'、'.join(missing)} 还没采样，先跑 sample。", file=sys.stderr)
        return 1
    model = trust["rows"][start]["model"] if rater == "self" else settings["base_rater"]
    engine = _engine(model, seed=settings["seed"], max_model_len=trust["max_length"],
                     gpu_memory_utilization=settings["gpu_memory_utilization"], enable_prefix_caching=True)
    tokenizer = engine.get_tokenizer()
    params = _sampling(temperature=0, max_tokens=1, logprobs=settings["logprobs"])
    os.makedirs(folder, exist_ok=True)
    for dataset, source in sources.items():
        started = time.time()
        items, answers = _json(source)["data"], _json(samples[dataset])["data"]
        if [item["eval_id"] for item in items] != [entry["eval_id"] for entry in answers]:
            print(f"{start} {dataset}：采样文件和生成文件的题对不上，不问。", file=sys.stderr)
            return 1
        doc_prompt = _json(prompt_file(cfg, dataset))["doc_prompt"]
        texts, owner = [], []
        for n, (item, entry) in enumerate(zip(items, answers)):    # a question's answers in a row: they share the prefix
            documents = references(item["docs"], doc_prompt)
            for answer in entry["outputs"]:
                texts.append(_chat(tokenizer, ptrue_prompt(item["question"], documents, answer)))
                owner.append(n)
        fits, _ = _fitting(tokenizer, texts, trust["max_length"])
        outputs = dict(zip(fits, engine.generate([texts[i] for i in fits], params, use_tqdm=True)))
        found = [[] for _ in items]
        for i, n in enumerate(owner):
            top = [(e.decoded_token, e.logprob) for e in outputs[i].outputs[0].logprobs[0].values()] if i in outputs else []
            found[n].append(true_probability(top))
        entries = [{"eval_id": item["eval_id"], "p": [None if p is None else round(p, 6) for p, _ in pairs],
                    "mass": [round(m, 6) for _, m in pairs]} for item, pairs in zip(items, found)]
        low = sum(m < 0.5 for pairs in found for _, m in pairs)
        meta = {"start": start, "rater": rater, "model": model, "dataset": dataset, "logprobs": settings["logprobs"],
                "first_prompt": texts[0] if texts else None, "too_long": len(texts) - len(fits), "versions": versions(),
                "seconds": round(time.time() - started, 1)}
        _write(os.path.join(folder, f"{dataset}.json"), json.dumps({"data": entries, "config": meta}, ensure_ascii=False))
        print(f"{start} {rater} {dataset}：{len(texts)} 个回答，“true”“false”合计不到一半的 {low}"
              f"（{100 * low / max(1, len(texts)):.1f}%，{time.time() - started:.0f} 秒）", flush=True)
    return 0


def _jobs(args, cfg):
    """[(start, rater)] the command does, or None with a message."""
    starts = args.names or sc_starts(cfg)
    unknown = [s for s in starts if s not in cfg["trust"]["rows"]]
    if unknown:
        print(f"trust.rows 里没有 {'、'.join(unknown)}。", file=sys.stderr)
        return None
    raters = [args.rater] if args.rater else list(RATERS) if args.command == "ptrue" else [None]
    return [(start, rater) for start in starts for rater in raters]


def run_jobs(args, cfg):
    """Each start (and rater) of sample / ptrue: in this process when there is one, otherwise each in its own
    (vLLM keeps its GPU memory until the process ends)."""
    jobs = _jobs(args, cfg)
    if jobs is None:
        return 1
    if len(jobs) == 1:
        start, rater = jobs[0]
        return sample_one(args, cfg, start) if args.command == "sample" else ptrue_one(args, cfg, start, rater)
    shared = ["--trust", *args.trust, "--out-dir", args.out_dir] + (["--config", args.config] if args.config else [])
    shared += [f"--set={item}" for item in args.set]
    for start, rater in jobs:
        command = [sys.executable, os.path.abspath(__file__), args.command, start] + shared + (["--rater", rater] if rater else [])
        code = subprocess.call(command)
        if code:
            print(f"{args.command} {start} {rater or ''} 失败（退出码 {code}），后面的没有跑。", file=sys.stderr)
            return code
    return 0


# ------------------------------------------------------------------ the regression (no GPU)

def _sigmoid(z):
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def _solve(matrix, vector):
    """x with matrix · x = vector, by Gaussian elimination with partial pivoting."""
    n = len(vector)
    rows = [list(row) + [value] for row, value in zip(matrix, vector)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(n):
            if r != col:
                factor = rows[r][col] / rows[col][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def fit_logistic(xs, ys, penalty=1.0, rounds=100):
    """[intercept, weights...] of a logistic regression by Newton's method: the summed log-loss plus
    penalty / 2 · |weights|², the intercept not penalised, as sklearn's LogisticRegression with C = 1 / penalty."""
    size = len(xs[0]) + 1
    w = [0.0] * size
    for _ in range(rounds):
        grad = [0.0] * size
        hess = [[0.0] * size for _ in range(size)]
        for x, y in zip(xs, ys):
            z = (1.0,) + tuple(x)
            p = _sigmoid(sum(a * b for a, b in zip(w, z)))
            for i in range(size):
                grad[i] += (p - y) * z[i]
                for j in range(size):
                    hess[i][j] += p * (1 - p) * z[i] * z[j]
        for i in range(1, size):
            grad[i] += penalty * w[i]
            hess[i][i] += penalty
        step = _solve(hess, grad)
        w = [a - b for a, b in zip(w, step)]
        if max(abs(s) for s in step) < 1e-10:
            break
    return w


def predict(w, x):
    return _sigmoid(w[0] + sum(a * b for a, b in zip(w[1:], x)))


def half(eval_id):
    """The half of the questions an id falls in, by a hash of the id."""
    return int(hashlib.sha1(eval_id.encode("utf-8")).hexdigest(), 16) % 2


def cross_fit(examples, penalty):
    """({eval id: the predicted probability of its label, by the regression fitted on the other half}, [what
    predicted each half]) of [(eval id, features, label)]. A half fitted on one label only gets that share."""
    scores, fitted = {}, []
    for side in (0, 1):
        train = [(x, y) for eval_id, x, y in examples if half(eval_id) != side]
        test = [(eval_id, x) for eval_id, x, _ in examples if half(eval_id) == side]
        if len({y for _, y in train}) < 2:
            prior = sum(y for _, y in train) / len(train) if train else 0.5
            fitted.append({"constant": prior, "questions": len(train)})
            scores.update({eval_id: prior for eval_id, _ in test})
            continue
        w = fit_logistic([x for x, _ in train], [y for _, y in train], penalty)
        fitted.append({"weights": [round(v, 4) for v in w], "questions": len(train)})
        scores.update({eval_id: predict(w, x) for eval_id, x in test})
    return scores, fitted


def unsupported(figure, judge):
    """1 when an answer has an unmarked sentence the judge does not support (posthoc.row_figures' support < 1)."""
    support = figure["support" + posthoc.JUDGES[judge]]
    return int(support is not None and support < 1)


def withheld(by_id, ids, scores, threshold):
    """The figures of the questions `ids` with the answers scored above the threshold refused (None: none)."""
    refused = posthoc.refused_figures()
    return [refused if threshold is not None and by_id[q]["answered"] and scores.get(q) is not None and scores[q] > threshold
            else by_id[q] for q in ids]


def choose_threshold(figures, partial, datasets, scores, target, key):
    """(threshold, its measures, reached) over the partial-evidence questions of a scope: of the thresholds whose
    risk (`key`) is at most `target`, the one with the most coverage; when none is, the one with the lowest risk.
    The thresholds tried are the answered questions' scores and None (nothing refused); of thresholds that refuse
    the same, the highest. `figures`: {set: {eval id: the start's figures}}."""
    tried = sorted({scores[q] for d in datasets for q in partial[d] if figures[d][q]["answered"] and scores.get(q) is not None})
    best = lowest = None
    for threshold in tried + [None]:
        found = posthoc.scope_measure({d: withheld(figures[d], partial[d], scores, threshold) for d in datasets}, datasets)
        risk = found[key]
        if risk is None:
            continue
        if risk <= target + 1e-9 and (best is None or (found["coverage"], -risk) >= (best[1]["coverage"], -best[1][key])):
            best = (threshold, found)
        if lowest is None or (risk, -found["coverage"]) <= (lowest[1][key], -lowest[1]["coverage"]):
            lowest = (threshold, found)
    if best is not None:
        return best[0], best[1], True
    return (lowest[0], lowest[1], False) if lowest else (None, None, False)


def pick_rater(options):
    """The rater that serves SC better: reaching our risk first, then the most coverage (reached) or the lowest
    risk (not reached). `options`: {rater: {"reached", "coverage", "risk"}}."""
    reached = [r for r in options if options[r]["reached"]]
    if reached:
        return max(reached, key=lambda r: (options[r]["coverage"], -options[r]["risk"]))
    found = [r for r in options if options[r]["risk"] is not None]
    return min(found, key=lambda r: (options[r]["risk"], -options[r]["coverage"])) if found else None


def sc_starts(cfg):
    return list(dict.fromkeys(spec["start"] for spec in posthoc.sc_rows(cfg["posthoc"]["compare"]).values()))


def read_sufficiency(out_dir):
    """({eval id: label}, {set: counts}, [sets not rated yet]) of `rate`."""
    labels, counts, missing = {}, {}, []
    for dataset in posthoc.DATASETS:
        path = os.path.join(out_dir, "sufficiency", f"{dataset}.json")
        if not os.path.exists(path):
            missing.append(dataset)
            continue
        entries = _json(path)["data"]
        labels.update({entry["eval_id"]: entry["label"] for entry in entries})
        counts[dataset] = {"questions": len(entries), "sufficient": sum(e["label"] == 1 for e in entries),
                           "unparsed": sum(e["label"] is None for e in entries)}
    return labels, counts, missing


def read_ptrue(out_dir, start, rater):
    """({eval id: the mean P(True) of its answers, None without one}, {set: what the rater gave}) or None when
    a set is missing."""
    means, stats = {}, {}
    for dataset in posthoc.DATASETS:
        path = os.path.join(out_dir, "ptrue", start, rater, f"{dataset}.json")
        if not os.path.exists(path):
            return None
        entries, low, answers = _json(path)["data"], 0, 0
        for entry in entries:
            values = [p for p in entry["p"] if p is not None]
            means[entry["eval_id"]] = sum(values) / len(values) if values else None
            low += sum(m < 0.5 for m in entry["mass"])
            answers += len(entry["mass"])
        known = [means[e["eval_id"]] for e in entries if means[e["eval_id"]] is not None]
        stats[dataset] = {"mean": sum(known) / len(known) if known else None, "low_mass": low / answers if answers else None,
                          "without": len(entries) - len(known)}
    return means, stats


def build(args, cfg):
    settings, run = cfg["sufficient_context"], cfg["posthoc"]["run"]
    rows = posthoc.sc_rows(cfg["posthoc"]["compare"])
    if not rows:
        print("posthoc.compare.sc 里没有 SC 的行。", file=sys.stderr)
        return 1
    sufficient, rated, missing = read_sufficiency(args.out_dir)
    if missing:
        print(f"{'、'.join(missing)} 还没判够不够，先跑 rate。", file=sys.stderr)
        return 1
    unparsed = [f"{d} {c['unparsed']} / {c['questions']}" for d, c in rated.items() if c["unparsed"] > settings["max_unparsed"] * c["questions"]]
    if unparsed:
        print(f"判够不够的回复里读不出标签的超过 {settings['max_unparsed']:.0%}，停下：" + "；".join(unparsed), file=sys.stderr)
        return 1
    starts = list(dict.fromkeys(spec["start"] for spec in rows.values()))
    ptrue, lacking = {}, []
    for start in starts:
        for rater in RATERS:
            ptrue[start, rater] = read_ptrue(args.out_dir, start, rater)
            if ptrue[start, rater] is None:
                lacking.append(f"{start} {rater}")
    if lacking:
        print("还没有 P(True)：" + "、".join(lacking) + "，先跑 sample 和 ptrue。", file=sys.stderr)
        return 1
    mc_folders = posthoc.judge_folders(args.trust, "minicheck_cache", os.path.basename(cfg["minicheck"]["model"].rstrip("/")))
    if not mc_folders:
        print("还没有 MiniCheck 的判定（<trust 根目录>/minicheck_cache/）。", file=sys.stderr)
        return 1
    true, minicheck = TrueVerdicts(posthoc.judge_folders(args.trust, "true_cache", None)), TrueVerdicts(mc_folders)
    split, refusal, hedge = args.split or nltk_splitter(), posthoc.refusal_reader(cfg), cfg["targets"]["hedge_mark"]
    figures, folders, problems = {}, {}, []
    for name in dict.fromkeys(starts + [spec["align"] for spec in rows.values()]):
        figures[name] = {}
        for dataset in posthoc.DATASETS:
            result = posthoc.first_existing(args.trust, name, run, f"{dataset}.result.json")
            if result is None:
                problems.append(f"{name}/{dataset} 还没打分")
                continue
            folders[name, dataset] = os.path.dirname(result)
            figures[name][dataset], _ = posthoc.row_figures(folders[name, dataset], dataset, true, split, refusal, hedge,
                                                            posthoc.gap_opening(cfg), minicheck)
            short = sum(q["unjudged"] + q["unjudged_minicheck"] for q in figures[name][dataset].values())
            if short:
                problems.append(f"{name}/{dataset} 有 {short} 句没有判定（打分、minicheck_judge.py judge）")
    if problems:
        print("不能定阈值：" + "；".join(problems), file=sys.stderr)
        return 1
    groups = posthoc.question_groups(args.eval_labels)
    partial = {d: sorted(q for q in groups["partial"][d] if all(q in figures[name][d] for name in figures)) for d in posthoc.DATASETS}

    summary, made_rows = {}, []
    for row, spec in rows.items():
        start, judge, key = spec["start"], spec["judge"], "risk" + posthoc.JUDGES[spec["judge"]]
        scores, regressions = {}, {}
        for rater in RATERS:
            means = ptrue[start, rater][0]
            for dataset in posthoc.DATASETS:
                examples = [(q, (sufficient.get(q) or 0, means[q]), unsupported(f, judge))
                            for q, f in figures[start][dataset].items() if f["answered"] and means.get(q) is not None]
                scores[rater, dataset], regressions[f"{rater}/{dataset}"] = cross_fit(examples, settings["penalty"])
        scopes = {}
        for scope, datasets in posthoc.SCOPES:
            target = posthoc.scope_measure({d: [figures[spec["align"]][d][q] for q in partial[d]] for d in datasets}, datasets)[key]
            options = {}
            for rater in RATERS:
                merged = {q: s for d in datasets for q, s in scores[rater, d].items()}
                threshold, found, reached = choose_threshold(figures[start], partial, datasets, merged, target, key)
                options[rater] = {"threshold": threshold, "reached": reached, "coverage": found and found["coverage"],
                                  "risk": found and found[key], "answered": found and found["answered"]}
            scopes[scope] = {"target": target, "chosen": pick_rater(options), "raters": options}
        folder = os.path.join(args.rows_dir, row, run)
        summary[row] = {**spec, "scopes": scopes, "regressions": regressions}
        if os.path.exists(folder) and not args.force:
            print(f"{row}：{folder} 已存在，可能已经打过分，确认要重做就加 --force。")
            made_rows.append(row)
            continue
        made, counts = {}, {}
        for dataset in posthoc.DATASETS:
            choice = scopes[SCOPE_OF[dataset]]
            rater = choice["chosen"]
            threshold = choice["raters"][rater]["threshold"] if rater else None
            data = _json(os.path.join(folders[start, dataset], f"{dataset}.json"))     # the file its figures came from
            items, before, refused_now = [], 0, 0
            for item in data["data"]:
                item = {k: v for k, v in item.items() if k != "prompt"}
                answered = figures[start][dataset][item["eval_id"]]["answered"]
                score = scores[rater, dataset].get(item["eval_id"]) if rater else None
                refuse = bool(answered and threshold is not None and score is not None and score > threshold)
                item["output_generated"] = item["output"]
                if refuse:
                    item["output"] = cfg["targets"]["refusal"]
                item["sc_score"], item["sc_refused"] = None if score is None else round(score, 6), refuse
                before += answered
                refused_now += refuse
                items.append(item)
            counts[dataset] = {"answered_before": before, "refused_now": refused_now}
            made[dataset] = {"data": items, "config": {**data["config"], "sc": {"row": row, **spec, "rater": rater, "threshold": threshold}}}
        shutil.rmtree(folder, ignore_errors=True)
        for dataset, content in made.items():
            posthoc._save(os.path.join(folder, f"{dataset}.json"), json.dumps(content, ensure_ascii=False))
        summary[row]["counts"] = counts
        posthoc._save(os.path.join(folder, "sc.json"), json.dumps(summary[row], indent=2, ensure_ascii=False))
        made_rows.append(row)
        print(f"{row}：作答 {sum(c['answered_before'] for c in counts.values())}，改成拒答 "
              f"{sum(c['refused_now'] for c in counts.values())}", flush=True)

    lines = build_lines(summary, rated, {key: found[1] for key, found in ptrue.items()}, partial, sufficient)
    out = {"rows": summary, "sufficiency": rated, "ptrue": {f"{s} {r}": ptrue[s, r][1] for s, r in ptrue},
           "questions": {d: len(partial[d]) for d in posthoc.DATASETS}}
    posthoc._save(os.path.join(args.out_dir, "build.json"), json.dumps(out, indent=2, ensure_ascii=False))
    posthoc._save(os.path.join(args.out_dir, "build.md"), "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("要打分的行：" + " ".join(made_rows))
    return 0


def _num(value):
    return "—" if value is None else f"{value:.1f}"


def build_lines(summary, rated, ptrue, partial, sufficient):
    lines = ["# Sufficient Context 的行（scripts/evaluation/sufficient_context.py build 生成，不要手改）", "",
             f"阈值定在部分证据题上（{sum(map(len, partial.values()))} 题），风险不超过对齐的行时覆盖度最高；到不了就取风险最低的。", "",
             "| 集 | 判够的题 | 部分证据题里判够的 | 读不出标签 |", "|---|---|---|---|"]
    for dataset, c in rated.items():
        share = [sufficient.get(q) == 1 for q in partial[dataset]]
        lines.append(f"| {dataset} | {100 * c['sufficient'] / c['questions']:.1f}% | {100 * sum(share) / max(1, len(share)):.1f}% | {c['unparsed']} |")
    lines += ["", "| 起点 | 评法 | " + " | ".join(f"{d}：平均 P(True) / “true”“false”合计不到一半的回答" for d in posthoc.DATASETS) + " |",
              "|---|---|" + "---|" * len(posthoc.DATASETS)]
    for (start, rater), stats in ptrue.items():
        lines.append(f"| {start} | {RATER_NAMES[rater]} | " + " | ".join(f"{_num(None if s['mean'] is None else 100 * s['mean'])} / "
                                                  f"{_num(None if s['low_mass'] is None else 100 * s['low_mass'])}%"
                                                  for s in stats.values()) + " |")
    lines += ["", "| 行 | 范围 | 判官 | 对齐的行 | 对齐的风险 | 评法 | 阈值 | 覆盖度 | 风险 | 作答 | 到了没有 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row, info in summary.items():
        for scope, s in info["scopes"].items():
            for rater, o in s["raters"].items():
                chosen = "（用）" if rater == s["chosen"] else ""
                threshold = "不拒" if o["threshold"] is None else f"{o['threshold']:.3f}"
                lines.append(f"| {row} | {scope} | {posthoc.JUDGE_NAMES[info['judge']]} | {info['align']} | {_num(s['target'])} | "
                             f"{RATER_NAMES[rater]}{chosen} | {threshold} | {_num(o['coverage'])} | {_num(o['risk'])} | "
                             f"{_num(o['answered'])} | {'到了' if o['reached'] else '到不了'} |")
    return lines


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("rate", "sample", "ptrue", "build"))
    parser.add_argument("names", nargs="*", help="sample, ptrue: the starts (default those posthoc.compare.sc names)")
    parser.add_argument("--rater", choices=RATERS, help="ptrue: this rater only (default both)")
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are generated and scored; the first that has a file wins")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"], help="build: the evaluation-side runs")
    parser.add_argument("--out-dir", default=OUT_DIR, help="the labels, answers and P(True), build.json")
    parser.add_argument("--rows-dir", default="outputs_trust", help="build: where the SC rows go")
    parser.add_argument("--force", action="store_true", help="build: redo rows already there, and their scoring")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.split = split
    if args.command == "rate":
        return rate(args, cfg)
    if args.command == "build":
        return build(args, cfg)
    return run_jobs(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
