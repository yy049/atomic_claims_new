"""The second judge of the risk: Bespoke-MiniCheck-7B on the pairs posthoc.py asks TRUE about (plan, 11-03).

    python scripts/evaluation/minicheck_judge.py count [rows]    # anywhere (NLTK): the pairs, how many are judged
    python scripts/evaluation/minicheck_judge.py check           # GPU node, trust_eval environment: the model card's example
    python scripts/evaluation/minicheck_judge.py judge [rows]    # GPU node: every pair not judged yet, then report as usual
    python scripts/evaluation/minicheck_judge.py judge --passage all <rows>   # the same sentences against all five documents

The risk of posthoc.py is the share of the unmarked sentences a reader sees that the documents they cite do not
support. TRUE judges it, as Trust-Score's citation recall does; the gates and Think&Cite use TRUE themselves, so a
judge no system uses stands beside it. The pairs are TRUE's exactly (posthoc.risk_pairs over posthoc.scored_items,
the answers a row did not refuse, gap sentences out): the documents a sentence cites (the first three) joined as
trust_eval joins them, against the sentence without its citations and mark; on QAMPARI "question + item". A sentence that cites
nothing is unsupported and asks no judge. Rows are posthoc.report_rows unless named, each once it is scored.

The judge is asked as MiniCheck's LLMCheck asks it (minicheck/inference.py of github.com/Liyan06/MiniCheck at
minicheck.code, Apache-2.0), written again here, not installed: its system and user prompts in the model's chat
template, one greedy token with the top 5 log-probabilities, P(yes) the sum of those whose token reads "yes" in
lower case, supported above minicheck.threshold; the document split into sentences with its line breaks kept
and cut into chunks of max_model_len - 300 tokens, the best chunk counting (here a document is always one chunk);
bfloat16 on a GPU of compute capability 8 or more, seed 2024. One difference: MiniCheck splits a claim into
sentences and keeps the weakest, here the claim is asked whole, as TRUE is. A prose sentence is one sentence
already (trust_eval split it), while "question + item" would split into a question and a bare name.

The model's repository at minicheck.revision brings its tokenizer's code (InternLM2, trust_remote_code, which
MiniCheck sets too); download_model.py checks its files against the Hub. `judge` asks the model card's example
first and stops when the labels differ from the card's or the tokens "yes" and "no" carry less than half of the
probability (the token would then be read otherwise than MiniCheck reads it).

--passage all (plan 11-18, shown only) asks about every sentence of the same answers, those that cite nothing too,
against all five documents of the question (posthoc.all_documents) instead of the cited ones: is what the answer says
supported by the documents at all, whatever it cites? Its pairs differ in their passage, so they share the cache.

Verdicts go to <first --trust root>/minicheck_cache/<model folder>/, a file per process, {"k": the key of the
pair as in true_cache, "v": 0 or 1, "p": P(yes)}, which main_table.TrueVerdicts reads as it reads TRUE's; each
judge run adds a line to judge_runs.json there (versions, the example's probabilities, how many pairs).
"""
import argparse
import json
import math
import os
import socket
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation.main_table import TrueVerdicts, nltk_splitter  # noqa: E402
from scripts.evaluation.select_checkpoint import _write  # noqa: E402
from scripts.evaluation.trust_score import true_key  # noqa: E402

SYSTEM_PROMPT = ("Determine whether the provided claim is consistent with the corresponding document. Consistency in "
                 "this context implies that all information presented in the claim is substantiated by the document. "
                 "If not, it should be considered inconsistent. Please assess the claim's consistency with the "
                 "document by responding with either \"Yes\" or \"No\".")
USER_PROMPT = "Document: [DOCUMENT]\nClaim: [CLAIM]"
RESERVED = 300                                  # tokens MiniCheck keeps for the claim
EXAMPLE = ("A group of students gather in the school library to study for their upcoming final exams.",
           (("The students are preparing for an examination.", 1), ("The students are on vacation.", 0)))
CACHE = "minicheck_cache"


# ------------------------------------------------------------------ MiniCheck's way of asking

def sentences_with_newlines(text, sent_tokenize):
    """MiniCheck's sent_tokenize_with_newlines: the sentences of each line, "\\n" between the lines."""
    out = []
    for block in text.split("\n"):
        out.extend(sent_tokenize(block))
        out.append("\n")
    return out[:-1]


def document_chunks(document, size, count, sent_tokenize):
    """MiniCheck's get_all_chunks_per_doc: the document in chunks of at most `size` tokens (`count` counts)."""
    def chunks(sentences):
        current, used = [], 0
        for sentence in sentences:
            n = count(sentence)
            if used + n > size:
                yield " ".join(current)
                current, used = [sentence], n
            else:
                current.append(sentence)
                used += n
        if current:
            yield " ".join(current)
    found = [chunk.replace(" \n ", "\n").strip() for chunk in chunks(sentences_with_newlines(document, sent_tokenize) or [""])]
    return [chunk for chunk in found if chunk != ""] or [""]


def messages(document, claim):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.replace("[DOCUMENT]", document).replace("[CLAIM]", claim)}]


def support_probability(top):
    """MiniCheck's get_support_prob: P(yes) from the first token's [(decoded token, log-probability)]."""
    return sum(math.exp(logprob) for token, logprob in top if (token or "").lower() == "yes")


def answer_mass(top):
    """The probability the tokens reading "yes" or "no" carry."""
    return sum(math.exp(logprob) for token, logprob in top if (token or "").lower() in ("yes", "no"))


class MiniCheck:
    """Bespoke-MiniCheck-7B on vLLM (GPU node)."""

    def __init__(self, settings):
        import torch
        from nltk import sent_tokenize
        from vllm import LLM, SamplingParams

        self.sent_tokenize = sent_tokenize
        self.dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"
        self.llm = LLM(model=settings["model"], dtype=self.dtype, trust_remote_code=True, seed=settings["seed"],
                       max_model_len=settings["max_model_len"], gpu_memory_utilization=settings["gpu_memory_utilization"],
                       enable_prefix_caching=False)
        self.tokenizer = self.llm.get_tokenizer()
        stop = [self.tokenizer.eos_token_id]
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot is not None:
            stop.append(eot)
        self.params = SamplingParams(temperature=0, max_tokens=1, stop_token_ids=stop, logprobs=5)
        self.size = settings["max_model_len"] - RESERVED

    def count(self, text):
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def prompt(self, document, claim):
        return self.tokenizer.apply_chat_template(messages(document, claim), add_generation_prompt=True, tokenize=False)

    def __call__(self, pairs):
        """[(P(yes), the first token's top log-probabilities)] of each (document, claim), its best chunk's."""
        prompts, owner = [], []
        for i, (document, claim) in enumerate(pairs):
            for chunk in document_chunks(document, self.size, self.count, self.sent_tokenize):
                prompts.append(self.prompt(chunk, claim))
                owner.append(i)
        best = [None] * len(pairs)
        for i, output in zip(owner, self.llm.generate(prompts, self.params, use_tqdm=False)):
            top = [(entry.decoded_token, entry.logprob) for entry in output.outputs[0].logprobs[0].values()]
            p = support_probability(top)
            if best[i] is None or p > best[i][0]:
                best[i] = (p, top)
        return best


def check_example(judge, threshold):
    """(passed, what was found) on the model card's example."""
    document, claims = EXAMPLE
    found = judge([(document, claim) for claim, _ in claims])
    labels = [int(p > threshold) for p, _ in found]
    mass = min(answer_mass(top) for _, top in found)
    passed = labels == [label for _, label in claims] and mass >= 0.5
    return passed, {"probabilities": [round(p, 4) for p, _ in found], "labels": labels, "yes_no_mass": round(mass, 4),
                    "top": [[[token, round(logprob, 3)] for token, logprob in top] for _, top in found]}


# ------------------------------------------------------------------ the pairs

def collect(roots, rows, run, split, refusal, hedge, gap, passage="cited"):
    """({row: [(passage, claim)]} of the rows scored under the roots, [rows not scored yet]); passage "all": every
    sentence against all five documents."""
    found, unscored = {}, []
    for row in rows:
        pairs = []
        for dataset in posthoc.DATASETS:
            result = posthoc.first_existing(roots, row, run, f"{dataset}.result.json")
            if result is None:
                unscored.append(row)
                break
            for item, plain in posthoc.scored_items(os.path.dirname(result), dataset):
                if refusal(plain["output"]):
                    continue
                asked = posthoc.risk_pairs(item, posthoc._sentences(item, dataset, split, gap), hedge)
                if passage == "all":
                    documents = posthoc.all_documents(item)
                    pairs += [(documents, claim) for _, _, claim in asked if claim]
                else:
                    pairs += [(cited, claim) for _, cited, claim in asked if cited is not None]
        else:
            found[row] = pairs
    return found, unscored


def cache_folders(roots, cfg):
    model = os.path.basename(cfg["minicheck"]["model"].rstrip("/"))
    return [os.path.join(root, CACHE, model) for root in roots]


def known_verdicts(roots, cfg):
    return TrueVerdicts([folder for folder in cache_folders(roots, cfg) if os.path.isdir(folder)])


def pending(args, cfg):
    """(the pairs of each row, rows not scored, the verdicts already kept, the pairs still to judge)."""
    split = args.split or nltk_splitter()
    rows = args.names or posthoc.report_rows(cfg["posthoc"])
    found, unscored = collect(args.trust, rows, cfg["posthoc"]["run"], split, posthoc.refusal_reader(cfg),
                              cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg), getattr(args, "passage", "cited"))
    known = known_verdicts(args.trust, cfg)
    todo = list(dict.fromkeys(pair for pairs in found.values() for pair in pairs if known.get(*pair) is None))
    return found, unscored, known, todo


def count(args, cfg):
    found, unscored, known, todo = pending(args, cfg)
    for row, pairs in found.items():
        judged = sum(known.get(*pair) is not None for pair in pairs)
        print(f"{row}：{len(pairs)} 句，MiniCheck 已判 {judged}")
    if unscored:
        print("还没打分、不判的行：" + " ".join(unscored))
    unique = len({pair for pairs in found.values() for pair in pairs})
    print(f"共 {unique} 对（去重），还要判 {len(todo)} 对。")
    return 0


# ------------------------------------------------------------------ judging (GPU node)

def check_environment(cfg):
    """What judging needs on this machine, as messages; [] when all is there."""
    problems = []
    for module in ("vllm", "torch", "sentencepiece"):
        try:
            __import__(module)
        except ImportError as error:
            problems.append(f"导入 {module} 失败（{error}）：要在 trust_eval 环境里跑。")
    try:
        import nltk
        nltk.sent_tokenize("One sentence. Another one.")
    except LookupError:
        problems.append("NLTK 没有分句数据（punkt_tab）。")
    except ImportError:
        problems.append("没有装 nltk。")
    if not os.path.exists(os.path.join(cfg["minicheck"]["model"], "config.json")):
        problems.append(f"模型 {cfg['minicheck']['model']} 不在（minicheck.model），先用 download_model.py 下载提交 "
                        f"{cfg['minicheck']['revision']}。")
    return problems


def versions():
    found = {}
    for module in ("vllm", "torch", "transformers"):
        try:
            found[module] = __import__(module).__version__
        except (ImportError, AttributeError):
            found[module] = None
    return found


def judge(args, cfg, example_only=False):
    settings = cfg["minicheck"]
    problems = check_environment(cfg)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    todo = []
    if not example_only:
        found, unscored, _, todo = pending(args, cfg)
        if unscored:
            print("还没打分、不判的行：" + " ".join(unscored), flush=True)
        print(f"{len(found)} 行，还要判 {len(todo)} 对。", flush=True)
        if not todo:
            return 0
    started = time.time()
    model = MiniCheck(settings)
    passed, example = check_example(model, settings["threshold"])
    print(f"模型卡的例子：P(yes) {example['probabilities']}，标签 {example['labels']}（应为 [1, 0]），"
          f"yes / no 的概率合计至少 {example['yes_no_mass']}", flush=True)
    if not passed:
        print("例子没过，不判：" + json.dumps(example["top"], ensure_ascii=False), file=sys.stderr)
        return 1
    if example_only:
        return 0
    folder = cache_folders(args.trust, cfg)[0]
    os.makedirs(folder, exist_ok=True)
    own = os.path.join(folder, f"{socket.gethostname()}-{os.getpid()}-{int(time.time())}.jsonl")
    supported = 0
    for start in range(0, len(todo), settings["batch"]):
        batch = todo[start:start + settings["batch"]]
        lines = []
        for (passage, claim), (p, _) in zip(batch, model(batch)):
            label = int(p > settings["threshold"])
            supported += label
            lines.append(json.dumps({"k": true_key(passage, claim), "v": label, "p": round(p, 6)}) + "\n")
        with open(own, "a", encoding="utf-8") as f:
            f.writelines(lines)
        print(f"已判 {start + len(batch)} / {len(todo)} 对（{time.time() - started:.0f} 秒）", flush=True)
    note = os.path.join(folder, "judge_runs.json")
    runs = posthoc._json(note) if os.path.exists(note) else []
    runs.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(), "file": os.path.basename(own),
                 "pairs": len(todo), "supported": supported, "seconds": round(time.time() - started), "dtype": model.dtype,
                 "settings": settings, "versions": versions(), "example": example})
    _write(note, json.dumps(runs, indent=2, ensure_ascii=False))
    print(f"判完 {len(todo)} 对，算支持的 {supported}；判定 -> {own}", flush=True)
    return 0


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("count", "check", "judge"))
    parser.add_argument("names", nargs="*", help="rows (default: every row posthoc.py report reads)")
    parser.add_argument("--trust", nargs="+", default=["outputs_trust"], help="where rows are scored; verdicts go under the first")
    parser.add_argument("--passage", choices=("cited", "all"), default="cited",
                        help="cited: the documents a sentence cites (the risk); all: all five documents (plan 11-18, shown only)")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_intermixed_args(argv)         # "judge --passage all <rows>" as well as "judge <rows> --passage all"
    cfg = load_config(args.config, args.set)
    args.split = split
    if args.command == "count":
        return count(args, cfg)
    return judge(args, cfg, example_only=args.command == "check")


if __name__ == "__main__":
    sys.exit(main())
