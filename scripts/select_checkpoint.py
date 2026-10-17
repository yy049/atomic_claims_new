"""Step 14b: pick the checkpoint of a fine-tuned version by generating on its validation split.

    python scripts/select_checkpoint.py generate evidence align   # GPU node, environment with vLLM
    python scripts/select_checkpoint.py score evidence align      # anywhere, from the generations

`generate` runs every checkpoint of <models-root>/sft-<version>/ (checkpoint-<step>, from
scripts/train_sft.sh) over the validation split <data-root>/<version>/sft/test.jsonl
(scripts/export_training.py; a second training run of a version, <version>-seed<N> from SEED=<N>
scripts/train_sft.sh, uses the version's split), one checkpoint at a time, each in a process of its own (vLLM does
not give its GPU memory back), and writes <out-dir>/<version>/checkpoint-<step>.jsonl, one line
per record (the output, the target answer, how generation ended), then checkpoint-<step>.json
with the settings. The prompt is the record's user message in the checkpoint's own chat template
(the one Trust-Align trained with, saved beside the weights), handed to vLLM as text with the
decoding of Trust-Score's evaluation (select.*), the way trust_eval's batch_generate does it: the
checkpoint picked here sees the same kind of input as in the evaluation. A checkpoint whose .json
exists is skipped; delete it to redo that checkpoint. scripts/run_select.sh runs this in the
background on the GPU node, one GPU per version.

`score` reads every output from its text alone. A refusal is what Trust-Score counts as one:
partial_ratio of select.refusal_flag and the output, both through its normalize_answer, above
select.refusal_threshold. partial_ratio is fuzzywuzzy's own where it is installed (the trust_eval
environment, where python-Levenshtein finds the matching blocks: run `score` there for Trust-Score's
exact numbers), else the same algorithm on difflib, which can differ by a point near the threshold. Any other output is a marked answer when it has targets.hedge_mark,
else an answer. The target answers are read the same way, and a checkpoint scores the mean F1
over the classes the version's targets have (evidence: refuse / marked / answer; align, which
never marks: refuse / answer, a marked output counting as an answer). Each score is averaged
with select.smooth_window checkpoints on either side (fewer at the ends) and the highest
average is picked, the later checkpoint on a tie; a pick before select.earliest_step is
reported for discussion instead. Also reported, not used in the pick: the share of marked
outputs against the targets', outputs citing a document the prompt does not have, the mean
length of the answers, cut-off outputs, and the validation perplexity (trainer_state.json).
The result goes to <out-dir>/<version>/selection.json.
"""
import argparse
import collections
import difflib
import json
import os
import re
import string
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from atomic.config import load_config  # noqa: E402
from atomic.evidence import citations  # noqa: E402

try:
    from fuzzywuzzy import fuzz as _fuzz       # what trust_eval calls
except ImportError:
    _fuzz = None

CLASSES = ("refuse", "marked", "answer")
CLASS_NAMES = {"refuse": "拒答", "marked": "带标记作答", "answer": "作答"}
_CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")
_DOCUMENT = re.compile(r"^Document \[(\d+)\]", re.M)
_SEED_RUN = re.compile(r"-seed\d+$")       # sft-<version>-seed<N>: another training run of <version>


def normalize_answer(text):
    """Trust-Score's normalisation before matching (trust_eval.utils.normalize_answer)."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def matcher():
    """Which partial_ratio `behaviour` uses."""
    if _fuzz is None:
        return "difflib (fuzzywuzzy 0.18's algorithm, reimplemented)"
    return f"fuzzywuzzy ({getattr(_fuzz, 'SequenceMatcher', type(None)).__module__})"


def partial_ratio(s1, s2):
    """fuzzywuzzy's fuzz.partial_ratio, which trust_eval uses: the best match of the shorter
    string against a window of the longer one, 0-100. Without fuzzywuzzy, its algorithm as
    version 0.18 runs it without python-Levenshtein (difflib)."""
    if _fuzz is not None:
        return _fuzz.partial_ratio(s1, s2)
    if s1 == s2:
        return 100
    if not s1 or not s2:
        return 0
    shorter, longer = (s1, s2) if len(s1) <= len(s2) else (s2, s1)
    scores = []
    for block in difflib.SequenceMatcher(None, shorter, longer).get_matching_blocks():
        start = max(block[1] - block[0], 0)
        ratio = difflib.SequenceMatcher(None, shorter, longer[start:start + len(shorter)]).ratio()
        if ratio > .995:
            return 100
        scores.append(ratio)
    return int(round(100 * max(scores)))


def behaviour(text, cfg):
    """refuse / marked / answer: what a response does, read from its text."""
    select = cfg["select"]
    if partial_ratio(normalize_answer(select["refusal_flag"]), normalize_answer(text)) > select["refusal_threshold"]:
        return "refuse"
    return "marked" if cfg["targets"]["hedge_mark"] in text else "answer"


def mean_f1(pairs, classes):
    """Mean over `classes` of the F1 of each class, from (target, output) pairs."""
    scores = []
    for c in classes:
        hit = sum(t == c and o == c for t, o in pairs)
        wrong = sum(t != c and o == c for t, o in pairs) + sum(t == c and o != c for t, o in pairs)
        scores.append(2 * hit / (2 * hit + wrong) if hit + wrong else 0.0)
    return sum(scores) / len(scores)


def smooth(values, window):
    """Every value averaged with up to `window` neighbours on each side."""
    return [sum(part) / len(part) for part in
            (values[max(0, i - window):i + window + 1] for i in range(len(values)))]


def pick(smoothed):
    """Index of the highest smoothed score, the later one on a tie."""
    return max(range(len(smoothed)), key=lambda i: (round(smoothed[i], 10), i))


def checkpoints(model_dir):
    """[(step, path)] of the checkpoint-<step> directories of a training run, by step."""
    found = [(int(m[1]), os.path.join(model_dir, name)) for name in os.listdir(model_dir)
             if (m := _CHECKPOINT.match(name)) and os.path.isdir(os.path.join(model_dir, name))]
    return sorted(found)


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write(path, text):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ generation (GPU node)

def eos_token_ids(checkpoint):
    """The token ids generation stops at: the model's eos_token_id from its config.json, which
    is what trust_eval reads from vLLM's hf_config (read here, as vLLM's engine API changes)."""
    with open(os.path.join(checkpoint, "config.json"), encoding="utf-8") as f:
        eos = json.load(f)["eos_token_id"]
    return eos if isinstance(eos, list) else [eos]


def generate_one(checkpoint, data_path, out_base, cfg):
    """One checkpoint over the validation records with vLLM: <out_base>.jsonl, then <out_base>.json."""
    import vllm
    from vllm import LLM, SamplingParams

    select = cfg["select"]
    records = _jsonl(data_path)
    stop = eos_token_ids(checkpoint)
    started = time.time()
    llm = LLM(checkpoint, dtype="bfloat16", seed=select["seed"], max_model_len=select["max_length"],
              gpu_memory_utilization=select["gpu_memory_utilization"])
    tokenizer = llm.get_tokenizer()
    # as trust_eval's batch_generate: the chat template rendered as text, stop at the model's eos
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": record["messages"][0]["content"]}],
                                             add_generation_prompt=True, tokenize=False) for record in records]
    params = SamplingParams(temperature=select["temperature"], top_p=select["top_p"],
                            max_tokens=select["max_new_tokens"], stop_token_ids=stop)
    lengths = [len(tokenizer(prompt)["input_ids"]) for prompt in prompts]
    fits = [i for i, n in enumerate(lengths) if n < select["max_length"]]     # vLLM rejects longer prompts
    outputs = dict(zip(fits, llm.generate([prompts[i] for i in fits], params, use_tqdm=True)))
    lines = []
    for i, record in enumerate(records):
        out = outputs.get(i)
        text = out.outputs[0].text.strip().replace("<|im_end|>", "").rstrip() if out else ""
        if text.endswith("End."):                        # trust_eval's post-processing
            text = text[:-len("End.")]
        lines.append({"id": record.get("id"), "dataset": record.get("dataset"), "question": record.get("question"),
                      "target": record["messages"][-1]["content"], "target_behaviour": record.get("behaviour"),
                      "ndocs": len(_DOCUMENT.findall(record["messages"][0]["content"])),
                      "output": text, "finish_reason": out.outputs[0].finish_reason if out else "prompt_too_long",
                      "output_tokens": len(out.outputs[0].token_ids) if out else 0, "prompt_tokens": lengths[i]})
    first = list(outputs[fits[0]].prompt_token_ids) if fits else []
    bos = next((k for k, token in enumerate(first) if token != tokenizer.bos_token_id), len(first))
    _write(out_base + ".jsonl", "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    _write(out_base + ".json", json.dumps({
        "checkpoint": checkpoint, "data": data_path, "records": len(records), "too_long": len(records) - len(fits),
        "vllm": vllm.__version__, "select": select, "stop_token_ids": list(params.stop_token_ids),
        "bos_tokens_at_start": bos, "first_prompt": prompts[0] if prompts else None,
        "seconds": round(time.time() - started, 1)}, indent=2, ensure_ascii=False))
    print(f"{checkpoint}: {len(fits)} 条 -> {out_base}.jsonl（{time.time() - started:.0f} 秒）", flush=True)


def generate(args, cfg):
    """Every checkpoint of every version not generated yet, each in a fresh process."""
    for version in args.versions:
        model_dir = os.path.join(args.models_root, f"sft-{version}")
        data = os.path.join(args.data_root, _SEED_RUN.sub("", version), "sft", "test.jsonl")
        for path, what in ((model_dir, "训练输出"), (data, "验证集")):
            if not os.path.exists(path):
                print(f"{version}：{what} {path} 不存在。", file=sys.stderr)
                return 1
        steps = checkpoints(model_dir)
        if not steps:
            print(f"{version}：{model_dir} 下没有 checkpoint-* 目录。", file=sys.stderr)
            return 1
        out_dir = os.path.join(args.out_dir, version)
        os.makedirs(out_dir, exist_ok=True)
        todo = [(step, path) for step, path in steps
                if not os.path.exists(os.path.join(out_dir, f"checkpoint-{step}.json"))]
        print(f"{version}：{len(steps)} 个检查点，已生成 {len(steps) - len(todo)} 个，这次跑 {len(todo)} 个", flush=True)
        for step, path in todo:
            command = [sys.executable, os.path.abspath(__file__), "one", path, data,
                       os.path.join(out_dir, f"checkpoint-{step}")]
            command += (["--config", args.config] if args.config else []) + [f"--set={item}" for item in args.set]
            code = subprocess.call(command)
            if code:
                print(f"{version} checkpoint-{step} 生成失败（退出码 {code}），后面的检查点没有跑。", file=sys.stderr)
                return code
    return 0


# ------------------------------------------------------------------ scoring (anywhere)

def perplexities(model_dir):
    """step -> validation perplexity of a training run (trainer_state.json; the final
    evaluation from eval_results.json at the last step); {} when the files are not there."""
    found = {}
    try:
        with open(os.path.join(model_dir, "trainer_state.json"), encoding="utf-8") as f:
            state = json.load(f)
    except OSError:
        return found
    found.update({h["step"]: h["eval_perplexity"] for h in state["log_history"] if "eval_perplexity" in h})
    try:
        with open(os.path.join(model_dir, "eval_results.json"), encoding="utf-8") as f:
            found.setdefault(state["global_step"], json.load(f)["eval_perplexity"])
    except (OSError, KeyError):
        pass
    return found


def checkpoint_figures(lines, classes, cfg):
    """The score of one checkpoint and the figures reported beside it."""
    read = [(behaviour(line["target"], cfg), behaviour(line["output"], cfg)) for line in lines]
    folded = [(t, o if o in classes else "answer") for t, o in read]
    answers = [line for line, (_, o) in zip(lines, read) if o != "refuse"]
    by_dataset = collections.defaultdict(list)
    for line, pair in zip(lines, folded):
        by_dataset[line.get("dataset")].append(pair)
    return {
        "score": round(mean_f1(folded, classes), 4),
        "by_dataset": {d: round(mean_f1(pairs, classes), 4) for d, pairs in sorted(by_dataset.items())},
        "outputs": dict(collections.Counter(o for _, o in read)),
        "confusion": {f"{t}->{o}": n for (t, o), n in sorted(collections.Counter(folded).items())},
        "marked_share": round(sum(o == "marked" for _, o in read) / len(read), 4),
        "bad_citations": sum(any(not 1 <= n <= line["ndocs"] for n in citations(line["output"])) for line in lines),
        "answer_words": round(sum(len(line["output"].split()) for line in answers) / len(answers), 1) if answers else None,
        "cut_off": sum(line["finish_reason"] == "length" for line in lines),
        "too_long": sum(line["finish_reason"] == "prompt_too_long" for line in lines),
        "empty": sum(not line["output"].strip() for line in lines),
    }


def score_version(version, out_dir, model_dir, cfg):
    """selection.json of one version from its generations; None when there are none."""
    folder = os.path.join(out_dir, version)
    done = sorted((int(m[1]), name) for name in (os.listdir(folder) if os.path.isdir(folder) else [])
                  if (m := re.match(r"^checkpoint-(\d+)\.json$", name)))
    if not done:
        return None
    select = cfg["select"]
    rows, targets = [], None
    for step, name in done:
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            info = json.load(f)
        lines = _jsonl(os.path.join(folder, name[:-len(".json")] + ".jsonl"))
        if targets is None:
            targets = [behaviour(line["target"], cfg) for line in lines]
            classes = [c for c in CLASSES if c in targets]
        rows.append({"step": step, "checkpoint": info["checkpoint"], "records": len(lines),
                     "bos_tokens_at_start": info.get("bos_tokens_at_start"),
                     **checkpoint_figures(lines, classes, cfg)})
    ppl = perplexities(model_dir)
    for row, value in zip(rows, smooth([row["score"] for row in rows], select["smooth_window"])):
        row["smoothed"] = round(value, 4)
        row["perplexity"] = ppl.get(row["step"])
    best = rows[pick([row["smoothed"] for row in rows])]
    first = _jsonl(os.path.join(folder, f"checkpoint-{done[0][0]}.jsonl"))
    disagree = sum((t == "refuse") != (line.get("target_behaviour") == "refuse")
                   for t, line in zip(targets, first) if line.get("target_behaviour"))
    answers = [line for line, t in zip(first, targets) if t != "refuse"]
    result = {
        "version": version, "classes": classes, "select": select, "matcher": matcher(),
        "targets": {c: targets.count(c) for c in classes},
        "target_marked_share": round(targets.count("marked") / len(targets), 4),
        "target_answer_words": round(sum(len(line["target"].split()) for line in answers) / len(answers), 1)
        if answers else None,
        "refusal_read_differently": disagree,
        "picked": {"step": best["step"], "checkpoint": best["checkpoint"], "smoothed": best["smoothed"],
                   "before_earliest_step": best["step"] < select["earliest_step"]},
        "checkpoints": rows,
    }
    _write(os.path.join(folder, "selection.json"), json.dumps(result, indent=2, ensure_ascii=False))
    return result


def print_selection(result, expected=None):
    classes = result["classes"]
    print(f"\n===== {result['version']}：{len(result['checkpoints'])} 个检查点；验证集目标回答 "
          + " / ".join(f"{CLASS_NAMES[c]} {result['targets'][c]}" for c in classes)
          + f"；带标记 {result['target_marked_share']:.1%}，作答平均 {result['target_answer_words']} 词 =====")
    print(f"  认拒答用的 partial_ratio：{result['matcher']}")
    if expected and len(result["checkpoints"]) < expected:
        print(f"  只有 {len(result['checkpoints'])} 个检查点生成完，还差 {expected - len(result['checkpoints'])} 个")
    print("  步数   各档 F1 平均  平滑后   " + " / ".join(CLASS_NAMES[c] for c in CLASSES)
          + "   带标记   越界引用  作答词数  截断  困惑度")
    for row in result["checkpoints"]:
        counts = " / ".join(str(row["outputs"].get(c, 0)) for c in CLASSES)
        mark = " ←" if row["step"] == result["picked"]["step"] else ""
        print(f"  {row['step']:4d}   {row['score']:.4f}      {row['smoothed']:.4f}   {counts:>15}   "
              f"{row['marked_share']:6.1%}   {row['bad_citations']:6d}   {row['answer_words'] or 0:7.1f}  "
              f"{row['cut_off']:4d}  {row['perplexity'] or float('nan'):.3f}{mark}")
    picked = result["picked"]
    print(f"  选中 checkpoint-{picked['step']}（平滑后 {picked['smoothed']:.4f}）：{picked['checkpoint']}")
    if picked["before_earliest_step"]:
        print(f"  注意：选中的检查点早于第 {result['select']['earliest_step']} 步，按事先定的规则先拿来讨论，不直接用。")
    if result["refusal_read_differently"]:
        print(f"  从文本认出的拒答和导出时记的不一致的目标回答：{result['refusal_read_differently']} 条")
    bos = {row["bos_tokens_at_start"] for row in result["checkpoints"]}
    if bos - {1}:
        print(f"  vLLM 收到的提示词开头有 {'/'.join(map(str, sorted(b for b in bos if b is not None)))} 个 "
              f"<|begin_of_text|>（训练时是 1 个）：trust_eval 评测时也是这样传的")


def score(args, cfg):
    shown = False
    for version in args.versions:
        model_dir = os.path.join(args.models_root, f"sft-{version}")
        result = score_version(version, args.out_dir, model_dir, cfg)
        if result is None:
            print(f"{version}：{os.path.join(args.out_dir, version)} 下还没有生成结果。", file=sys.stderr)
            continue
        expected = len(checkpoints(model_dir)) if os.path.isdir(model_dir) else None
        print_selection(result, expected)
        print(f"  详细结果 -> {os.path.join(args.out_dir, version, 'selection.json')}")
        shown = True
    return 0 if shown else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("generate", "score", "one"),
                        help="generate: run the checkpoints (GPU); score: pick from the generations; "
                             "one: a single checkpoint (what generate runs in a process of its own)")
    parser.add_argument("names", nargs="+", help="versions (evidence, align, ...); for one: CHECKPOINT DATA OUT_BASE")
    parser.add_argument("--models-root", default="outputs_models", help="where sft-<version>/ are")
    parser.add_argument("--data-root", default="outputs_train", help="where <version>/sft/test.jsonl are")
    parser.add_argument("--out-dir", default="outputs_select")
    parser.add_argument("--config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.command == "one":
        if len(args.names) != 3:
            parser.error("one takes CHECKPOINT DATA OUT_BASE")
        generate_one(*args.names, cfg)
        return 0
    args.versions = args.names
    return generate(args, cfg) if args.command == "generate" else score(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
