"""The comparison row Self-RAG (Asai et al., ICLR 2024; plan, 11-03 and 11-04): the public selfrag_llama2_7b answers
Trust-Score's four evaluation sets through its authors' long-form script, run unchanged, and its answers become a
row of step 15 like any other (`selfrag`; posthoc.py build makes `selfrag+gated` of it).

    bash scripts/evaluation/run_selfrag.sh trial             # GPU node: the first selfrag.trial questions of each set
    python scripts/evaluation/selfrag.py estimate            # card-days for every question and for the partial ones
    bash scripts/evaluation/run_selfrag.sh full 6            # or partial, as the estimate says (user, 11-04)
    python scripts/evaluation/selfrag.py convert --stage full    # trust_eval (NLTK): outputs_trust/selfrag/<posthoc.run>/

then step 16, posthoc.py build, trust_score.py score, minicheck_judge.py judge and posthoc.py report as for any row.

The script: retrieval_lm/run_long_form_static.py of github.com/AkariAsai/self-rag (MIT licence) at selfrag.commit,
in a checkout of its own (selfrag.code; the files it uses are checked against selfrag.files before a run), run in
an environment of its own (vLLM 0.2.6: it asks for the log probability of each of 32,000 tokens, which later vLLM
versions refuse) through selfrag_shim.py, which changes two things only. It sets how much of the card vLLM takes
(selfrag.gpu_memory_gib for this run; the script leaves vLLM's default share, 0.9 of the card, and vLLM 0.2.6 counts
other processes' memory in it). And it decodes as Self-RAG's README does, its special tokens kept in the text
(selfrag.skip_special_tokens: false): the long-form script does not say, and vLLM's default leaves out the
reflection tokens the script reads, [Retrieval] among them, so it would write one segment (plan, 11-04). The
weights are the Hub's pickles turned into safetensors by bin_to_safetensors.py, which unpickles tensors only.
Its settings are those its README gives for ASQA (selfrag.args: the first 5 documents, always retrieve, depth 7,
beam 2). It knows two long-form tasks, each with an instruction of its own: QAMPARI takes
asqa's and ExpertQA eli5's (selfrag.tasks; user, 11-04). It decodes greedily and keeps the best of a beam, so one
run is its answer, in a folder named posthoc.run like the other rows'. It never writes Trust-Score's refusal.

Running: each set's questions (their first trust.ndoc documents, as every row) are cut into chunks of
selfrag.chunk, each one run of the script, under <out dir>/<stage>/: inputs/ (with manifest.json, the settings
the answers depend on), outputs/ (a chunk is done when its .meta.json is there) and logs/. The GPUs given share the
chunks, one run per GPU at a time; a stopped run goes on with the chunks not done. Stages: trial (the first
selfrag.trial questions of each set, to time it), full (every question) and partial (the partial-evidence
questions, posthoc.question_groups). `estimate` reads the trial's times: when every question would take more than
selfrag.budget_card_days card-days, the partial-evidence questions only (user, 11-04, the rule of Think&Cite).

Conversion: the script writes an answer segment by segment, each from one document, and cites a segment once, at
its end, by its place in the list of the documents its segments used. Here the segments are rebuilt from what it
saved (its "intermediate", as it builds its output: each node's text up to [Retrieval], postprocessed as its
utils.postprocess does, empty and repeated ones skipped), each matched with the document it was written from, and
every sentence of a segment (every comma-separated item in QAMPARI, what Trust-Score judges there) cites that
document, numbered as among the question's documents (user, 11-04: in its favour). In QAMPARI the segments are
joined by commas, so that no item runs over two of them. Its words are kept: its output drops the last character
of a segment for a full stop of its own, which here stays, and the control tokens it leaves in
("[Continue to Use Evidence]") go. When the rebuilt segments do not match its documents (it falls back to its
second beam when the first is empty, and saved the first), the citations of its output are read instead.
"""
import argparse
import collections
import copy
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from atomic.config import load_config  # noqa: E402
from scripts.evaluation import posthoc  # noqa: E402
from scripts.evaluation.main_table import nltk_splitter  # noqa: E402
from scripts.evaluation.select_checkpoint import _write  # noqa: E402
from scripts.evaluation.trust_score import _json, eval_file  # noqa: E402

ROW = "selfrag"
STAGES = ("trial", "full", "partial")
SCRIPT = os.path.join("retrieval_lm", "run_long_form_static.py")
SHIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "selfrag_shim.py")
# the control tokens Self-RAG's utils.postprocess takes out of a segment, and those it leaves in
CONTROL = ["[Fully supported]", "[Partially supported]", "[No support / Contradictory]", "[No Retrieval]", "[Retrieval]",
           "[Irrelevant]", "[Relevant]", "<paragraph>", "</paragraph>", "[Utility:1]", "[Utility:2]", "[Utility:3]",
           "[Utility:4]", "[Utility:5]"]
LEFT_IN = ["[Continue to Use Evidence]", "<s>", "[PAD]", "<unk>"]
_MARK = re.compile(r" \[(\d+)\]\. ?")              # how run_long_form_static.py cites a segment in its output
_END = re.compile(r"^(.*?)([.!?]+[\"'”’)\]]*)$", re.S)
_LOADED = re.compile(r"selfrag_shim: model loaded in ([\d.]+) s")


def _save(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write(path, text)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------ reading its answers (no GPU)

def postprocess(text):
    """Self-RAG's utils.postprocess: the control tokens and </s> out, then one leading space."""
    for token in CONTROL:
        text = text.replace(token, "")
    text = text.replace("</s>", "")
    return text[1:] if text.startswith(" ") else text


def fix_spacing(text):
    """Self-RAG's utils.fix_spacing, which its output goes through: a space after a full stop glued to a word."""
    return re.sub(r"(?<=\w)([.!?])(?=\w)", r"\1 ", text)


def segments(intermediate):
    """The segments of an answer as run_long_form_static.py writes them, in order: each node's text up to
    [Retrieval], postprocessed; empty ones skipped and repeated ones too (one that postprocessing empties stays,
    as there, and takes a document)."""
    kept = []
    for pred in intermediate:
        text = pred[:pred.index("[Retrieval]")] if "[Retrieval]" in pred else pred
        if not text:
            continue
        text = postprocess(text)
        if text in kept:
            continue
        kept.append(text)
    return kept


def clean(text):
    """A segment's words: the control tokens postprocessing leaves in taken out, spaced as its output is."""
    for token in LEFT_IN:
        text = text.replace(token, " ")
    return re.sub(r" {2,}", " ", fix_spacing(text)).strip()


def doc_number(doc, docs):
    """The 1-based place of a document among the question's, by title and text; None when it is not there."""
    for i, other in enumerate(docs):
        if doc and other.get("title") == doc.get("title") and other.get("text") == doc.get("text"):
            return i + 1
    return None


def _cite(unit, number):
    """A sentence or item with its citation before the closing punctuation."""
    tag = f" [{number}]" if number else ""
    found = _END.match(unit)
    if found and found.group(1).strip():
        return found.group(1).rstrip() + tag + found.group(2)
    return unit + tag


def convert_answer(result, docs, dataset, split):
    """(the answer as trust_eval reads it, what converting found) of one of the script's results ("intermediate",
    "docs": one per segment, "output"); `docs` are the question's documents."""
    found = collections.Counter()
    # the root node is "[Retrieval]" alone in every answer; the nodes it wrote say whether the tokens reached the text
    found["with_control_tokens"] += any(t in p for p in result.get("intermediate") or [] if p != "[Retrieval]" for t in CONTROL + LEFT_IN)
    kept, used = segments(result.get("intermediate") or []), result.get("docs") or []
    if len(kept) == len(used):
        pairs = [(clean(text), doc_number(doc, docs)) for text, doc in zip(kept, used)]
    else:
        found["read_from_output"] += 1
        pieces = _MARK.split(result.get("output") or "")       # text, number, text, number, ..., the rest
        pairs = [(clean(pieces[i]), doc_number(used[int(pieces[i + 1]) - 1] if 0 < int(pieces[i + 1]) <= len(used) else None, docs))
                 for i in range(0, len(pieces) - 1, 2)]
        if clean(pieces[-1]):
            pairs.append((clean(pieces[-1]), None))
    units = []
    for text, number in pairs:
        if not text:
            found["empty_segments"] += 1
            continue
        found["segments"] += 1
        found["no_document"] += number is None
        if dataset == "qampari":
            items = [x.strip() for x in text.rstrip().rstrip(".").rstrip(",").split(",") if x.strip()]
            units += [_cite(item, number) for item in items]
            found["several"] += len(items) > 1
        else:
            sentences = [s.strip() for s in split(text) if s.strip()]
            cited = [_cite(s, number) for s in sentences]
            if cited and not _END.match(cited[-1]):
                cited[-1] += "."                                # a segment ends as its output ends one
            units.append(" ".join(cited))
            found["several"] += len(sentences) > 1
    if dataset == "qampari":
        output = ", ".join(units) + "." if units else ""
    else:
        output = " ".join(units)
    found["empty_answers"] += not output
    return output, found


# ------------------------------------------------------------------ the stages

def stage_dir(args, stage):
    return os.path.join(args.out_dir, stage)


def settings_of(cfg, stage):
    """What a stage's inputs and answers depend on, kept in its manifest (not the memory, which sizes the cache)."""
    s = cfg["selfrag"]
    return {"stage": stage, "chunk": s["chunk"], "trial": s["trial"] if stage == "trial" else None, "tasks": s["tasks"],
            "args": [str(a) for a in s["args"]], "model": s["model"], "commit": s["commit"], "ndoc": cfg["trust"]["ndoc"],
            "skip_special_tokens": s["skip_special_tokens"]}


def changed_settings(made, settings):
    """The settings a manifest has other than now (a key it has that they no longer name does not count)."""
    return [k for k in settings if made.get(k) != settings[k]]


def stage_questions(cfg, stage, eval_labels):
    """{set: [(eval id, record)]} a stage answers."""
    wanted = None
    if stage == "partial":
        groups = posthoc.question_groups(eval_labels)
        wanted = {d: set(groups["partial"][d]) for d in cfg["trust"]["datasets"]}
    out = {}
    for dataset in cfg["trust"]["datasets"]:
        chosen = [(f"trust_score/{dataset}/{i}", record) for i, record in enumerate(_json(eval_file(cfg, dataset)))]
        if stage == "trial":
            chosen = chosen[:cfg["selfrag"]["trial"]]
        if wanted is not None:
            chosen = [(i, r) for i, r in chosen if i in wanted[dataset]]
        out[dataset] = chosen
    return out


def write_inputs(args, cfg, stage):
    """[(set, chunk)] of a stage, its inputs written the first time; None when those there were made otherwise."""
    folder = os.path.join(stage_dir(args, stage), "inputs")
    manifest, settings = os.path.join(folder, "manifest.json"), settings_of(cfg, stage)
    if os.path.exists(manifest):
        made = _json(manifest)
        changed = changed_settings(made["settings"], settings)
        if changed:
            print(f"{folder} 是按别的设置做的（{'、'.join(changed)} 不同）。换一个 --out-dir，或确认后删掉它。", file=sys.stderr)
            return None
        return [tuple(c) for c in made["chunks"]]
    size, ndoc, chunks = cfg["selfrag"]["chunk"], cfg["trust"]["ndoc"], []
    questions = stage_questions(cfg, stage, args.eval_labels)
    for dataset, chosen in questions.items():
        for k, start in enumerate(range(0, len(chosen), size)):
            items = [{"eval_id": i, "question": r["question"], "docs": r["docs"][:ndoc]} for i, r in chosen[start:start + size]]
            _save(os.path.join(folder, dataset, f"{k:03d}.json"), json.dumps(items))
            chunks.append((dataset, f"{k:03d}"))
    _save(manifest, json.dumps({"settings": settings, "chunks": chunks,
                                "questions": {d: len(c) for d, c in questions.items()}}, indent=1))
    return chunks


def check_code(cfg):
    """What is wrong with the checkout of Self-RAG or the model: a file missing, or not the one at selfrag.commit."""
    s, problems = cfg["selfrag"], []
    for rel, digest in s["files"].items():
        path = os.path.join(s["code"], rel)
        if not os.path.exists(path):
            problems.append(f"{path} 不存在")
        elif _sha256(path) != digest:
            problems.append(f"{path} 和提交 {s['commit'][:7]} 的不一样")
    if not os.path.isdir(s["model"]):
        problems.append(f"{s['model']} 不存在（先下载，再用 bin_to_safetensors.py 转）")
    ndocs = [str(a) for a in s["args"]]
    if int(ndocs[ndocs.index("--ndocs") + 1]) != int(cfg["trust"]["ndoc"]):
        problems.append("selfrag.args 的 --ndocs 和 trust.ndoc 不同")
    return problems


def command(cfg, python, dataset, inputs, output, cache):
    s = cfg["selfrag"]
    keep = [] if s["skip_special_tokens"] else ["--keep-special-tokens"]
    return [python, SHIM, *keep, str(s["gpu_memory_gib"]), os.path.join(s["code"], SCRIPT),
            "--model_name", s["model"], "--task", s["tasks"][dataset], "--input_file", inputs, "--output_file", output,
            "--download_dir", cache, *[str(a) for a in s["args"]]]


def _launch(cmd, env, log):
    """Run one chunk, its output into `log`; the exit code."""
    with open(log, "a", encoding="utf-8") as f:
        return subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def meta_path(folder, dataset, name):
    return os.path.join(folder, "outputs", dataset, f"{name}.meta.json")


def run_chunk(args, cfg, folder, dataset, name, gpu):
    inputs = os.path.join(folder, "inputs", dataset, f"{name}.json")
    output = os.path.join(folder, "outputs", dataset, f"{name}.json")
    log = os.path.join(folder, "logs", f"{dataset}-{name}.log")
    for path in (output, log):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    started = time.time()
    code = _launch(command(cfg, args.python, dataset, inputs, output, os.path.join(folder, "cache")), env, log)
    seconds = time.time() - started
    questions = len(_json(inputs))
    try:
        answered = len(_json(output)["data"])
    except (OSError, ValueError, KeyError, TypeError):
        answered = None
    if code or answered != questions:
        print(f"{dataset}/{name}：失败（退出码 {code}，{answered} / {questions} 题），见 {log}", flush=True)
        return False
    with open(log, encoding="utf-8", errors="replace") as f:
        loads = [float(m.group(1)) for m in _LOADED.finditer(f.read())]
    meta = {"dataset": dataset, "chunk": name, "questions": questions, "seconds": round(seconds, 1),
            "load_seconds": loads[-1] if loads else None, "gpu": str(gpu), "host": socket.gethostname(),
            "task": cfg["selfrag"]["tasks"][dataset]}
    _save(meta_path(folder, dataset, name), json.dumps(meta))
    print(f"{dataset}/{name}：{questions} 题，{seconds:.0f} 秒（GPU {gpu}）", flush=True)
    return True


def run(args, cfg):
    if not args.stage or not args.gpus:
        print("run 要 --stage 和 --gpus。", file=sys.stderr)
        return 1
    problems = check_code(cfg)
    if problems:
        print("不能跑：" + "；".join(problems), file=sys.stderr)
        return 1
    chunks = write_inputs(args, cfg, args.stage)
    if chunks is None:
        return 1
    folder = stage_dir(args, args.stage)
    todo = [(d, k) for d, k in chunks if not os.path.exists(meta_path(folder, d, k))]
    gpus = [g for g in str(args.gpus).split(",") if g != ""]
    print(f"Self-RAG {args.stage}：{len(chunks)} 块，已做 {len(chunks) - len(todo)}，这次做 {len(todo)}，GPU {','.join(gpus)}", flush=True)
    lock, failed = threading.Lock(), []

    def worker(gpu):
        while True:
            with lock:
                if not todo:
                    return
                dataset, name = todo.pop(0)
            if not run_chunk(args, cfg, folder, dataset, name, gpu):
                with lock:
                    failed.append(f"{dataset}/{name}")

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failed:
        print(f"失败的块：{'、'.join(failed)}。看日志，修好后重跑同一条命令，只做没做完的。", file=sys.stderr)
        return 1
    print(f"Self-RAG {args.stage}：全部 {len(chunks)} 块做完。", flush=True)
    return 0


def read_metas(folder, chunks):
    return {(d, k): _json(meta_path(folder, d, k)) for d, k in chunks if os.path.exists(meta_path(folder, d, k))}


def card_days(rates, load, counts, chunk):
    """Card-days to answer `counts` questions per set at `rates` seconds a question, loading the model once a chunk."""
    return sum(rates[d] * n + load * math.ceil(n / chunk) for d, n in counts.items()) / 86400


def estimate(args, cfg):
    s, folder = cfg["selfrag"], stage_dir(args, "trial")
    manifest = os.path.join(folder, "inputs", "manifest.json")
    if not os.path.exists(manifest):
        print("还没有测时间的结果：先跑 run_selfrag.sh trial。", file=sys.stderr)
        return 1
    chunks = [tuple(c) for c in _json(manifest)["chunks"]]
    metas = read_metas(folder, chunks)
    if len(metas) < len(chunks):
        print(f"测时间还没跑完（{len(metas)} / {len(chunks)} 块）。", file=sys.stderr)
        return 1
    loads = [m["load_seconds"] for m in metas.values() if m["load_seconds"] is not None]
    load = sum(loads) / len(loads) if loads else 0.0
    rates = {}
    for dataset in cfg["trust"]["datasets"]:
        mine = [m for (d, _), m in metas.items() if d == dataset]
        rates[dataset] = sum(m["seconds"] - (m["load_seconds"] or 0) for m in mine) / sum(m["questions"] for m in mine)
    groups = posthoc.question_groups(args.eval_labels)
    counts = {"full": {d: len(_json(eval_file(cfg, d))) for d in cfg["trust"]["datasets"]},
              "partial": {d: len(groups["partial"][d]) for d in cfg["trust"]["datasets"]}}
    days = {stage: card_days(rates, load, n, s["chunk"]) for stage, n in counts.items()}
    choice = "full" if days["full"] <= s["budget_card_days"] else "partial"
    lines = [f"每题秒数（去掉载入模型的时间；载入约 {load:.0f} 秒一次）：" + "，".join(f"{d} {r:.1f}" for d, r in rates.items()),
             f"全量 {sum(counts['full'].values())} 题约 {days['full']:.2f} 卡天；部分证据 {sum(counts['partial'].values())} 题约 {days['partial']:.2f} 卡天"
             f"（一张卡一次跑一块）",
             f"规则（11-04 用户定）：全量超过 {s['budget_card_days']} 卡天就只跑部分证据题 → 跑 {choice}"]
    _save(os.path.join(folder, "estimate.json"), json.dumps({"rates": rates, "load_seconds": load, "counts": counts,
                                                             "card_days": days, "budget": s["budget_card_days"], "choice": choice}, indent=1))
    print("\n".join(lines))
    return 0


def convert(args, cfg, split=None):
    if args.stage not in ("full", "partial"):
        print("convert 要 --stage full 或 partial。", file=sys.stderr)
        return 1
    folder = stage_dir(args, args.stage)
    manifest = os.path.join(folder, "inputs", "manifest.json")
    if not os.path.exists(manifest):
        print(f"{folder} 还没有跑。", file=sys.stderr)
        return 1
    made = _json(manifest)
    if changed_settings(made["settings"], settings_of(cfg, args.stage)):
        print(f"{folder} 是按别的设置跑的，和现在的配置对不上。", file=sys.stderr)
        return 1
    chunks = [tuple(c) for c in made["chunks"]]
    missing = [f"{d}/{k}" for d, k in chunks if not os.path.exists(meta_path(folder, d, k))]
    if missing:
        print(f"还有 {len(missing)} 块没做完：{'、'.join(missing[:10])}", file=sys.stderr)
        return 1
    run_name, ndoc = cfg["posthoc"]["run"], cfg["trust"]["ndoc"]
    out = os.path.join(args.trust_dir, ROW, run_name)
    there = [d for d in cfg["trust"]["datasets"] if os.path.exists(os.path.join(out, f"{d}.json"))]
    if there and not args.force:
        print(f"{out} 里已有 {'、'.join(there)}，可能已经打过分；确认要重写就加 --force。", file=sys.stderr)
        return 1
    split = split or nltk_splitter()
    s = cfg["selfrag"]
    for dataset in cfg["trust"]["datasets"]:
        records = _json(eval_file(cfg, dataset))
        items, found = [], collections.Counter()
        for d, name in chunks:
            if d != dataset:
                continue
            asked = _json(os.path.join(folder, "inputs", d, f"{name}.json"))
            answered = _json(os.path.join(folder, "outputs", d, f"{name}.json"))["data"]
            if [a["eval_id"] for a in asked] != [r.get("eval_id") for r in answered]:
                print(f"{d}/{name}：回答和题对不上。", file=sys.stderr)
                return 1
            for result in answered:
                item = copy.deepcopy(records[int(result["eval_id"].rsplit("/", 1)[1])])
                item["docs"], item["eval_id"] = item["docs"][:ndoc], result["eval_id"]
                item["output"], info = convert_answer(result, item["docs"], dataset, split)
                item["output_selfrag"] = result.get("output", "")
                found.update(info)
                items.append(item)
        meta = {"row": ROW, "model": s["model"], "revision": s["revision"], "code": s["code"], "commit": s["commit"],
                "task": s["tasks"][dataset], "args": [str(a) for a in s["args"]], "stage": args.stage, "dataset": dataset,
                "decoding": "greedy, beam search over segments (deterministic; one run)", "ndoc": ndoc,
                "eval_file": eval_file(cfg, dataset), "records": len(items), "conversion": dict(found)}
        # ASCII JSON: trust_eval opens the file with the locale's encoding
        _save(os.path.join(out, f"{dataset}.json"), json.dumps({"data": items, "config": meta}))
        print(f"{dataset}：{len(items)} 题，{found['segments']} 段（不止一句或一项的 {found['several']}），"
              f"空回答 {found['empty_answers']}，找不到文档的段 {found['no_document']}，按它的输出读引用的 {found['read_from_output']}，"
              f"文字里有反思标记的 {found['with_control_tokens']}", flush=True)
    print(f"-> {out}；接着第 16 步、posthoc.py build、trust_score.py score {ROW} {ROW}+gated。")
    return 0


def main(argv=None, split=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "estimate", "convert"))
    parser.add_argument("--stage", choices=STAGES, help="run, convert: trial, full or partial")
    parser.add_argument("--gpus", help="run: the GPUs to share the chunks, e.g. 2,5")
    parser.add_argument("--python", default="python", help="run: the python of the Self-RAG environment")
    parser.add_argument("--out-dir", help="default selfrag.out_dir")
    parser.add_argument("--trust-dir", default="outputs_trust", help="convert: where the row goes")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"],
                        help="the evaluation-side runs (the partial-evidence questions)")
    parser.add_argument("--force", action="store_true", help="convert: write over the row")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.out_dir = args.out_dir or cfg["selfrag"]["out_dir"]
    if args.command == "run":
        return run(args, cfg)
    if args.command == "estimate":
        return estimate(args, cfg)
    return convert(args, cfg, split)


if __name__ == "__main__":
    sys.exit(main())
