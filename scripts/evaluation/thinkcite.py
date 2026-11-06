"""The comparison row Think&Cite (Li and Ng, ACL 2025; plan, 11-03 and 11-05): its SG-MCTS search with its progress
rewards answers Trust-Score's four evaluation sets with Llama-3-8B-Instruct as the policy, and its answers become a row
of step 15 like any other (`thinkcite`; posthoc.py build makes `thinkcite+gated` of it).

    bash scripts/evaluation/run_thinkcite.sh trial 4         # GPU node: the first thinkcite.trial questions of each set
    python scripts/evaluation/thinkcite.py estimate          # card-days for every question and for the partial ones
    bash scripts/evaluation/run_thinkcite.sh full 8          # or partial, as the estimate says (plan, 11-03)
    python scripts/evaluation/thinkcite.py convert --stage full   # outputs_trust/thinkcite/<posthoc.run>/

then step 16, posthoc.py build, trust_score.py score, minicheck_judge.py judge and posthoc.py report as for any row.

The search: thinkcite_worker.py, in Think&Cite's environment, with its own classes from a checkout of its code at
thinkcite.commit (no licence: run, never copied here; the files it uses are checked against thinkcite.files before a
run). Its settings are its paper's (thinkcite.search: 30 iterations, three children a node, three documents a search,
reflection limit 10, six layers), its rewards its paper's (LLaMA-3-8B-SFR-Iterative-DPO-R against Llama-3-8B-Instruct
for generation progress, TRUE for attribution progress) and its prompts its own (it has ASQA's and QAMPARI's; ELI5 and
ExpertQA take ASQA's: user, 11-05). Its corpus is a question's trust.ndoc documents, as every row's (plan, 11-03; its
paper retrieves among the top 100). Policy: Llama-3-8B-Instruct, our base (plan, 11-03; its paper uses Llama-3.1);
its context is stretched to thinkcite.max_model_len by thinkcite.rope_scaling, since its prompt and six layers of
documents need about 11k tokens (user, 11-05). It samples (temperature 1 for searches, 0.5 for answers) with a fixed
seed, so one run is its answer, in a folder named posthoc.run like the other rows'. It never writes Trust-Score's
refusal.

Running: as selfrag.py: each set's questions cut into chunks of thinkcite.chunk under <out dir>/<stage>/: inputs/
(with manifest.json and worker.json, the settings the answers depend on), outputs/ (a .jsonl a chunk, a line a
question; a chunk is done when its .meta.json is there) and logs/. A run takes thinkcite.cards_per_run cards (vLLM and
GTR on the first, each reward model on the one thinkcite.placement names); the cards given are taken in that many at a
time and share the chunks. A try that stops in vLLM's start-up memory profiling before answering anything (another
job on a shared card changed its memory meanwhile; 11-06) is started again, thinkcite.start_retries times at most,
thinkcite.start_retry_wait seconds apart; every other failure stops the chunk at once. Stages: trial (the first thinkcite.trial of each
set, to time it; user, 11-05), full and partial (the partial-evidence questions). `estimate` reads the trial: when
every question would take more than thinkcite.budget_card_days card-days, the partial-evidence questions only.

Conversion: an answer is the "Output:" steps of the best node's trajectory, as its get_trajectory joins them. Its
citations number the documents of the trajectory ([1]-[3] for the first search, [4]-[6] for the second, ...: one of a
question's documents can come back under several numbers); each is renumbered by its place among the question's
documents, a run of them kept once each, and a number no document of the trajectory has becomes one past the last
document (trust_eval then reads the sentence as citing a document that is not there, as it reads the original). In
prose the steps are joined by spaces, as it joins them. In QAMPARI each step is a list, and the steps are joined by
commas, the full stop that ends each taken off, so that no item runs over two of them (user, 11-05: format only, in
its favour). A question whose search failed is an empty answer (user, 11-05), its rate reported.
"""
import argparse
import collections
import copy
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
from scripts.evaluation.selfrag import _save, _sha256, changed_settings  # noqa: E402
from scripts.evaluation.thinkcite_worker import doc_line, read_done  # noqa: E402
from scripts.evaluation.trust_score import _json, eval_file  # noqa: E402

ROW = "thinkcite"
STAGES = ("trial", "full", "partial")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thinkcite_worker.py")
MODELS = ("policy", "reward_model", "reference_model", "autoais_model", "retriever")
_LOADED = re.compile(r"thinkcite_worker: models loaded in ([\d.]+) s")
# vLLM 0.6.3 sizes its cache from the card's free memory before and after a trial pass, taking all of the change for
# its own: when another job on the card frees memory meanwhile it fails the first, when one takes memory, the second
_START_FAILED = ("Error in memory profiling", "No available memory for the cache blocks")
_GROUP = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")
_NUMBER = re.compile(r"\d+")
_DOC = re.compile(r"^Document \[(\d+)\] ")


# ------------------------------------------------------------------ reading its answers (no GPU)

def doc_numbers(trajectory, docs):
    """{number in the trajectory: 1-based place among the question's documents} of every document line."""
    lines = {}
    for i, doc in enumerate(docs):
        lines.setdefault(doc_line("{}", doc), i + 1)
    out = {}
    for line in (trajectory or "").split("\n"):
        found = _DOC.match(line)
        if found:
            number = found.group(1)
            place = lines.get(line.replace(f"Document [{number}] ", "Document [{}] ", 1))
            if place is not None:
                out[int(number)] = place
    return out


def renumber(text, numbers, missing):
    """`text` with each run of citations renumbered by `numbers`, each once; unknown ones become `missing`. (text,
    how many citations were unknown)."""
    pieces, unknown, last, groups = [], 0, 0, list(_GROUP.finditer(text))
    i = 0
    while i < len(groups):
        j = i
        while j + 1 < len(groups) and not text[groups[j].end():groups[j + 1].start()].strip():
            j += 1                                   # [1][4] or [1] [4]: one run
        cited = []
        for group in groups[i:j + 1]:
            for number in map(int, _NUMBER.findall(group.group(0))):
                unknown += number not in numbers
                place = numbers.get(number, missing)
                if place not in cited:
                    cited.append(place)
        pieces.append(text[last:groups[i].start()])
        pieces.append("".join(f"[{n}]" for n in cited))
        last, i = groups[j].end(), j + 1
    pieces.append(text[last:])
    return "".join(pieces), unknown


def steps(trajectory):
    """The "Output:" steps of a trajectory, as its get_trajectory reads them."""
    return [line[len("Output:"):].strip() for line in (trajectory or "").split("\n") if line.startswith("Output:")]


def convert_answer(result, docs, dataset):
    """(the answer as trust_eval reads it, what converting found) of one of the worker's records; `docs` are the
    question's documents."""
    found = collections.Counter()
    found["over_native"] += bool(result.get("over_native"))
    found["prompts_over_native"] += result.get("over_native") or 0
    found["reflexions"] += result.get("reflexions") or 0
    if result.get("error"):
        found["failed"] += 1
        found["empty_answers"] += 1
        return "", found
    numbers, parts = doc_numbers(result.get("trajectory"), docs), []
    for text in steps(result.get("trajectory")):
        if not text:
            continue
        found["steps"] += 1
        found["uncited_steps"] += not _GROUP.search(text)
        text, unknown = renumber(text, numbers, len(docs) + 1)
        found["unknown_citations"] += unknown
        if dataset == "qampari":
            text = text.strip().rstrip(".").rstrip(",").strip()
            if text:
                parts.append(text)
        else:
            parts.append(text)
    if dataset == "qampari":
        output = ", ".join(parts) + "." if parts else ""
    else:
        output = " ".join(parts)
    found["empty_answers"] += not output
    return output, found


# ------------------------------------------------------------------ the stages

def stage_dir(args, stage):
    return os.path.join(args.out_dir, stage)


def settings_of(cfg, stage):
    """What a stage's inputs and answers depend on, kept in its manifest (not the memory, which sizes the cache)."""
    t = cfg["thinkcite"]
    return {"stage": stage, "chunk": t["chunk"], "trial": t["trial"] if stage == "trial" else None,
            "prompts": t["prompts"], "commit": t["commit"], "ndoc": cfg["trust"]["ndoc"], "search": t["search"],
            "max_model_len": t["max_model_len"], "rope_scaling": t["rope_scaling"],
            "reward_revision": t["reward_revision"], "retriever_revision": t["retriever_revision"],
            **{name: t[name] for name in MODELS}}


def worker_settings(cfg):
    """What the worker reads: the settings, where the code is, how much of the card vLLM takes and which card of a run
    each reward model goes on (neither of the last two changes an answer, so a stage's manifest leaves them out)."""
    t = cfg["thinkcite"]
    return {"code": t["code"], "prompts": t["prompts"], "search": t["search"], "max_model_len": t["max_model_len"],
            "rope_scaling": t["rope_scaling"], "native_context": t["native_context"],
            "policy_gpu_memory_gib": t["policy_gpu_memory_gib"], "placement": t["placement"],
            **{name: t[name] for name in MODELS}}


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
            chosen = chosen[:cfg["thinkcite"]["trial"]]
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
        chunks = [tuple(c) for c in made["chunks"]]
    else:
        size, ndoc, chunks = cfg["thinkcite"]["chunk"], cfg["trust"]["ndoc"], []
        questions = stage_questions(cfg, stage, args.eval_labels)
        for dataset, chosen in questions.items():
            for k, start in enumerate(range(0, len(chosen), size)):
                items = [{"eval_id": i, "question": r["question"], "docs": r["docs"][:ndoc]} for i, r in chosen[start:start + size]]
                _save(os.path.join(folder, dataset, f"{k:03d}.json"), json.dumps(items))
                chunks.append((dataset, f"{k:03d}"))
        _save(manifest, json.dumps({"settings": settings, "chunks": chunks,
                                    "questions": {d: len(c) for d, c in questions.items()}}, indent=1))
    _save(os.path.join(folder, "worker.json"), json.dumps(worker_settings(cfg), indent=1))   # memory may change
    return chunks


def check_code(cfg):
    """What is wrong with the checkout of Think&Cite or the models: a file missing, or not the one at the commit."""
    t, problems = cfg["thinkcite"], []
    for rel, digest in t["files"].items():
        path = os.path.join(t["code"], rel)
        if not os.path.exists(path):
            problems.append(f"{path} 不存在")
        elif _sha256(path) != digest:
            problems.append(f"{path} 和提交 {t['commit'][:7]} 的不一样")
    for name in MODELS:
        if not os.path.isdir(t[name]):
            problems.append(f"{t[name]} 不存在（thinkcite.{name}）")
    for dataset in cfg["trust"]["datasets"]:
        if f"mcts/prompts/{t['prompts'].get(dataset)}.yaml" not in t["files"]:
            problems.append(f"{dataset} 的提示词 {t['prompts'].get(dataset)} 不在 thinkcite.files 里")
    if t["search"]["retrieval_topk"] > cfg["trust"]["ndoc"]:
        problems.append("thinkcite.search.retrieval_topk 比 trust.ndoc 大")
    return problems


def card_groups(gpus, size):
    """The cards given, `size` at a time ("0,1,2,3" -> ["0,1", "2,3"]); None when they do not divide."""
    cards = [g for g in str(gpus).split(",") if g != ""]
    if not cards or len(cards) % size:
        return None
    return [",".join(cards[i:i + size]) for i in range(0, len(cards), size)]


def command(python, folder, dataset, inputs, output):
    return [python, WORKER, "--settings", os.path.join(folder, "inputs", "worker.json"), "--dataset", dataset,
            "--input", inputs, "--output", output]


def _launch(cmd, env, log):
    """Run one chunk, its output into `log`; the exit code."""
    with open(log, "a", encoding="utf-8") as f:
        return subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def meta_path(folder, dataset, name):
    return os.path.join(folder, "outputs", dataset, f"{name}.meta.json")


def output_path(folder, dataset, name):
    return os.path.join(folder, "outputs", dataset, f"{name}.jsonl")


def start_failed(log, offset):
    """Whether the try whose output begins at byte `offset` of `log` stopped in vLLM's start-up memory profiling."""
    if not os.path.exists(log):
        return False
    with open(log, "rb") as f:
        f.seek(offset)
        text = f.read().decode("utf-8", errors="replace")
    return any(message in text for message in _START_FAILED)


def run_chunk(args, folder, dataset, name, cards, retries=0, wait=60):
    """One chunk on a pair of cards. A try that answers nothing and stops in vLLM's start-up memory profiling (another
    job's memory changed meanwhile: a shared card) is tried again, `retries` times at most, `wait` seconds apart."""
    inputs = os.path.join(folder, "inputs", dataset, f"{name}.json")
    output = output_path(folder, dataset, name)
    log = os.path.join(folder, "logs", f"{dataset}-{name}.log")
    for path in (output, log):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": cards}
    for attempt in range(retries + 1):
        before = set(read_done(output))
        offset = os.path.getsize(log) if os.path.exists(log) else 0
        started = time.time()
        code = _launch(command(args.python, folder, dataset, inputs, output), env, log)
        seconds = time.time() - started
        if not (code and attempt < retries and set(read_done(output)) == before and start_failed(log, offset)):
            break
        print(f"{dataset}/{name}：vLLM 起模型时量显存出错（卡 {cards} 上别的作业的显存变了），{wait:g} 秒后重起"
              f"（第 {attempt + 1} / {retries} 次）", flush=True)
        time.sleep(wait)
    asked = [item["eval_id"] for item in _json(inputs)]
    done = read_done(output)
    if code or any(i not in done for i in asked):
        print(f"{dataset}/{name}：失败（退出码 {code}，{sum(i in done for i in asked)} / {len(asked)} 题），见 {log}", flush=True)
        return False
    with open(log, encoding="utf-8", errors="replace") as f:
        loads = [float(m.group(1)) for m in _LOADED.finditer(f.read())]
    failed = sum(bool(done[i].get("error")) for i in asked)
    meta = {"dataset": dataset, "chunk": name, "questions": len(asked), "seconds": round(seconds, 1),
            "load_seconds": loads[-1] if loads else None, "cards": cards, "host": socket.gethostname(), "failed": failed,
            "start_retries": attempt}
    _save(meta_path(folder, dataset, name), json.dumps(meta))
    print(f"{dataset}/{name}：{len(asked)} 题，{seconds:.0f} 秒（卡 {cards}），失败 {failed}", flush=True)
    return True


def run(args, cfg):
    if not args.stage or not args.gpus:
        print("run 要 --stage 和 --gpus。", file=sys.stderr)
        return 1
    size = cfg["thinkcite"]["cards_per_run"]
    if max(cfg["thinkcite"]["placement"].values()) >= size:
        print(f"thinkcite.placement 用到了第 {max(cfg['thinkcite']['placement'].values())} 张卡，一次跑只有 {size} 张"
              f"（thinkcite.cards_per_run，从 0 数）。", file=sys.stderr)
        return 1
    groups = card_groups(args.gpus, size)
    if groups is None:
        print(f"--gpus 的卡数要是 {size} 的倍数：一次跑占 {size} 张卡（thinkcite.cards_per_run）。", file=sys.stderr)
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
    print(f"Think&Cite {args.stage}：{len(chunks)} 块，已做 {len(chunks) - len(todo)}，这次做 {len(todo)}，"
          f"卡 {' / '.join(groups)}", flush=True)
    lock, failed = threading.Lock(), []

    def worker(cards):
        while True:
            with lock:
                if not todo:
                    return
                dataset, name = todo.pop(0)
            if not run_chunk(args, folder, dataset, name, cards, cfg["thinkcite"]["start_retries"],
                             cfg["thinkcite"]["start_retry_wait"]):
                with lock:
                    failed.append(f"{dataset}/{name}")

    threads = [threading.Thread(target=worker, args=(cards,)) for cards in groups]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failed:
        print(f"失败的块：{'、'.join(failed)}。看日志，修好后重跑同一条命令，只做没做完的题。", file=sys.stderr)
        return 1
    print(f"Think&Cite {args.stage}：全部 {len(chunks)} 块做完。", flush=True)
    return 0


def estimate(args, cfg):
    t, folder = cfg["thinkcite"], stage_dir(args, "trial")
    manifest = os.path.join(folder, "inputs", "manifest.json")
    if not os.path.exists(manifest):
        print("还没有测时间的结果：先跑 run_thinkcite.sh trial。", file=sys.stderr)
        return 1
    chunks = [tuple(c) for c in _json(manifest)["chunks"]]
    metas = {(d, k): _json(meta_path(folder, d, k)) for d, k in chunks if os.path.exists(meta_path(folder, d, k))}
    if len(metas) < len(chunks):
        print(f"测时间还没跑完（{len(metas)} / {len(chunks)} 块）。", file=sys.stderr)
        return 1
    loads = [m["load_seconds"] for m in metas.values() if m["load_seconds"] is not None]
    load = sum(loads) / len(loads) if loads else 0.0
    rates, failed, over, asked = {}, 0, 0, 0
    for dataset in cfg["trust"]["datasets"]:
        records = [r for d, k in chunks if d == dataset for r in read_done(output_path(folder, d, k)).values()]
        rates[dataset] = sum(r["seconds"] for r in records) / len(records) if records else 0.0
        failed += sum(bool(r.get("error")) for r in records)
        over += sum(bool(r.get("over_native")) for r in records)
        asked += len(records)
    groups = posthoc.question_groups(args.eval_labels)
    counts = {"full": {d: len(_json(eval_file(cfg, d))) for d in cfg["trust"]["datasets"]},
              "partial": {d: len(groups["partial"][d]) for d in cfg["trust"]["datasets"]}}
    cards = t["cards_per_run"]
    days = {stage: cards * sum(rates[d] * n + load * math.ceil(n / t["chunk"]) for d, n in c.items()) / 86400
            for stage, c in counts.items()}
    choice = "full" if days["full"] <= t["budget_card_days"] else "partial"
    lines = [f"每题秒数（不含载入模型；载入约 {load:.0f} 秒一次）：" + "，".join(f"{d} {r:.0f}" for d, r in rates.items()),
             f"失败 {failed} / {asked} 题（{100 * failed / max(asked, 1):.1f}%，超过 5% 先商量：11-05 用户定）；"
             f"有提示超过 {t['native_context']} token 的 {over} 题",
             f"全量 {sum(counts['full'].values())} 题约 {days['full']:.2f} 卡天；部分证据 {sum(counts['partial'].values())} 题约 "
             f"{days['partial']:.2f} 卡天（一次跑占 {cards} 张卡）",
             f"规则（11-03 定）：全量超过 {t['budget_card_days']} 卡天就只跑部分证据题 → 跑 {choice}"]
    if choice == "partial" and days["partial"] > t["budget_card_days"]:
        lines.append(f"部分证据题也超过 {t['budget_card_days']} 卡天：规则没写这种情况，先报给用户再跑。")
    _save(os.path.join(folder, "estimate.json"), json.dumps({"rates": rates, "load_seconds": load, "counts": counts,
                                                             "card_days": days, "budget": t["budget_card_days"],
                                                             "failed": failed, "asked": asked, "over_native": over,
                                                             "choice": choice}, indent=1))
    print("\n".join(lines))
    return 0


def convert(args, cfg):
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
    t = cfg["thinkcite"]
    for dataset in cfg["trust"]["datasets"]:
        records = _json(eval_file(cfg, dataset))
        items, found = [], collections.Counter()
        for d, name in chunks:
            if d != dataset:
                continue
            asked = _json(os.path.join(folder, "inputs", d, f"{name}.json"))
            answered = read_done(output_path(folder, d, name))
            for question in asked:
                result = answered[question["eval_id"]]
                item = copy.deepcopy(records[int(question["eval_id"].rsplit("/", 1)[1])])
                item["docs"], item["eval_id"] = item["docs"][:ndoc], question["eval_id"]
                if item["docs"] != question["docs"]:
                    print(f"{question['eval_id']}：评测文件里的文档和跑的时候不一样。", file=sys.stderr)
                    return 1
                item["output"], info = convert_answer(result, item["docs"], dataset)
                item["output_thinkcite"] = result.get("prediction") or ""
                item["thinkcite"] = {k: result.get(k) for k in ("error", "value", "seconds", "prompts", "longest_prompt",
                                                                "over_native", "reflexions")}
                found.update(info)
                items.append(item)
        meta = {"row": ROW, "policy": t["policy"], "max_model_len": t["max_model_len"], "rope_scaling": t["rope_scaling"],
                "reward_model": t["reward_model"], "reward_revision": t["reward_revision"],
                "reference_model": t["reference_model"], "autoais_model": t["autoais_model"], "retriever": t["retriever"],
                "retriever_revision": t["retriever_revision"], "code": t["code"], "commit": t["commit"],
                "prompt": t["prompts"][dataset], "search": t["search"], "stage": args.stage, "dataset": dataset,
                "decoding": "SG-MCTS, sampling with a fixed seed (one run)", "ndoc": ndoc,
                "eval_file": eval_file(cfg, dataset), "records": len(items), "conversion": dict(found)}
        # ASCII JSON: trust_eval opens the file with the locale's encoding
        _save(os.path.join(out, f"{dataset}.json"), json.dumps({"data": items, "config": meta}))
        print(f"{dataset}：{len(items)} 题，失败 {found['failed']}（{100 * found['failed'] / max(len(items), 1):.1f}%），"
              f"空回答 {found['empty_answers']}，{found['steps']} 步（不带引用的 {found['uncited_steps']}），"
              f"引了轨迹里没有的文档 {found['unknown_citations']} 次，有提示超过 {t['native_context']} token 的 {found['over_native']} 题",
              flush=True)
    print(f"-> {out}；接着第 16 步、posthoc.py build、trust_score.py score {ROW} {ROW}+gated。")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "estimate", "convert"))
    parser.add_argument("--stage", choices=STAGES, help="run, convert: trial, full or partial")
    parser.add_argument("--gpus", help="run: the cards, thinkcite.cards_per_run to a run, e.g. 2,3,6,7")
    parser.add_argument("--python", default="python", help="run: the python of Think&Cite's environment")
    parser.add_argument("--out-dir", help="default thinkcite.out_dir")
    parser.add_argument("--trust-dir", default="outputs_trust", help="convert: where the row goes")
    parser.add_argument("--eval-labels", nargs="+", default=["outputs_label_eval", "outputs_label_eval_full61"],
                        help="the evaluation-side runs (the partial-evidence questions)")
    parser.add_argument("--force", action="store_true", help="convert: write over the row")
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    args.out_dir = args.out_dir or cfg["thinkcite"]["out_dir"]
    if args.command == "run":
        return run(args, cfg)
    if args.command == "estimate":
        return estimate(args, cfg)
    return convert(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
