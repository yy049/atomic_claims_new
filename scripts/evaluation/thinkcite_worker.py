"""Think&Cite's search over one chunk of questions (thinkcite.py runs it, in Think&Cite's environment: Python 3.12,
vLLM 0.6.3, scripts/evaluation/requirements-thinkcite.txt).

    python scripts/evaluation/thinkcite_worker.py --settings <json> --dataset <set> --input <chunk.json> --output <chunk.jsonl>

Its code (github.com/nusnlp/Think-Cite at thinkcite.commit, no licence: run, never copied here) is imported from its
checkout, its classes used as they are: models.PolicyModel, reward_modeling.rm.RM, planning.agent.Agent,
searching.search.TreeSearch, utils.utils.load_prompt_template. Its main.py is not run: it loads the whole of
Wikipedia and a pickled GTR index, and starts gpueater, which takes every card's memory. What main.py does for a
question is done here, with its sampling settings and search arguments: the question plus a newline as the initial
state, SG-MCTS with strategy "max_terminal", and the answer, documents and trajectory of the best node. What changes:

- the corpus of a question is its trust.ndoc documents (plan, 11-03), each "title\\ntext" as its read_wiki builds a
  Wikipedia passage (a line break inside a title or text becomes a space: perform_retrieval splits on it), embedded by
  its retriever (GTR, normalised, float16 on the card) as ALCE's GTR index is; its own commented-out code retrieves
  among a question's documents this way;
- vLLM: one card (its code splits the model over every visible card), thinkcite.policy_gpu_memory_gib of it for vLLM,
  thinkcite.max_model_len with thinkcite.rope_scaling (Llama-3-8B-Instruct has 8k; its prompt with six layers needs
  about 11k: user, 11-05), no progress bars; every generation's prompt length is counted;
- the retriever is loaded once, not at every search (perform_retrieval loads it, uses it and moves it off the card);
- random.seed at the start of every question, not once a run, so an answer does not depend on chunking or order;
- sglang, which rm.py imports and never calls, is a stand-in module;
- its prompt's user message, which its Agent fills in with str.format, has every brace other than {question} escaped
  first, so the model reads the file's text as it is: qampari.yaml has two stray "}" in its examples, on which
  str.format stops, so its code as released fails every QAMPARI question (found 11-05, before any run);
- an exception of its search (the reflection limit, a step it cannot parse) fails the question, as in its main.py:
  recorded with the reason and no answer (user, 11-05: an empty answer, the rate reported). Running out of card
  memory and CUDA errors stop the chunk instead: they are this machine's, not the method's.

Its two reward models and TRUE load in float32 as its code loads them, each whole on the card of the run that
thinkcite.placement names instead of where device_map "balanced_low_0" would put it: balanced_low_0 keeps all three
(about 102 GiB) off the first card, so its second card needed about 120,000 MiB free, which the shared cards did
not have (11-06). Where a model sits does not change what it computes; its code moves inputs to each model's card.
vLLM and GTR are on the first card. A line per question is appended to --output, so a stopped chunk goes on with the
questions not done.
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
import types

GIB = 2 ** 30


def corpus_entry(doc):
    """A document as Think&Cite's corpus holds a passage: "title\\ntext", without line breaks of its own."""
    title = " ".join(str(doc.get("title") or "").split("\n"))
    text = " ".join(str(doc.get("text") or "").split("\n"))
    return f"{title}\n{text}"


def doc_line(number, doc):
    """How its agent writes a retrieved document into the state (planning/agent.py, perform_querying)."""
    title, text = corpus_entry(doc).split("\n")
    return f"Document [{number}] (Title: {title}) {text}"


def literal_user(prompt):
    """A copy of a loaded prompt whose user message str.format turns back into the file's text, {question} filled."""
    out = {key: dict(value) if isinstance(value, dict) else value for key, value in prompt.items()}
    user = out["query-answer"]["user"]
    out["query-answer"]["user"] = user.replace("{", "{{").replace("}", "}}").replace("{{question}}", "{question}")
    return out


def share(budget_gib, total):
    """vLLM 0.6.3's gpu_memory_utilization for `budget_gib` of a card of `total` bytes: it counts its own memory only."""
    return budget_gib * GIB / total


def read_done(path):
    """{eval id: record} already in an output file; a line cut off when the process was stopped is skipped."""
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                done[record["eval_id"]] = record
    return done


def fatal(error):
    """An error of the machine (card memory, CUDA), which stops the chunk, rather than of the method."""
    text = f"{type(error).__name__}: {error}"
    return "OutOfMemoryError" in text or "out of memory" in text or "CUDA error" in text


class CountingLLM:
    """vLLM's LLM, generating as before without progress bars, counting each prompt's length in tokens."""

    def __init__(self, llm, native):
        self.llm, self.native = llm, native
        self.reset()

    def reset(self):
        self.prompts, self.longest, self.over_native = 0, 0, 0

    def generate(self, *args, **kwargs):
        kwargs.setdefault("use_tqdm", False)
        outputs = self.llm.generate(*args, **kwargs)
        for output in outputs:
            n = len(output.prompt_token_ids or [])
            self.prompts += 1
            self.longest = max(self.longest, n)
            self.over_native += n > self.native
        return outputs

    def __getattr__(self, name):
        return getattr(self.llm, name)


class KeptEncoder:
    """The retriever perform_retrieval asks for, loaded once: moving it off the card does nothing."""

    def __init__(self, model):
        self.model = model

    def encode(self, *args, **kwargs):
        return self.model.encode(*args, **kwargs)

    def to(self, device):
        return self


def placed(cls, cards):
    """`cls` (rm.py's AutoModelFor...) loading a model whole on the card `cards` gives for its path."""
    class Placed:
        @staticmethod
        def from_pretrained(path, *args, **kwargs):
            kwargs["device_map"] = {"": cards[path]}
            return cls.from_pretrained(path, *args, **kwargs)
    return Placed


def reward_cards(settings):
    """{path: "cuda:<k>"} of the two reward models and TRUE, thinkcite.placement's card of a run for each."""
    names = ("reference_model", "reward_model", "autoais_model")
    cards = {settings[name]: f"cuda:{settings['placement'][name]}" for name in names}
    if len(cards) != len(names):
        raise SystemExit("thinkcite_worker: 参照模型、奖励模型和 TRUE 的路径要各不相同（按路径放卡）")
    return cards


def stub_sglang():
    """rm.py imports these names from sglang and never calls them."""
    module = types.ModuleType("sglang")

    def unused(*args, **kwargs):
        raise RuntimeError("sglang is a stand-in here: Think&Cite's rm.py imports it and does not use it")
    for name in ("function", "system", "user", "assistant", "gen", "set_default_backend", "RuntimeEndpoint"):
        setattr(module, name, unused)
    sys.modules["sglang"] = module


def check_environment(settings=None):
    """What stops a run before any model is loaded."""
    problems = []
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        problems.append("没设 CUDA_VISIBLE_DEVICES：它的 models.PolicyModel 按它数卡（thinkcite.py run 会设）")
    elif settings is not None:
        visible = len([c for c in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if c.strip()])
        needed = 1 + max(settings["placement"].values())
        if visible < needed:
            problems.append(f"只看得到 {visible} 张卡，thinkcite.placement 要 {needed} 张")
    if sys.version_info < (3, 12):
        problems.append(f"Python {sys.version.split()[0]}：它的 planning/agent.py 要 3.12（f-string 里套双引号）")
    try:
        from nltk import sent_tokenize
        sent_tokenize("A b. C d.")
    except LookupError:
        problems.append("NLTK 的 punkt_tab 找不到（它的 rm.py 分句要用）：设 NLTK_DATA，或 python -m nltk.downloader punkt_tab")
    except ImportError:
        problems.append("没有 nltk")
    return problems


def load(settings):
    """(policy model, its counter, reward model, retriever, the classes) built as its main.py builds them."""
    import torch
    import vllm
    sys.path.insert(0, os.path.join(settings["code"], "mcts"))
    stub_sglang()
    os.environ["RETRIEVER"] = settings["retriever"]
    import models
    from planning import agent as agent_module
    from reward_modeling import rm as rm_module
    from reward_modeling.rm import RM
    from searching.search import TreeSearch
    from utils.utils import load_prompt_template

    free, total = torch.cuda.mem_get_info()
    budget = settings["policy_gpu_memory_gib"]
    if free < budget * GIB:
        raise SystemExit(f"thinkcite_worker: 第一张卡只空 {free / GIB:.1f} GiB，不够 {budget:g} GiB")
    counter = {}

    def build(model, **kwargs):
        kwargs.update(gpu_memory_utilization=share(budget, total), tensor_parallel_size=1,
                      max_model_len=settings["max_model_len"])
        if settings.get("rope_scaling"):
            kwargs["rope_scaling"] = dict(settings["rope_scaling"])
        counter["llm"] = CountingLLM(vllm.LLM(model, **kwargs), settings["native_context"])
        config = counter["llm"].llm.llm_engine.model_config
        counter["vllm"] = {"version": vllm.__version__, "max_model_len": config.max_model_len,
                           "rope_scaling": getattr(config.hf_config, "rope_scaling", None),
                           "gpu_memory_utilization": kwargs["gpu_memory_utilization"]}
        return counter["llm"]

    started = time.time()
    models.LLM = build
    cards = reward_cards(settings)
    rm_module.AutoModelForCausalLM = placed(rm_module.AutoModelForCausalLM, cards)
    rm_module.AutoModelForSeq2SeqLM = placed(rm_module.AutoModelForSeq2SeqLM, cards)
    policy = models.PolicyModel(settings["policy"])
    reward = RM(settings["reference_model"], settings["reward_model"], settings["autoais_model"], settings["search"]["seed"])
    from sentence_transformers import SentenceTransformer
    encoder = KeptEncoder(SentenceTransformer(settings["retriever"], device="cuda"))
    agent_module.SentenceTransformer = lambda *args, **kwargs: encoder
    used = [(torch.cuda.memory_allocated(k) / GIB, torch.cuda.mem_get_info(k)[0] / GIB) for k in range(torch.cuda.device_count())]
    print(f"thinkcite_worker: models loaded in {time.time() - started:.1f} s ({json.dumps(counter['vllm'])}; "
          f"{free / GIB:.1f} of {total / GIB:.1f} GiB free on the first card before; "
          f"reward models on {json.dumps(cards)}; now "
          + ", ".join(f"card {k}: {a:.1f} GiB held by this run, {f:.1f} GiB free" for k, (a, f) in enumerate(used)) + ")",
          flush=True)
    return policy, counter["llm"], reward, encoder, agent_module.Agent, TreeSearch, load_prompt_template, torch


def answer(item, settings, prompt, built):
    """One question through SG-MCTS as its main.py runs it; the record of what came out."""
    policy, counter, reward, encoder, Agent, TreeSearch, _, torch = built
    s = settings["search"]
    random.seed(s["seed"])
    corpus = [corpus_entry(doc) for doc in item["docs"]]
    embeds = torch.tensor(encoder.encode(corpus, show_progress_bar=False, normalize_embeddings=True),
                          dtype=torch.float16, device="cuda")
    query = {"temperature": 1, "top_p": 1, "max_tokens": 256, "n": s["query_sample"], "seed": s["seed"]}
    answering = {"temperature": 0.5, "top_p": 1, "max_tokens": 256, "n": s["answer_sample"], "seed": s["seed"]}
    initial = item["question"] + "\n"
    agent = Agent(policy, query, answering, reward, prompt, initial, {"retriever": "gtr", "top_k": s["retrieval_topk"]})
    search = TreeSearch("MCTS", agent, initial, c_param=s["c_param"], value_threshold=s["value_threshold"],
                        reflexion_threshold=s["reflexion_threshold"])
    counter.reset()
    started = time.time()
    record = {"eval_id": item["eval_id"]}
    try:
        best, _ = search.run_search(num_simulations=s["num_simulation"], retrieval_corpus=corpus, doc_embeddings=embeds,
                                    strategy="max_terminal", max_num_layers=s["max_num_layers"],
                                    expand_probability=s["expand_probability"])
        _, prediction, documents = best.get_trajectory()
        record.update(error=None, value=best.value(), prediction=prediction, documents=documents,
                      trajectory=best.state + best.candidate_answer())
    except Exception as error:      # noqa: BLE001 - its main.py fails a question on any exception
        if fatal(error):
            raise
        record.update(error=f"{type(error).__name__}: {error}"[:500], value=None, prediction=None, documents=None,
                      trajectory=None, traceback=traceback.format_exc()[-2000:])
    record.update(seconds=round(time.time() - started, 1), prompts=counter.prompts, longest_prompt=counter.longest,
                  over_native=counter.over_native, reflexions=search.search_algorithm.reflexion_count)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    with open(args.settings, encoding="utf-8") as f:
        settings = json.load(f)
    problems = check_environment(settings)
    if problems:
        print("thinkcite_worker: 不能跑：" + "；".join(problems), file=sys.stderr, flush=True)
        return 2
    with open(args.input, encoding="utf-8") as f:
        items = json.load(f)
    done = read_done(args.output)
    todo = [item for item in items if item["eval_id"] not in done]
    print(f"thinkcite_worker: {args.dataset} {len(items)} 题，已做 {len(done)}，这次做 {len(todo)}", flush=True)
    if not todo:
        return 0
    built = load(settings)
    prompt = literal_user(built[6](os.path.join(settings["code"], "mcts", "prompts", settings["prompts"][args.dataset] + ".yaml")))
    with open(args.output, "a", encoding="utf-8") as out:
        for item in todo:
            record = answer(item, settings, prompt, built)
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(f"thinkcite_worker: {item['eval_id']} {record['seconds']:.0f} s, {record['prompts']} 次生成，"
                  f"最长提示 {record['longest_prompt']} token" + (f"，失败：{record['error']}" if record["error"] else ""),
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
