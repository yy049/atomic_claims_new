"""Run a script that builds vLLM 0.2.6's LLM with a set amount of the card for itself (selfrag.py runs Self-RAG
through it).

    python scripts/evaluation/selfrag_shim.py [--keep-special-tokens] <GiB> <script> [the script's arguments]

Memory: Self-RAG's run_long_form_static.py builds its LLM with vLLM's default share of the card, 0.9. vLLM 0.2.6
counts every process's memory on the card against total x share (worker.profile_num_available_blocks takes the
peak as total - free after a trial forward pass), so on a card others use a fixed share leaves its cache nothing.
Here, just before the model is built, the card's free memory is read and `gpu_memory_utilization` set to what
others use now plus <GiB> (weights, activations and the cache of this run), unless the script gives one; with
less than <GiB> free it stops.

--keep-special-tokens: SamplingParams default to skip_special_tokens=False, as Self-RAG's README uses them. Its
reflection tokens ([Retrieval], [Relevant], [Fully supported], ...) are special tokens of its tokenizer, which
vLLM by default leaves out of the text; the long-form script then never sees [Retrieval] and writes one segment.

It prints the share and how long the model took to load (selfrag.py estimate reads it). Nothing else of the script
changes: it runs as __main__ with its own directory first on the path, as `python <script>` would run it.
Standard library and the environment's torch and vLLM only.
"""
import os
import runpy
import sys
import time

GIB = 2 ** 30


def share(budget_gib, free, total):
    """The gpu_memory_utilization that leaves this run `budget_gib` of a card with `free` of `total` bytes free."""
    return (total - free + budget_gib * GIB) / total


def _memory():
    import torch
    return torch.cuda.mem_get_info()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    keep = bool(argv) and argv[0] == "--keep-special-tokens"
    if keep:
        argv = argv[1:]
    if len(argv) < 2:
        print(__doc__.strip().splitlines()[3].strip(), file=sys.stderr)
        return 2
    budget, script, rest = float(argv[0]), os.path.abspath(argv[1]), argv[2:]
    free, total = _memory()
    if free < budget * GIB:
        print(f"selfrag_shim: 卡上只空 {free / GIB:.1f} GiB，不够 {budget:g} GiB", file=sys.stderr, flush=True)
        return 3
    fraction = share(budget, free, total)
    import vllm
    original, sampling = vllm.LLM, vllm.SamplingParams

    def build(*args, **kwargs):
        kwargs.setdefault("gpu_memory_utilization", fraction)
        started = time.time()
        llm = original(*args, **kwargs)
        print(f"selfrag_shim: model loaded in {time.time() - started:.1f} s (vLLM {vllm.__version__}, "
              f"gpu_memory_utilization {kwargs['gpu_memory_utilization']:.3f}, {free / GIB:.1f} of {total / GIB:.1f} GiB free, "
              f"skip_special_tokens {not keep})", flush=True)
        return llm

    def params(*args, **kwargs):
        kwargs.setdefault("skip_special_tokens", False)
        return sampling(*args, **kwargs)

    vllm.LLM = build
    if keep:
        vllm.SamplingParams = params
    sys.path.insert(0, os.path.dirname(script))
    sys.argv = [script] + rest
    runpy.run_path(script, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
