"""Run a script that builds vLLM's LLM with vLLM's share of the card set (selfrag.py runs Self-RAG through it).

    python scripts/evaluation/selfrag_shim.py <share> <script> [the script's arguments]

Self-RAG's run_long_form_static.py builds its LLM with vLLM's default share, 0.9 of the card, more than a card
others use has free; this sets `gpu_memory_utilization` to <share> unless the script gives one, and prints how
long the model took to load (selfrag.py estimate reads it). Nothing else of the script changes: it runs as
__main__ with its own directory first on the path, as `python <script>` would run it. Standard library only, so
that it runs in Self-RAG's environment.
"""
import os
import runpy
import sys
import time


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    share, script, rest = float(argv[0]), os.path.abspath(argv[1]), argv[2:]
    import vllm
    original = vllm.LLM

    def build(*args, **kwargs):
        kwargs.setdefault("gpu_memory_utilization", share)
        started = time.time()
        llm = original(*args, **kwargs)
        print(f"selfrag_shim: model loaded in {time.time() - started:.1f} s (vLLM {vllm.__version__}, "
              f"gpu_memory_utilization {kwargs['gpu_memory_utilization']})", flush=True)
        return llm

    vllm.LLM = build
    sys.path.insert(0, os.path.dirname(script))
    sys.argv = [script] + rest
    runpy.run_path(script, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
