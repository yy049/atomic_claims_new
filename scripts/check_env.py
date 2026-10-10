"""Diagnose the cluster environment before submitting a job (read-only, no GPU needed).

    python scripts/check_env.py

Run it on the login node AND, if possible, inside the environment the job will use.
"""
import importlib
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def section(title):
    print(f"\n== {title} ==")


def run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip()
    except Exception as err:
        return f"<failed: {err!r}>"


def main():
    problems = []

    section("scheduler")
    found = {name: shutil.which(name) for name in ("sbatch", "srun", "qsub", "bsub", "yhbatch")}
    for name, path in found.items():
        print(f"{name:8} {path or '-'}")
    if found["sbatch"]:
        print(run(["sinfo", "-o", "%P %a %l %D %G"]))
    else:
        problems.append("sbatch not found: this cluster is not Slurm (or the module is not loaded); "
                        "scripts/run_slurm.sh cannot be submitted with sbatch as-is")

    section("python")
    print(sys.executable, sys.version.split()[0])
    for module in ("yaml", "torch", "transformers", "sentencepiece", "vllm", "datasets", "pyarrow"):
        try:
            mod = importlib.import_module(module)
            print(f"{module:14} {getattr(mod, '__version__', 'ok')}")
        except Exception as err:
            print(f"{module:14} MISSING ({type(err).__name__}: {err})")
            if module != "pyarrow":
                problems.append(f"python module '{module}' cannot be imported in this environment")
    print(f"{'vllm CLI':14} {shutil.which('vllm') or '-'}")
    if not shutil.which("vllm"):
        problems.append("'vllm' command not on PATH: activate the vLLM environment in "
                        "scripts/run_slurm.sh (the TODO line)")

    section("gpu (on a login node this is often empty)")
    print(run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv"]))
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))

    section("paths from configs/default.yaml")
    try:
        from atomic.config import load_config
        cfg = load_config()
    except Exception as err:
        print(f"cannot load config: {err!r}")
        problems.append("config could not be loaded (is pyyaml installed?)")
        cfg = None
    if cfg:
        paths = {"llm_model": cfg["paths"]["llm_model"]}
        paths.update({f"dataset.{k}": v for k, v in cfg["paths"]["datasets"].items()})
        paths.update({f"nli.{m['name']}": m["path"] for m in cfg["nli"]["models"]})
        for name, path in paths.items():
            ok = os.path.exists(path)
            print(f"{'ok ' if ok else 'MISSING'} {name:18} {path}")
            if not ok:
                problems.append(f"path does not exist: {path}")
        for model in cfg["nli"]["models"]:
            config_file = os.path.join(model["path"], "config.json")
            if os.path.exists(config_file):
                with open(config_file, encoding="utf-8") as f:
                    model_cfg = json.load(f)
                files = sorted(os.listdir(model["path"]))
                print(f"\n{model['name']}: architectures={model_cfg.get('architectures')} "
                      f"id2label={model_cfg.get('id2label')}")
                print(f"  files: {files}")

    section("summary")
    if problems:
        for problem in problems:
            print(f"- {problem}")
    else:
        print("no problems detected")


if __name__ == "__main__":
    main()
