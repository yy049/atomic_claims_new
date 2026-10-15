#!/bin/bash
# Check that a conda environment can run Trust-Align's SFT script (trust_align/sft_only_out.py) the
# way scripts/train_sft.sh calls it, before a long PBS job finds out:
#   - the packages it needs, against training/requirements-trust-align.txt (Trust-Align's pins),
#     and the exact imports of sft_only_out.py and its utils.py;
#   - alignment-handbook with the old API (H4ArgumentParser, DataArguments), at Trust-Align's commit;
#   - training/sft.yaml parses with these versions of the argument classes;
#   - the exported data loads with this environment's datasets, our versions come from an export
#     with targets.mark_answer_flips: false, and the loss mask of Trust-Align's collator leaves the
#     answer of every example to learn from;
#   - the model directory and its tokenizer; with --gpu also the GPUs and flash-attn.
#
#   bash scripts/check_train_env.sh              # login node
#   bash scripts/check_train_env.sh --gpu        # GPU node, e.g. through qsub (see README)
# Settings (environment variables):
#   CONDA_ENV=trust_align, or ENV_BIN=/path/to/env/bin
#   TRUST_ALIGN / MODEL / DATA_ROOT as in train_sft.sh;  VERSIONS="evidence align"  (exported versions)
#   EXAMPLES=300   training examples run through the tokenizer and collator per version
#   MIN_FREE_MIB=70000 GPU_COUNT=2   as in train_sft.sh: --gpu counts the GPUs it could take now
# Exit status 1 when something found would stop or spoil the training.

set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
CONDA_ENV=${CONDA_ENV:-trust_align}
if [ -z "${ENV_BIN:-}" ]; then
    PREFIX=""
    if command -v conda > /dev/null; then
        PREFIX=$(conda env list 2> /dev/null | awk -v name="$CONDA_ENV" '$1 == name {print $NF}')
    fi
    ENV_BIN="${PREFIX:-$HOME/.conda/envs/$CONDA_ENV}/bin"
fi
[ -x "$ENV_BIN/python" ] || { echo "ERROR: $ENV_BIN/python not found - set CONDA_ENV or ENV_BIN=/path/to/env/bin"; exit 1; }

export TRUST_ALIGN=${TRUST_ALIGN:-/data/t_2014041/25_yy/projects/trust-align}
export MODEL=${MODEL:-/data/t_2014041/models/Meta-Llama-3-8B-Instruct}
export DATA_ROOT=${DATA_ROOT:-$REPO/outputs_train}
export VERSIONS=${VERSIONS:-evidence align}
export EXAMPLES=${EXAMPLES:-300}
export MIN_FREE_MIB=${MIN_FREE_MIB:-70000} GPU_COUNT=${GPU_COUNT:-2}
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # CUDA indices = nvidia-smi indices, as in train_sft.sh
export ENV_BIN REPO
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
echo "environment: $ENV_BIN   host: $(hostname)"
[ -x "$ENV_BIN/accelerate" ] && echo "  ok: accelerate launcher" || echo "  PROBLEM: $ENV_BIN/accelerate missing (pip install accelerate==0.34.0)"
[ -x "$ENV_BIN/accelerate" ] || MISSING_LAUNCHER=1

"$ENV_BIN/python" - "$@" <<'PY'
import ast, importlib.metadata as md, json, os, re, subprocess, sys, tempfile, traceback

ta = os.environ["TRUST_ALIGN"]
repo = os.environ["REPO"]
model = os.environ["MODEL"]
data_root = os.environ["DATA_ROOT"]
versions = os.environ["VERSIONS"].split()
examples = int(os.environ["EXAMPLES"])
gpu = "--gpu" in sys.argv[1:]
problems = []
# a different version of these changes the training or breaks the script; of the rest only a note
CORE = {"torch", "transformers", "tokenizers", "trl", "accelerate", "deepspeed", "peft", "datasets",
        "pyarrow", "huggingface-hub", "flash-attn"}


def problem(msg):
    problems.append(msg)
    print("  PROBLEM:", msg)


def ok(msg):
    print("  ok:", msg)


def note(msg):
    print("  note:", msg)


def canon(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def section(title):
    print(f"\n== {title}")


section("python")
print(f"  {sys.version.split()[0]} at {sys.prefix}")
if sys.version_info[:2] != (3, 10):
    problem("Trust-Align uses Python 3.10 (3.10.13), and the flash-attn wheel is cp310: create the "
            "environment with python=3.10.13")

section("packages (training/requirements-trust-align.txt)")
script = os.path.join(ta, "trust_align", "sft_only_out.py")
if not os.path.isfile(script):
    problem(f"{script} not found - set TRUST_ALIGN")
pins = {}
for line in open(os.path.join(repo, "training", "requirements-trust-align.txt"), encoding="utf-8"):
    m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
    if m:
        pins[canon(m[1])] = m[2]
pins["flash-attn"] = "2.6.3"
ta_pins, ah_commit = {}, None
req = os.path.join(ta, "trust_align", "requirements.txt")
if os.path.isfile(req):
    for line in open(req, encoding="utf-8"):
        m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
        if m:
            ta_pins[canon(m[1])] = m[2]
        m = re.search(r"alignment-handbook\.git@([0-9a-f]{40})", line)
        if m:
            ah_commit = m[1]
for name, want in sorted(pins.items()):
    if name in ta_pins and ta_pins[name] != want:
        note(f"{name}: our list pins {want}, Trust-Align's requirements.txt {ta_pins[name]}")
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        (problem if name in CORE or name == "colorlog" else note)(f"{name} not installed (want {want})")
        continue
    have = dist.version
    where = str(dist.locate_file(""))
    outside = not os.path.realpath(where).startswith(os.path.realpath(sys.prefix))
    if outside:
        note(f"{name} {have} is loaded from {where}, outside the environment (user site?): it shadows "
             f"the environment's copy on every node")
    if have.split("+")[0] == want:
        ok(f"{name} {have}")
    else:
        (problem if name in CORE else note)(f"{name} {have}, Trust-Align pins {want}")

section("alignment-handbook")
try:
    dist = md.distribution("alignment-handbook")
    origin = dist.read_text("direct_url.json")
    commit = None
    if origin:
        origin = json.loads(origin)
        commit = (origin.get("vcs_info") or {}).get("commit_id")
        url = origin.get("url", "")
        if not commit and url.startswith("file://"):
            path = url[len("file://"):]
            out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True)
            commit = out.stdout.strip() or None
            print(f"  installed from {path}")
    print(f"  version {dist.version}, commit {commit or 'unknown'}")
    if ah_commit and commit and commit != ah_commit:
        problem(f"alignment-handbook at {commit[:7]}, Trust-Align pins {ah_commit[:7]}: install that commit")
    elif ah_commit and not commit:
        note(f"cannot tell the commit; Trust-Align pins {ah_commit[:7]} (the import check below is what matters)")
except md.PackageNotFoundError:
    problem(f"alignment-handbook not installed: check out commit {ah_commit or '27f7dbf'} and pip install --no-deps .")

section("imports of sft_only_out.py")
sys.path.insert(0, os.path.join(ta, "trust_align"))
imported = {}
for stmt in ["import torch", "import transformers", "import datasets", "import colorlog",
             "from accelerate.state import PartialState",
             "from trl import ModelConfig, SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM, "
             "get_peft_config, get_quantization_config, get_kbit_device_map",
             "from alignment import H4ArgumentParser, DataArguments",
             "from utils import get_datasets", "import deepspeed"]:
    try:
        exec(stmt, imported)
        ok(stmt)
    except Exception as err:
        no_gpu = "torch" in imported and not imported["torch"].cuda.is_available()
        if stmt == "import deepspeed" and no_gpu:     # may need a GPU to pick its accelerator
            note(f"{stmt}: {type(err).__name__}: {err} (no GPU here: see whether --gpu repeats it)")
        else:
            hint = ""
            if "humaneval" in str(err).lower():     # alignment/decontaminate.py loads it on import
                hint = (" - importing alignment loads the openai_humaneval dataset; offline it must be "
                        "in the Hugging Face cache (~/.cache/huggingface/datasets)")
            problem(f"{stmt}: {type(err).__name__}: {err}{hint}")
torch = imported.get("torch")
if torch is not None:
    print(f"  torch built for CUDA {torch.version.cuda}")
    if not (torch.version.cuda or "").startswith("12"):
        problem("torch is not a CUDA 12 build: pip install torch==2.4.0 (the PyPI build is CUDA 12.1)")
if "DataArguments" in imported:
    fields = getattr(imported["DataArguments"], "__dataclass_fields__", {})
    missing = [f for f in ("dataset_mixer", "dataset_splits", "truncation_side", "preprocessing_num_workers")
               if f not in fields]
    if missing:
        problem(f"alignment.DataArguments lacks {', '.join(missing)}")

section("training/sft.yaml with these argument classes")
if all(k in imported for k in ("H4ArgumentParser", "DataArguments", "ModelConfig", "SFTConfig")):
    text = open(os.path.join(repo, "training", "sft.yaml"), encoding="utf-8").read()
    text = (text.replace("__MODEL__", model).replace("__DATA__", os.path.join(data_root, "evidence", "sft"))
            .replace("__OUTPUT__", tempfile.gettempdir()).replace("__PER_DEVICE__", "2")
            .replace("__ACCUMULATION__", "18").replace("__RUN_NAME__", "check"))
    if torch is None or not torch.cuda.is_available():
        text = text.replace("bf16: true", "bf16: false")      # only the GPU nodes have bf16
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(text)
    try:
        parser = imported["H4ArgumentParser"]((imported["DataArguments"], imported["ModelConfig"],
                                               imported["SFTConfig"]))
        data_args, model_args, train_args = parser.parse_yaml_file(f.name)
        ok(f"parsed: max_seq_length {train_args.max_seq_length}, batch_eval_metrics "
           f"{train_args.batch_eval_metrics}, metric_for_best_model {train_args.metric_for_best_model}")
    except Exception as err:
        problem(f"training/sft.yaml does not parse: {type(err).__name__}: {err}")
    finally:
        os.unlink(f.name)
else:
    note("not checked: the imports above failed")

section("model")
if "llama-3" not in model.lower():
    problem(f"MODEL={model}: sft_only_out.py sets the Llama-3 chat template only when the path contains 'llama-3'")
if not os.path.isfile(os.path.join(model, "config.json")):
    problem(f"{model}/config.json not found")
else:
    weights = [n for n in os.listdir(model) if n.endswith(".safetensors")]
    ok(f"{model}: {len(weights)} safetensors files") if weights else problem(f"no .safetensors in {model}")
tokenizer = collator = None
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True, trust_remote_code=True)
    source = open(script, encoding="utf-8").read()
    m = re.search(r'elif "llama-3" in .*?\n\s*tokenizer\.chat_template = ("(?:[^"\\]|\\.)*")', source)
    tokenizer.chat_template = ast.literal_eval(m[1])         # the template sft_only_out.py sets
    tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("<|reserved_special_token_0|>")
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"
    collator = imported["DataCollatorForCompletionOnlyLM"](
        instruction_template="<|start_header_id|>user<|end_header_id|>\n\n",
        response_template="<|start_header_id|>assistant<|end_header_id|>\n\n", tokenizer=tokenizer)
    ok("tokenizer, Trust-Align's Llama-3 chat template and completion-only collator")
except Exception as err:
    problem(f"tokenizer / collator: {type(err).__name__}: {err}")

section(f"exported data ({data_root})")
try:
    from datasets import load_from_disk
except Exception:
    load_from_disk = None
for version in versions:
    stats_path = os.path.join(data_root, version, "export_stats.json")
    if not os.path.isfile(stats_path):
        problem(f"{stats_path} not found - export {version} first")
        continue
    stats = json.load(open(stats_path, encoding="utf-8"))
    if version != "align" and stats["targets"].get("mark_answer_flips") is not False:
        problem(f"{version}: exported before targets.mark_answer_flips: false - run --targets --render "
                f"and export again with --force (train_sft.sh refuses it)")
    if load_from_disk is None:
        continue
    for split in ("train", "test"):
        path = os.path.join(data_root, version, "sft", split)
        try:
            ds = load_from_disk(path)
        except Exception as err:
            problem(f"{path} does not load with datasets {md.version('datasets')}: {type(err).__name__}: {err}"
                    f" - export again from this environment")
            continue
        if "messages" not in ds.column_names:
            problem(f"{path} has no 'messages' column ({ds.column_names})")
            continue
        ok(f"{version}/{split}: {ds.num_rows} rows")
        if split != "train" or tokenizer is None or collator is None:
            continue
        empty = truncated = 0
        shown = False
        for row in ds.select(range(min(examples, ds.num_rows))):
            enc = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False,
                                                truncation=True, padding=False, max_length=2048, return_dict=True)
            truncated += len(enc["input_ids"]) >= 2048
            batch = collator([{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}])
            learnt = [t for t in batch["labels"][0].tolist() if t != -100]
            if not learnt:
                empty += 1
            elif not shown:
                shown = True
                answer = row["messages"][-1]["content"].strip()
                text = tokenizer.decode(learnt)
                print(f"  learnt part of one example: {text[:200]!r}")
                if answer[:60] not in text:
                    problem(f"{version}: the learnt tokens are not the answer ({answer[:60]!r})")
        n = min(examples, ds.num_rows)
        (problem if empty else ok)(f"{version}: {empty} of {n} examples with nothing to learn "
                                   f"(response template not found); {truncated} cut at 2048 tokens")

if gpu:
    section("GPUs and flash-attn")
    if torch is None or not torch.cuda.is_available():
        problem("torch sees no GPU")
    else:
        # free memory from nvidia-smi: asking CUDA would open a context on every GPU, which fails on a full one
        min_free, gpu_count = int(os.environ["MIN_FREE_MIB"]), int(os.environ["GPU_COUNT"])
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        visible = visible.split(",") if visible else None
        gpus = []                                     # (torch index, free MiB, utilisation %)
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total,utilization.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
            for line in out.stdout.strip().splitlines():
                index, name, free, total, util = [x.strip() for x in line.split(",")]
                print(f"  GPU {index} {name}: {free} of {total} MiB free, {util}% busy")
                if visible is None or index in visible:
                    gpus.append((visible.index(index) if visible else int(index), int(free), int(util)))
        except Exception as err:
            note(f"nvidia-smi: {type(err).__name__}: {err}")
        if gpus:
            roomy = sum(free >= min_free for _, free, _ in gpus)
            (ok if roomy >= gpu_count else note)(
                f"{roomy} GPUs have at least MIN_FREE_MIB={min_free} free now; train_sft.sh takes {gpu_count}")
        device = max(gpus, key=lambda g: (g[1], -g[2]))[0] if gpus else torch.cuda.current_device()
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            problem("no bf16 on this GPU")
        try:
            from flash_attn import flash_attn_func
            q = torch.randn(1, 16, 8, 64, device=f"cuda:{device}", dtype=torch.bfloat16)
            out = flash_attn_func(q, q, q, causal=True)
            torch.cuda.synchronize()
            ok(f"flash_attn_func ran on cuda:{device} (the one with the most free memory), "
               f"{torch.cuda.get_device_name(device)} capability {torch.cuda.get_device_capability(device)}, "
               f"output {tuple(out.shape)}")
        except Exception as err:
            problem(f"flash-attn on cuda:{device}: {type(err).__name__}: {err}")
        from transformers.utils import is_flash_attn_2_available
        (ok if is_flash_attn_2_available() else problem)(
            f"transformers sees flash_attention_2: {is_flash_attn_2_available()}")
else:
    note("GPUs and flash-attn not checked: run again with --gpu on a GPU node")

print()
if problems:
    print(f"{len(problems)} problem(s):")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("no problems found")
PY
STATUS=$?
if [ -n "${MISSING_LAUNCHER:-}" ]; then STATUS=1; fi
exit $STATUS
