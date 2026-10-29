"""Two checks on how Trust-Align's released model was trained (plan, section 32, 10-29), each read by a rule
written down before the figures.

    # weights: CPU only, in the environment training runs in (trust_align: torch, safetensors)
    python scripts/train/ta_lineage.py weights /data/t_2014041/models/Meta-Llama-3-8B-Instruct \
        --check trustalign=/data/t_2014041/models/trustalign_llama3_8b \
        --known sft-120=outputs_models/sft-ta-repro/checkpoint-120 sft-240=outputs_models/sft-ta-repro/checkpoint-240 \
                dpo-460=outputs_models/dpo-ta-repro/checkpoint-460 evidence-408=outputs_models/sft-evidence/checkpoint-408 \
        --out outputs_lineage/weights.json
    # fingerprint: after scripts/train/train_dpo.sh ta-repro with EVAL_ONLY; no GPU
    python scripts/train/ta_lineage.py fingerprint outputs_models/dpo-eval-ta-repro \
        --ta-state /data/t_2014041/models/trustalign_llama3_8b/trainer_state.json \
        --repro-state outputs_models/dpo-ta-repro/trainer_state.json --out outputs_lineage/fingerprint.json

`weights` asks which model the checked ones were fine-tuned from. Against the parent (Llama-3-8B-Instruct)
it reads every tensor of every model, one at a time, and gives
  - the relative distance |W - W_parent| / |W_parent| over all parameters and by module group;
  - the cosine with the parent of the embedding rows of the chat-format tokens (CHAT_TOKENS): Llama-3-8B's
    base model leaves them untrained and the Instruct model trained them, so a model fine-tuned from the
    base model keeps rows far from the Instruct model's (widely reported, not checked by us);
  - how many singular values of W - W_parent hold RANK_ENERGY of its energy, for a few matrices (full
    fine-tuning against LoRA), reported only.
The models in --known are fine-tuned from the parent by us and give the scale; the rule (`weights_verdict`)
reads each --check model against them.

`fingerprint` compares starting points of DPO by the mean log-probabilities of the DPO validation pairs.
train_dpo.sh with EVAL_ONLY runs Trust-Align's dpo.py with learning rate 0 for one step on each model, so
its final evaluation gives that model's figures (policy and reference are the same model, rewards 0). A
DPO run's trainer_state.json gives the same figures for its starting point (the reference: policy
log-probability minus reward / beta, at every evaluation), and its policy's at the last evaluation. The
rule (`fingerprint_verdict`) first checks the method on the two models whose figures the logs give, then
looks for the reproduction's SFT checkpoint closest to Trust-Align's starting point.
"""
import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CHAT_TOKENS = ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")
EMBEDDING = "model.embed_tokens.weight"
RANK_LAYERS, RANK_MATRICES, RANK_ENERGY = (0, 15, 31), ("self_attn.q_proj", "mlp.down_proj"), 0.9
# the rules (10-29, user): from the parent if within NEAR x the farthest known model and every chat-token row
# at least COS_SAME alike; not from it if FAR x or more, or a row below COS_APART; else discussed
NEAR, FAR, COS_SAME, COS_APART = 3, 10, 0.99, 0.9
# the method must give the logs' figures within VALIDATE (both sides); a starting point matches within MATCH
VALIDATE, MATCH, UNCHANGED = 0.2, 0.5, 0.01
VALIDATION = {"sft-120": "repro", "trustalign": "ta"}   # EVAL_ONLY name -> whose log gives its figures


def group(tensor):
    if "embed_tokens" in tensor:
        return "embedding"
    if tensor.startswith("lm_head"):
        return "lm_head"
    if ".self_attn." in tensor:
        return "attention"
    if ".mlp." in tensor:
        return "mlp"
    return "norm"


def tensor_files(model_dir):
    """{tensor name: safetensors file} of a saved model."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            return {name: os.path.join(model_dir, shard) for name, shard in json.load(f)["weight_map"].items()}
    single = os.path.join(model_dir, "model.safetensors")
    if not os.path.isfile(single):
        raise FileNotFoundError(f"{model_dir}：没有 model.safetensors 或它的 index")
    from safetensors import safe_open
    with safe_open(single, framework="pt") as f:
        return {name: single for name in f.keys()}


def chat_token_ids(model_dir):
    """{token: id} of CHAT_TOKENS, from the added tokens of the model's tokenizer.json."""
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        added = {t["content"]: t["id"] for t in json.load(f)["added_tokens"]}
    missing = [t for t in CHAT_TOKENS if t not in added]
    if missing:
        raise ValueError(f"{model_dir} 的分词器里没有 {'、'.join(missing)}")
    return {t: added[t] for t in CHAT_TOKENS}


def relative(sums):
    """{"all" and each group: |diff| / |parent|} from the sums of squares by group."""
    out = {g: math.sqrt(sums["diff"][g] / sums["parent"][g]) for g in sorted(sums["diff"])}
    out["all"] = math.sqrt(sum(sums["diff"].values()) / sum(sums["parent"].values()))
    return out


def energy_rank(squares, share):
    """How many of the largest squared singular values make up `share` of their sum."""
    ordered = sorted(squares, reverse=True)
    total, running = sum(ordered), 0.0
    for n, value in enumerate(ordered, 1):
        running += value
        if running >= share * total:
            return n
    return len(ordered)


def rank_tensor(tensor):
    return any(tensor == f"model.layers.{layer}.{matrix}.weight" for layer in RANK_LAYERS for matrix in RANK_MATRICES)


def compare(parent, models):
    """Per model (name, path): relative distances, chat-token rows and ranks against the parent."""
    import torch
    from safetensors import safe_open
    files = {"": tensor_files(parent)}
    files.update({name: tensor_files(path) for name, path in models})
    ids = chat_token_ids(parent)
    handles = {}

    def load(model, tensor):
        if tensor not in files[model]:
            raise ValueError(f"{model} 没有 {tensor}")
        path = files[model][tensor]
        if path not in handles:
            handles[path] = safe_open(path, framework="pt")
        return handles[path].get_tensor(tensor).float()

    sums = {name: {"diff": {}, "parent": {}} for name, _ in models}
    rows = {name: {} for name, _ in models}
    ranks = {name: {} for name, _ in models}
    for n, tensor in enumerate(sorted(files[""]), 1):
        if n % 50 == 0:
            print(f"  {n} / {len(files[''])} tensors", flush=True)
        base = load("", tensor)
        g = group(tensor)
        for name, _ in models:
            weight = load(name, tensor)
            if weight.shape != base.shape:
                raise ValueError(f"{name} 的 {tensor} 形状 {tuple(weight.shape)}，父模型是 {tuple(base.shape)}")
            diff = weight - base
            sums[name]["diff"][g] = sums[name]["diff"].get(g, 0.0) + float(diff.pow(2).sum())
            sums[name]["parent"][g] = sums[name]["parent"].get(g, 0.0) + float(base.pow(2).sum())
            if tensor == EMBEDDING:
                rows[name] = {token: {"cosine": float(torch.nn.functional.cosine_similarity(weight[i], base[i], dim=0)),
                                      "norm": float(weight[i].norm()), "parent_norm": float(base[i].norm())}
                              for token, i in ids.items()}
            if rank_tensor(tensor):
                squares = [float(s) ** 2 for s in torch.linalg.svdvals(diff)]
                ranks[name][tensor] = {"rank": energy_rank(squares, RANK_ENERGY), "of": min(diff.shape)}
            del weight, diff
    return {name: {"distance": relative(sums[name]), "chat_rows": rows[name], "ranks": ranks[name]} for name, _ in models}


def weights_verdict(models, known, checked):
    """{checked name: (status, sentence)}: status "from", "not" or "discuss" (10-29 rule)."""
    top = max(models[name]["distance"]["all"] for name in known)
    out = {}
    for name in checked:
        distance = models[name]["distance"]["all"]
        cosine = min(row["cosine"] for row in models[name]["chat_rows"].values())
        facts = f"整体距离 {distance:.2e}，是已知模型最大值 {top:.2e} 的 {distance / top:.1f} 倍；对话 token 的词向量余弦最低 {cosine:.3f}"
        if distance <= NEAR * top and cosine >= COS_SAME:
            out[name] = ("from", f"{name}：从父模型训出来的（{facts}）。")
        elif distance >= FAR * top or cosine < COS_APART:
            out[name] = ("not", f"{name}：不是从父模型训出来的（{facts}）。下载 Llama-3-8B 基础模型，对它再算一遍。")
        else:
            out[name] = ("discuss", f"{name}：判不了，先讨论（{facts}）。")
    return out


def reference_logps(state, beta):
    """(chosen, rejected) mean log-probabilities of a DPO run's reference model on its validation pairs."""
    evals = [e for e in state["log_history"] if "eval_logps/chosen" in e]
    if not evals:
        raise ValueError("trainer_state 里没有验证的记录")
    out = []
    for side in ("chosen", "rejected"):
        values = [e[f"eval_logps/{side}"] - e[f"eval_rewards/{side}"] / beta for e in evals]
        if max(values) - min(values) > 0.05:
            raise ValueError(f"参考模型的 {side} 在各次验证之间不一样（{min(values):.3f}–{max(values):.3f}）：β 不对，或者不是同一个参考模型")
        out.append(sum(values) / len(values))
    return tuple(out)


def final_logps(state):
    """(chosen, rejected) of the policy at the last evaluation, which must be the saved step."""
    evals = [e for e in state["log_history"] if "eval_logps/chosen" in e]
    if not evals or evals[-1]["step"] != state["global_step"]:
        raise ValueError("最后一次验证不在保存的那一步，验证不了这个模型")
    return evals[-1]["eval_logps/chosen"], evals[-1]["eval_logps/rejected"]


def read_eval_only(root):
    """{name: (chosen, rejected, largest |reward|)} of the EVAL_ONLY runs under root."""
    out = {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "eval_results.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                e = json.load(f)
            out[name] = (e["eval_logps/chosen"], e["eval_logps/rejected"],
                         max(abs(e["eval_rewards/chosen"]), abs(e["eval_rewards/rejected"])))
    return out


def order(name):
    m = re.fullmatch(r"sft-(\d+)", name)
    return (0, -1) if name == "instruct" else (1, int(m.group(1))) if m else (2, 0)


def fingerprint_verdict(results, expected, target):
    """Sentences by the 10-29 rule and the matched starting point (or None). expected: {name: (chosen,
    rejected)} the logs give for VALIDATION's models; target: Trust-Align's starting point."""
    lines, passed = [], True
    for name, (chosen, rejected, reward) in results.items():
        if reward > UNCHANGED:
            lines.append(f"{name}：奖励 {reward:.4f}，模型在这一步里变了，这一行不能用。")
            passed = False
    for name, want in expected.items():
        if name not in results:
            lines.append(f"验算缺 {name}，判不了。")
            passed = False
            continue
        gap = max(abs(results[name][0] - want[0]), abs(results[name][1] - want[1]))
        ok = gap <= VALIDATE
        lines.append(f"验算 {name}：{results[name][0]:.2f} / {results[name][1]:.2f}，日志 {want[0]:.2f} / {want[1]:.2f}，"
                     f"差 {gap:.3f}，{'过' if ok else '没过'}（线 {VALIDATE}）。")
        passed &= ok
    if not passed:
        lines.append("上面有没过的：算出的数和日志不可比，先停下讨论，不读哪一步对得上。")
        return lines, None
    near = {name: math.dist(values[:2], target) for name, values in results.items()   # starting points only
            if name != "trustalign" and max(abs(values[0] - target[0]), abs(values[1] - target[1])) <= MATCH}
    if near:
        best = min(near, key=near.get)
        lines.append(f"对上了（正负例都在 {MATCH} 以内）：{'、'.join(sorted(near, key=order))}；最近的是 {best}，"
                     "重训复现的 DPO 从它开始。")
        return lines, best
    lines.append(f"哪一步都对不上（线 {MATCH}）：SFT 的差别不在训练量上；重训复现时仍从第 120 步开始。")
    return lines, None


def write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def pairs(items):
    out = []
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"不是 名字=路径：{item}")
        out.append((name, path))
    return out


def run_weights(args):
    checked, known = pairs(args.check), pairs(args.known)
    names = [name for name, _ in checked + known]
    if len(set(names)) != len(names):
        raise SystemExit("名字重复了")
    models = compare(args.parent, checked + known)
    verdict = weights_verdict(models, [n for n, _ in known], [n for n, _ in checked])
    print(f"\n和父模型 {args.parent} 的相对距离（全部参数 / 各组）和对话 token 的词向量余弦：")
    for name, _ in checked + known:
        d, rows = models[name]["distance"], models[name]["chat_rows"]
        print(f"  {name:14s} {d['all']:.2e}  " + "  ".join(f"{g} {d[g]:.2e}" for g in sorted(d) if g != "all")
              + "  |  " + "  ".join(f"{t} {r['cosine']:.3f}" for t, r in rows.items()))
        print("  " + " " * 14 + " 差值的秩（占 90% 能量 / 满秩）：" + "，".join(
            f"{t.replace('model.layers.', '')} {r['rank']}/{r['of']}" for t, r in models[name]["ranks"].items()))
    print("\n10-29 的判法：")
    for status, sentence in verdict.values():
        print("  " + sentence)
    write_json(args.out, {"parent": args.parent, "checked": dict(checked), "known": dict(known), "models": models,
                          "verdict": {name: {"status": s, "sentence": t} for name, (s, t) in verdict.items()}})
    print(f"-> {args.out}")
    return 0


def run_fingerprint(args):
    import yaml
    with open(args.dpo_config, encoding="utf-8") as f:
        beta = float(yaml.safe_load(f)["beta"])
    with open(args.ta_state, encoding="utf-8") as f:
        ta = json.load(f)
    with open(args.repro_state, encoding="utf-8") as f:
        repro = json.load(f)
    target = reference_logps(ta, beta)
    expected = {"sft-120": reference_logps(repro, beta), "trustalign": final_logps(ta)}
    results = dict(sorted(read_eval_only(args.root).items(), key=lambda item: order(item[0])))
    print(f"DPO 验证对上的平均对数概率（正例 / 负例），目标是 TA 的 SFT 起点 {target[0]:.2f} / {target[1]:.2f}：")
    for name, (chosen, rejected, _) in results.items():
        print(f"  {name:12s} {chosen:8.2f} {rejected:8.2f}   差 {chosen - target[0]:+.2f} {rejected - target[1]:+.2f}")
    lines, best = fingerprint_verdict(results, expected, target)
    print("\n10-29 的判法：")
    for line in lines:
        print("  " + line)
    write_json(args.out, {"beta": beta, "target": target, "expected": expected,
                          "results": {name: {"chosen": c, "rejected": r, "largest_reward": w} for name, (c, r, w) in results.items()},
                          "verdict": lines, "start": best})
    print(f"-> {args.out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("weights", help="distances of the weights from a parent model")
    p.add_argument("parent", help="the parent model's directory (Llama-3-8B-Instruct)")
    p.add_argument("--check", nargs="+", required=True, metavar="NAME=PATH", help="models whose parent is in question")
    p.add_argument("--known", nargs="+", required=True, metavar="NAME=PATH", help="models fine-tuned from the parent by us")
    p.add_argument("--out", default="outputs_lineage/weights.json")
    p = sub.add_parser("fingerprint", help="DPO starting points by their log-probabilities of the validation pairs")
    p.add_argument("root", help="train_dpo.sh's EVAL_ONLY output, <MODEL_ROOT>/dpo-eval-<row>")
    p.add_argument("--ta-state", required=True, help="trainer_state.json of Trust-Align's released model")
    p.add_argument("--repro-state", required=True, help="trainer_state.json of the reproduction's DPO run")
    p.add_argument("--dpo-config", default=os.path.join(REPO, "training", "dpo.yaml"), help="for beta")
    p.add_argument("--out", default="outputs_lineage/fingerprint.json")
    args = parser.parse_args(argv)
    return run_weights(args) if args.command == "weights" else run_fingerprint(args)


if __name__ == "__main__":
    sys.exit(main())
