"""Step 18: before a DPO run, check token by token that TA's dpo.py will see each pair as SFT saw it.

    # the environment DPO trains in (trust_align: trl 0.11.1, transformers, datasets); no GPU needed
    python scripts/train/check_dpo_data.py evidence-s42 evidence-s43 align-s42 align-s43

For each starting point (configs/default.yaml dpo.starts) it reads <data-root>/<data>/{train,test} (<data> is
the starting point's `data`, else its name; ta-repro-b192 trains on ta-repro's pairs) as dpo.py loads them, sets up the starting checkpoint's tokenizer as dpo.py does (the pad token, the
chat template it sets only when the model path contains "llama-3"), and encodes every pair with
trl's own `_tokenize`, the function DPOTrainer maps the data with, after dpo.py's formatting (the
prompt as a user message in the chat template, no assistant header). Each pair is put against the
SFT encoding of the same exchange (`apply_chat_template` of user prompt and assistant answer, as
TA's sft_only_out.py encodes a record):

  - chosen and rejected must be dpo.answer_head + answer + dpo.answer_tail, without leading or trailing
    blanks (SFT's template trims them; DPO's answers are not trimmed);
  - prompt + chosen, prompt + rejected must be the SFT tokens exactly: one BOS, the template applied
    once, the assistant header, no second eos after the answer's <|eot_id|>;
  - the labels must mask the prompt and keep every answer token (the assistant header included,
    which is the same on both sides and cancels in the loss: plan, section 32);
  - pairs longer than max_length (training/dpo.yaml) are counted apart: trl would cut them.

It also checks the tokenizer itself: its chat template is the one SFT trained with (TA's Llama-3
template in sft_only_out.py), its eos is dpo.answer_tail, it has a pad token; and that the TA scripts
it reads the template from are those of the pinned commit (configs/default.yaml trust_align.commit). The result goes to
<data-root>/<data>/token_check.json (with the sha256 of train.jsonl / test.jsonl and the model path):
scripts/train/train_dpo.sh trains only on data with a passed check. Exit status 1 when a row fails.

A starting point with `as_is: true` (ta-repro: TA's own pairs, scripts/train/export_ta_repro.py) is the
reproduction of TA's DPO, whose pairs are not ours to fix: dpo.py wraps TA's plain-text prompts in the
chat template once, without the assistant head, and its answers are not wrapped in the head and tail (a
prompt that carried the template already would be wrapped twice; Align has none, checked 10-28). Its pairs are
encoded the same way and what dpo.py makes of them is counted (`AS_IS_NOTES`), not held against them;
the tokenizer, the files and the pinned commit are checked as for the others.
"""
import argparse
import ast
import collections
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402
from scripts.common import trust_align_pin  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REASONS = {"not_wrapped": "chosen / rejected 不是头 + 回答 + 尾", "blanks": "回答或提示词首尾有空白（SFT 的模板会去掉）",
           "too_long": "超过 max_length，trl 会截断", "chosen_differs": "prompt + chosen 和 SFT 的 token 不同",
           "rejected_differs": "prompt + rejected 和 SFT 时同样一问一答的 token 不同",
           "labels": "labels 没有正好遮住提示词", "bos": "BOS 不是正好 1 个"}
AS_IS_NOTES = {"templated": "提示词本来就套着对话模板，dpo.py 又套一次", "bos": "BOS 不是正好 1 个",
               "same_sides": "chosen 和 rejected 一字不差", "too_long": "超过 max_length，trl 会截断",
               "prompt_cut": "提示词超过 max_prompt_length，trl 会截掉开头"}


def unwrap(text, formats):
    """The answer inside dpo.answer_head ... dpo.answer_tail; None when it is not wrapped so."""
    head, tail = formats["answer_head"], formats["answer_tail"]
    if not (text.startswith(head) and text.endswith(tail)) or len(text) < len(head) + len(tail):
        return None
    return text[len(head):len(text) - len(tail)]


def pair_problems(row, formats, sft, prompt_length, dpo, bos_id, max_length):
    """What is wrong with one pair as trl encodes it, [] when nothing. `sft`: side -> the SFT tokens of
    the user prompt and that answer; `prompt_length`: the SFT tokens of the prompt alone; `dpo`: one
    example of trl's _tokenize output (chosen_input_ids, chosen_labels, rejected_...)."""
    answers = {side: unwrap(row[side], formats) for side in ("chosen", "rejected")}
    if None in answers.values():
        return ["not_wrapped"]
    found = []
    if any(text != text.strip() for text in [row["prompt"], *answers.values()]):
        found.append("blanks")
    if max(len(tokens) for tokens in sft.values()) > max_length:
        return found + ["too_long"]
    for side in ("chosen", "rejected"):
        ids, labels = dpo[f"{side}_input_ids"], dpo[f"{side}_labels"]
        if ids != sft[side]:
            found.append(f"{side}_differs")
        if labels[:prompt_length] != [-100] * prompt_length or labels[prompt_length:] != ids[prompt_length:]:
            found.append("labels")
        if ids.count(bos_id) != 1:
            found.append("bos")
    return sorted(set(found), key=list(REASONS).index)


def as_is_notes(row, dpo, bos_id, lengths, max_length, max_prompt_length):
    """What dpo.py makes of one pair of TA's own data (a starting point with as_is), keys of AS_IS_NOTES.
    `lengths`: tokens of the prompt as dpo.py formats it, and of it with each answer, before trl cuts."""
    found = []
    if "<|start_header_id|>" in row["prompt"]:
        found.append("templated")
    if any(dpo[f"{side}_input_ids"].count(bos_id) != 1 for side in ("chosen", "rejected")):
        found.append("bos")
    if row["chosen"] == row["rejected"]:
        found.append("same_sides")
    if max(lengths["chosen"], lengths["rejected"]) > max_length:
        found.append("too_long")
    if lengths["prompt"] > max_prompt_length:
        found.append("prompt_cut")
    return found


def sft_template(trust_align):
    """The Llama-3 chat template TA's sft_only_out.py sets, which SFT trained with."""
    with open(os.path.join(trust_align, "trust_align", "sft_only_out.py"), encoding="utf-8") as f:
        source = f.read()
    found = re.search(r'elif "llama-3" in .*?\n\s*tokenizer\.chat_template = ("(?:[^"\\]|\\.)*")', source)
    return ast.literal_eval(found[1]) if found else None


def dpo_tokenizer(model, trust_align):
    """The tokenizer as TA's dpo.py sets it up for this model path."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.unk_token_id
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"
    if "llama-3" in model.lower():
        with open(os.path.join(trust_align, "trust_align", "dpo.py"), encoding="utf-8") as f:
            found = re.search(r'tokenizer\.chat_template = ("(?:[^"\\]|\\.)*")', f.read())
        tokenizer.chat_template = ast.literal_eval(found[1])
        tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids("<|reserved_special_token_0|>")
    return tokenizer


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def data_dir(data_root, row, start):
    """Where a starting point's pairs are: <data-root>/<its `data`, else its own name>."""
    return os.path.join(data_root, start.get("data", row))


def check_row(row, cfg, args, template, settings):
    from datasets import load_from_disk
    from trl.trainer.dpo_trainer import _tokenize       # trl 0.11.1: what DPOTrainer maps the data with

    formats = cfg["dpo"]
    start = cfg["dpo"]["starts"][row]
    model = start["model"] if os.path.isabs(start["model"]) else os.path.join(REPO, start["model"])
    data = data_dir(args.data_root, row, start)
    problems, counts, example = [], collections.Counter(), None
    sets = {}
    for split in ("train", "test"):
        try:
            sets[split] = load_from_disk(os.path.join(data, split))
        except Exception as err:
            problems.append(f"{data}/{split} 读不出来（{type(err).__name__}: {err}）：在这个环境里重新导出")
            continue
        with open(os.path.join(data, f"{split}.jsonl"), encoding="utf-8") as f:
            lines = sum(1 for line in f if line.strip())
        if sets[split].num_rows != lines:
            problems.append(f"{split}：save_to_disk 有 {sets[split].num_rows} 行，{split}.jsonl 有 {lines} 行")
        missing = {"prompt", "chosen", "rejected"} - set(sets[split].column_names)
        if missing:
            problems.append(f"{split}：缺少列 {sorted(missing)}")
            del sets[split]

    tokenizer = dpo_tokenizer(model, args.trust_align)
    as_is = bool(start.get("as_is"))
    if template is None:
        problems.append(f"{args.trust_align}/trust_align/sft_only_out.py 里找不到 SFT 用的 Llama-3 模板")
    elif tokenizer.chat_template != template:
        problems.append("起点分词器的对话模板不是 SFT 用的那个：用一个路径含 llama-3 的软链接当起点，dpo.py 才会换上它")
    if tokenizer.eos_token != formats["answer_tail"] and not as_is:
        problems.append(f"起点分词器的 eos 是 {tokenizer.eos_token!r}，不是 {formats['answer_tail']!r}：trl 会在回答后再加一个")
    if tokenizer.pad_token_id is None:
        problems.append("起点分词器没有 pad，dpo.py 也补不上")
    for split, pairs in sets.items():
        for pair in pairs:
            user = [{"role": "user", "content": pair["prompt"]}]
            prompt = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=False)
            encoded = _tokenize({"prompt": [prompt], "chosen": [pair["chosen"]], "rejected": [pair["rejected"]]},
                                tokenizer, settings)
            dpo = {key: value[0] for key, value in encoded.items()}
            if as_is:
                count = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])   # noqa: E731
                lengths = {"prompt": count(prompt)}
                lengths.update((side, lengths["prompt"] + count(pair[side])) for side in ("chosen", "rejected"))
                counts.update(as_is_notes(pair, dpo, tokenizer.bos_token_id, lengths,
                                          settings.max_length, settings.max_prompt_length))
                counts["pairs"] += 1
                if example is None:
                    example = tokenizer.decode(dpo["chosen_input_ids"][:24])
                continue
            sft = {side: tokenizer.apply_chat_template(
                user + [{"role": "assistant", "content": unwrap(pair[side], formats) or ""}],
                tokenize=True, add_generation_prompt=False) for side in ("chosen", "rejected")}
            prompt_length = len(tokenizer.apply_chat_template(user, tokenize=True, add_generation_prompt=False))
            found = pair_problems(pair, formats, sft, prompt_length, dpo, tokenizer.bos_token_id, settings.max_length)
            counts.update(found)
            counts["pairs"] += 1
            if example is None and not found:
                ids = dpo["chosen_input_ids"]
                example = tokenizer.decode(ids[max(0, prompt_length - 12):])
    for reason in () if as_is else REASONS:
        if counts[reason] and reason != "too_long":
            problems.append(f"{counts[reason]} 对{REASONS[reason]}")
    return {"row": row, "model": os.path.realpath(model), "ok": not problems, "problems": problems, "as_is": as_is,
            "pairs": counts.pop("pairs", 0), "counts": dict(counts), "example": example,
            "settings": vars(settings), "checked": time.strftime("%Y-%m-%d %H:%M:%S"),
            "data": {name: _sha256(os.path.join(data, name)) for name in ("train.jsonl", "test.jsonl")},
            "versions": _versions()}


def _versions():
    from importlib import metadata
    found = {}
    for name in ("trl", "transformers", "tokenizers", "datasets"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def settings_of(path):
    """What trl's _tokenize reads of DPOConfig: max_length, max_prompt_length (training/dpo.yaml),
    truncation_mode and label_pad_token_id (DPOConfig's defaults, which the file leaves alone)."""
    import yaml
    from trl import DPOConfig
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    defaults = {field.name: field.default for field in dataclasses.fields(DPOConfig)}
    return types.SimpleNamespace(max_length=config["max_length"], max_prompt_length=config["max_prompt_length"],
                                 truncation_mode=config.get("truncation_mode", defaults["truncation_mode"]),
                                 label_pad_token_id=config.get("label_pad_token_id", defaults["label_pad_token_id"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", nargs="*", help="starting points (default every one in dpo.starts)")
    parser.add_argument("--data-root", default="outputs_dpo/data", help="dpo_pairs.py export's --out-dir")
    parser.add_argument("--trust-align", default=os.environ.get("TRUST_ALIGN", "/data/t_2014041/25_yy/projects/trust-align"))
    parser.add_argument("--dpo-config", default=os.path.join(REPO, "training", "dpo.yaml"))
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    rows = args.rows or list(cfg["dpo"]["starts"])
    unknown = [row for row in rows if row not in cfg["dpo"]["starts"]]
    if unknown:
        print(f"dpo.starts 里没有：{'、'.join(unknown)}", file=sys.stderr)
        return 1
    template = sft_template(args.trust_align)
    settings = settings_of(args.dpo_config)
    pinned = trust_align_pin.problems([os.path.join(args.trust_align, "trust_align", name)
                                       for name in ("sft_only_out.py", "dpo.py")], cfg["trust_align"]["commit"])
    failed = False
    for row in rows:
        result = check_row(row, cfg, args, template, settings)
        if pinned:
            result["problems"] = [f"Trust-Align：{problem}" for problem in pinned] + result["problems"]
            result["ok"] = False
        out = os.path.join(data_dir(args.data_root, row, cfg["dpo"]["starts"][row]), "token_check.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n===== {row}：{result['pairs']} 对，起点 {result['model']} =====")
        if result["as_is"]:
            print("  照原样（TA 的复现），只记下 dpo.py 怎么处理这些对：" + "，".join(
                f"{note} {result['counts'].get(key, 0)} 对" for key, note in AS_IS_NOTES.items()))
            print(f"  编码后的开头：{result['example']!r}")
        elif result["counts"].get("too_long"):
            print(f"  超过 max_length {settings.max_length}、trl 会截断的：{result['counts']['too_long']} 对（不算错，记下）")
        for problem in result["problems"]:
            print(f"  PROBLEM: {problem}")
        if result["ok"] and result["as_is"]:
            print("  ok：分词器、数据文件和 TA 的提交都对")
        elif result["ok"]:
            print(f"  ok：每一对都和 SFT 的 token 一致；提示词结尾和正例开头：{result['example']!r}")
        print(f"  -> {out}")
        failed |= not result["ok"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
