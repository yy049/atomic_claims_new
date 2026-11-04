"""Copy a model whose weights are PyTorch pickles into a new directory with the weights as safetensors.

    python scripts/evaluation/bin_to_safetensors.py <model dir> <new dir>

A pickle runs whatever code it names when it is loaded; torch.load(weights_only=True) unpickles tensors and plain
containers only, so a model from the Hub (selfrag/selfrag_llama2_7b ships pytorch_model-*.bin only) is read here
that way once, and vLLM and transformers then load the safetensors. The other files (config, tokenizer) are
copied as they are; symbolic links and folders are not. The tensors written must be the ones the pickles' index
names. Runs where torch and safetensors are (Self-RAG's environment); refuses a new directory that exists.
"""
import argparse
import json
import os
import shutil
import sys

INDEX = "pytorch_model.bin.index.json"


def safetensors_name(shard):
    """pytorch_model-00001-of-00002.bin -> model-00001-of-00002.safetensors, as transformers names them."""
    base = shard[:-len(".bin")] if shard.endswith(".bin") else shard
    return (base.replace("pytorch_model", "model", 1) if base.startswith("pytorch_model") else base) + ".safetensors"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir")
    parser.add_argument("out_dir")
    args = parser.parse_args(argv)
    if os.path.exists(args.out_dir):
        print(f"{args.out_dir} 已存在，不覆盖。", file=sys.stderr)
        return 1
    import torch
    from safetensors.torch import save_file

    index_path = os.path.join(args.model_dir, INDEX)
    named = None
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            named = json.load(f)["weight_map"]
        shards = sorted(set(named.values()))
    else:
        shards = ["pytorch_model.bin"]
    tmp = args.out_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    weight_map, total = {}, 0
    for shard in shards:
        state = torch.load(os.path.join(args.model_dir, shard), map_location="cpu", weights_only=True)
        tensors = {key: value.contiguous() for key, value in state.items()}
        name = safetensors_name(shard)
        save_file(tensors, os.path.join(tmp, name), metadata={"format": "pt"})
        for key, value in tensors.items():
            weight_map[key] = name
            total += value.numel() * value.element_size()
        print(f"{shard} -> {name}：{len(tensors)} 个张量", flush=True)
        del state, tensors
    if named is not None and set(named) != set(weight_map):
        print(f"写出的张量和 {INDEX} 列的不一样：多 {len(set(weight_map) - set(named))} 个，少 {len(set(named) - set(weight_map))} 个。",
              file=sys.stderr)
        return 1
    with open(os.path.join(tmp, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
    for name in sorted(os.listdir(args.model_dir)):
        path = os.path.join(args.model_dir, name)
        if name.endswith(".bin") or name == INDEX or os.path.islink(path) or not os.path.isfile(path):
            continue
        shutil.copy2(path, os.path.join(tmp, name))
    os.rename(tmp, args.out_dir)
    print(f"-> {args.out_dir}：{len(weight_map)} 个张量，{total / 2**30:.1f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
