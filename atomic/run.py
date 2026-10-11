"""Entry point: python -m atomic.run --dataset asqa [--limit 100] [--mock]

Outputs (under <output_dir>/<dataset>/, suffixed with the shard when sharding):
  units.jsonl    one line per processed sentence/answer; append-only checkpoint
  claims.jsonl   one line per sample with its merged atomic claims
  failed.jsonl   units that still fail a hard check after all repair rounds
  stats.json     counters for the run
"""
import argparse
import asyncio
import json
import os
import sys
import time
import zlib

from .config import load_config
from .data import iter_samples
from .llm import LLMClient
from .nli import NLIService
from .pipeline import OK_STATUSES, Pipeline


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, choices=["asqa", "eli5", "qampari"])
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--data", help="dataset file or directory (overrides paths.datasets)")
    parser.add_argument("--output-dir", help="overrides paths.output_dir")
    parser.add_argument("--limit", type=int, help="only process the first N samples")
    parser.add_argument("--shard", default="0/1", help="I/N: process shard I of N (by sample id)")
    parser.add_argument("--retry-failed", action="store_true",
                        help="re-run units recorded as failed / warning")
    parser.add_argument("--mock", action="store_true",
                        help="local debugging: fake LLM server + lexical NLI, no GPU needed")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set llm.concurrency=8")
    return parser.parse_args(argv)


def load_checkpoint(path, retry_failed):
    """Latest record per unit key; units that must be re-run are left out."""
    records = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a killed job
                records[record["key"]] = record
    reusable = ("passed", "non_content") if retry_failed else OK_STATUSES + ("failed",)
    return {k: r for k, r in records.items() if r["status"] in reusable}


def derived_rates(stats, seconds):
    """Throughput figures computed from the raw counters, for sizing a full run."""
    seconds = max(seconds, 1e-3)

    def total(prefix):
        return sum(v for k, v in stats.items() if k.startswith(prefix + "."))

    units = sum(v for k, v in stats.items()
                if k.startswith("unit.") and k != "unit.cached")
    rates = {
        "rate.units_per_second": round(units / seconds, 2),
        "rate.llm_calls_per_second": round(total("llm_calls") / seconds, 2),
        "rate.completion_tokens_per_second": round(total("llm_completion_tokens") / seconds, 1),
    }
    for key, calls in stats.items():
        if key.startswith("llm_calls.") and calls:
            name = key.split(".", 1)[1]
            rates[f"latency.{name}"] = round(stats.get(f"llm_seconds.{name}", 0) / calls, 2)
    for key, batches in stats.items():
        if key.startswith("nli_batches.") and batches:
            name = key.split(".", 1)[1]
            replicas = stats.get(f"nli_replicas.{name}", 1)
            rates[f"nli_mean_batch.{name}"] = round(stats[f"nli_batch_pairs.{name}"] / batches, 1)
            rates[f"nli_busy_share.{name}"] = round(
                stats[f"nli_seconds.{name}"] / (seconds * replicas), 2)
            rates[f"nli_pairs_per_second.{name}"] = round(
                stats[f"nli_batch_pairs.{name}"] / max(stats[f"nli_seconds.{name}"], 1e-3) * replicas, 1)
    for key in [k for k in stats if k.startswith(("llm_seconds.", "nli_seconds."))]:
        stats[key] = round(stats[key], 1)
    return rates


def in_shard(sample_id, index, total):
    return total == 1 or zlib.crc32(sample_id.encode("utf-8")) % total == index


async def run(args):
    cfg = load_config(args.config, args.set)
    mock_server = None
    if args.mock:
        from .mock import start_mock_server
        mock_server, base_url = start_mock_server()
        cfg["llm"].update(base_url=base_url, structured_mode="json_schema")
        cfg["nli"]["backend"] = "mock"
        print(f"[mock] fake LLM server at {base_url}; outputs are for plumbing tests only")

    if args.dataset == "qampari" and cfg["nli"]["backend"] == "hf":
        cfg["nli"]["backend"] = "none"   # QAMPARI is verified without NLI: do not load the models
    data_path = args.data or cfg["paths"]["datasets"][args.dataset]
    shard_index, shard_total = (int(x) for x in args.shard.split("/"))
    suffix = f".shard{shard_index}of{shard_total}" if shard_total > 1 else ""
    out_dir = os.path.join(args.output_dir or cfg["paths"]["output_dir"], args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    units_path = os.path.join(out_dir, f"units{suffix}.jsonl")
    claims_path = os.path.join(out_dir, f"claims{suffix}.jsonl")
    failed_path = os.path.join(out_dir, f"failed{suffix}.jsonl")
    stats_path = os.path.join(out_dir, f"stats{suffix}.json")

    stats = {}
    cached = load_checkpoint(units_path, args.retry_failed)
    print(f"dataset={args.dataset} data={data_path} out={out_dir} resumed_units={len(cached)}")
    nli = NLIService(cfg["nli"], stats)
    llm = LLMClient(cfg["llm"], stats)
    pipeline = Pipeline(cfg, llm, nli, stats)

    started = time.time()
    done = 0
    slots = asyncio.Semaphore(cfg["pipeline"]["sample_concurrency"])
    tasks = set()
    with open(units_path, "a", encoding="utf-8") as units_file, \
            open(claims_path + ".tmp", "w", encoding="utf-8") as claims_file, \
            open(failed_path + ".tmp", "w", encoding="utf-8") as failed_file:

        def on_unit_done(record):
            units_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            units_file.flush()

        async def one_sample(sample):
            nonlocal done
            try:
                result, records = await pipeline.process_sample(sample, cached, on_unit_done)
                claims_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                for record in records:
                    if record["status"] not in OK_STATUSES:
                        failed_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as err:
                stats["sample.crashed"] = stats.get("sample.crashed", 0) + 1
                print(f"[error] sample {sample.id}: {err!r}", file=sys.stderr)
            finally:
                done += 1
                if done % cfg["pipeline"]["progress_every"] == 0:
                    rate = done / (time.time() - started)
                    units = {k[5:]: v for k, v in stats.items() if k.startswith("unit.")}
                    print(f"[{time.strftime('%H:%M:%S')}] samples={done} "
                          f"({rate:.2f}/s) units={units}", flush=True)
                slots.release()

        seen = 0
        dataset_cfg = cfg["datasets"].get(args.dataset, {})
        for sample in iter_samples(args.dataset, data_path, dataset_cfg):
            if not in_shard(sample.id, shard_index, shard_total):
                continue
            if args.limit is not None and seen >= args.limit:
                break
            seen += 1
            await slots.acquire()
            task = asyncio.create_task(one_sample(sample))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        await asyncio.gather(*tasks)

    os.replace(claims_path + ".tmp", claims_path)
    os.replace(failed_path + ".tmp", failed_path)
    elapsed = time.time() - started
    stats["samples"] = seen
    stats["seconds"] = round(elapsed, 1)
    stats.update(derived_rates(stats, elapsed))
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(stats.items())), f, indent=2)
    print(json.dumps(dict(sorted(stats.items())), indent=2))
    print(f"claims -> {claims_path}\nfailed -> {failed_path}")

    llm.close()
    nli.close()
    if mock_server:
        mock_server.shutdown()
        mock_server.server_close()
    if seen == 0:
        print("No samples were loaded. Run scripts/inspect_dataset.py on the dataset path and "
              "check datasets.<name>.files / split in the config.", file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
