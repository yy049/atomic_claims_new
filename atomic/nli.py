"""NLI models behind an async micro-batcher.

Pipeline coroutines ask about one (premise, hypothesis) pair at a time; the
service groups concurrent requests into GPU batches, one worker per model.
torch / transformers are imported lazily so mock runs need neither.
"""
import asyncio
import hashlib
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from .checks import content_tokens

_CACHE_SIZE = 500_000


class T5TrueNLI:
    """google/t5_xxl_true_nli_mixture: generates "1" when the premise entails the hypothesis."""

    def __init__(self, cfg, device=None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.name, self.batch_size, self.max_length = cfg["name"], cfg["batch_size"], cfg["max_length"]
        self.device = (device or cfg.get("device", "cuda:0")) if torch.cuda.is_available() else "cpu"
        dtype = getattr(torch, cfg.get("dtype", "bfloat16")) if self.device != "cpu" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["path"])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(cfg["path"], torch_dtype=dtype)
        self.model.to(self.device).eval()

    def predict(self, pairs):
        texts = [f"premise: {p} hypothesis: {h}" for p, h in pairs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        results = [False] * len(texts)
        for start in range(0, len(order), self.batch_size):
            chunk = order[start:start + self.batch_size]
            enc = self.tokenizer(
                [texts[i] for i in chunk], return_tensors="pt", padding=True,
                truncation=True, max_length=self.max_length,
            ).to(self.device)
            with self.torch.inference_mode():
                out = self.model.generate(**enc, max_new_tokens=4, do_sample=False)
            decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True)
            for i, text in zip(chunk, decoded):
                results[i] = text.strip().startswith("1")
        return results


class ClassifierNLI:
    """Any sequence-classification NLI model (e.g. DeBERTa-v3-large MNLI variants)."""

    def __init__(self, cfg, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.name, self.batch_size, self.max_length = cfg["name"], cfg["batch_size"], cfg["max_length"]
        self.threshold = cfg.get("threshold", 0.5)
        self.device = (device or cfg.get("device", "cuda:0")) if torch.cuda.is_available() else "cpu"
        dtype = getattr(torch, cfg.get("dtype", "float32")) if self.device != "cpu" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["path"])
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg["path"], torch_dtype=dtype)
        self.model.to(self.device).eval()
        self.entail_idx = cfg.get("entailment_index")
        if self.entail_idx is None:
            labels = {int(i): str(label).lower() for i, label in self.model.config.id2label.items()}
            matches = [i for i, label in labels.items()
                       if label.startswith("entail") and "not" not in label]
            if len(matches) != 1:
                raise ValueError(
                    f"cannot find the entailment label of {cfg['path']} in id2label={labels}; "
                    "set nli.models[].entailment_index in the config"
                )
            self.entail_idx = matches[0]

    def predict(self, pairs):
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        results = [False] * len(pairs)
        for start in range(0, len(order), self.batch_size):
            chunk = order[start:start + self.batch_size]
            enc = self.tokenizer(
                [pairs[i][0] for i in chunk], [pairs[i][1] for i in chunk], return_tensors="pt",
                padding=True, truncation=True, max_length=self.max_length,
            ).to(self.device)
            with self.torch.inference_mode():
                probs = self.model(**enc).logits.float().softmax(dim=-1)[:, self.entail_idx]
            for i, prob in zip(chunk, probs.tolist()):
                results[i] = prob >= self.threshold
        return results


class MockNLI:
    """Lexical stand-in for local debugging: entailed iff the hypothesis's content
    words all occur in the premise. Not a real NLI model."""

    def __init__(self, cfg=None, device=None):
        self.name = (cfg or {}).get("name", "mock")
        self.batch_size = 64

    def predict(self, pairs):
        return [content_tokens(h) <= content_tokens(p) for p, h in pairs]


_MODEL_TYPES = {"t5_true": T5TrueNLI, "classifier": ClassifierNLI, "mock": MockNLI}


class _Batcher:
    """Batches the requests for one NLI model. `models` may hold several replicas of it
    (one per GPU): each replica gets its own worker, all fed from the same queue."""

    def __init__(self, models, max_wait, stats=None):
        self.models = list(models) if isinstance(models, (list, tuple)) else [models]
        self.model = self.models[0]
        self.stats = stats if stats is not None else {}
        self.stats[f"nli_replicas.{self.model.name}"] = len(self.models)
        self.max_wait = max_wait
        self.max_items = self.model.batch_size * 4
        self.queue = asyncio.Queue()
        self.pending = {}
        self.cache = OrderedDict()
        self.executors = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"nli-{m.name}-{i}")
                          for i, m in enumerate(self.models)]
        self.tasks = []

    async def submit(self, premise, hypothesis):
        key = hashlib.md5(f"{premise}\x00{hypothesis}".encode("utf-8")).digest()
        if key in self.cache:
            return self.cache[key]
        future = self.pending.get(key)
        if future is None:
            future = asyncio.get_running_loop().create_future()
            self.pending[key] = future
            self.queue.put_nowait((key, premise, hypothesis))
            if not self.tasks:
                self.tasks = [asyncio.create_task(self._worker(model, executor))
                              for model, executor in zip(self.models, self.executors)]
        return await asyncio.shield(future)

    def close(self):
        for task in self.tasks:
            task.cancel()
        for executor in self.executors:
            executor.shutdown(wait=False, cancel_futures=True)

    async def _worker(self, model, executor):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.queue.get()]
            deadline = loop.time() + self.max_wait
            while len(batch) < self.max_items:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), remaining))
                except asyncio.TimeoutError:
                    break
            pairs = [(premise, hypothesis) for _, premise, hypothesis in batch]
            started = time.monotonic()
            try:
                results = await loop.run_in_executor(executor, model.predict, pairs)
            except Exception as err:  # surface the failure to every waiting unit
                for key, _, _ in batch:
                    future = self.pending.pop(key)
                    if not future.done():
                        future.set_exception(err)
                continue
            for key, value in (("nli_seconds", time.monotonic() - started), ("nli_batches", 1),
                               ("nli_batch_pairs", len(batch))):
                name = f"{key}.{self.model.name}"
                self.stats[name] = self.stats.get(name, 0) + value
            for (key, _, _), result in zip(batch, results):
                self.cache[key] = bool(result)
                future = self.pending.pop(key)
                if not future.done():
                    future.set_result(bool(result))
            while len(self.cache) > _CACHE_SIZE:
                self.cache.popitem(last=False)


def _replica_devices(model_cfg, spec):
    """Devices for one model: several when it is marked `replicate` and `spec` asks for it."""
    if not model_cfg.get("replicate") or not spec:
        return [None]                       # the model's own `device`
    if spec == "all":
        import torch
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())] or [None]
    return list(spec)


class NLIService:
    def __init__(self, cfg, stats=None):
        self.stats = stats if stats is not None else {}
        backend = cfg.get("backend", "hf")
        if backend == "none":
            groups = []
        elif backend == "mock":
            groups = [[MockNLI()]]
        else:
            groups = []
            for model_cfg in cfg["models"]:
                replicas = []
                for device in _replica_devices(model_cfg, cfg.get("replica_devices")):
                    print(f"loading NLI model {model_cfg['name']} on "
                          f"{device or model_cfg.get('device', 'cuda:0')} ...", flush=True)
                    replicas.append(_MODEL_TYPES[model_cfg["type"]](model_cfg, device))
                groups.append(replicas)
        self.names = [replicas[0].name for replicas in groups]
        self._batchers = [_Batcher(replicas, cfg.get("max_wait_ms", 20) / 1000, self.stats)
                          for replicas in groups]

    async def entail(self, premise, hypothesis):
        """Verdict of every model, in config order: [bool, ...]."""
        self.stats["nli_pairs"] = self.stats.get("nli_pairs", 0) + 1
        return list(await asyncio.gather(*(b.submit(premise, hypothesis) for b in self._batchers)))

    def close(self):
        for batcher in self._batchers:
            batcher.close()
