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

    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.name, self.batch_size, self.max_length = cfg["name"], cfg["batch_size"], cfg["max_length"]
        self.device = cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu"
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

    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.name, self.batch_size, self.max_length = cfg["name"], cfg["batch_size"], cfg["max_length"]
        self.threshold = cfg.get("threshold", 0.5)
        self.device = cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu"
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

    def __init__(self, cfg=None):
        self.name = (cfg or {}).get("name", "mock")
        self.batch_size = 64

    def predict(self, pairs):
        return [content_tokens(h) <= content_tokens(p) for p, h in pairs]


_MODEL_TYPES = {"t5_true": T5TrueNLI, "classifier": ClassifierNLI, "mock": MockNLI}


class _Batcher:
    def __init__(self, model, max_wait, stats=None):
        self.model = model
        self.stats = stats if stats is not None else {}
        self.max_wait = max_wait
        self.max_items = model.batch_size * 4
        self.queue = asyncio.Queue()
        self.pending = {}
        self.cache = OrderedDict()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"nli-{model.name}")
        self.task = None

    async def submit(self, premise, hypothesis):
        key = hashlib.md5(f"{premise}\x00{hypothesis}".encode("utf-8")).digest()
        if key in self.cache:
            return self.cache[key]
        future = self.pending.get(key)
        if future is None:
            future = asyncio.get_running_loop().create_future()
            self.pending[key] = future
            self.queue.put_nowait((key, premise, hypothesis))
            if self.task is None:
                self.task = asyncio.create_task(self._worker())
        return await asyncio.shield(future)

    async def _worker(self):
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
                results = await loop.run_in_executor(self.executor, self.model.predict, pairs)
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


class NLIService:
    def __init__(self, cfg, stats=None):
        self.stats = stats if stats is not None else {}
        backend = cfg.get("backend", "hf")
        if backend == "none":
            models = []
        elif backend == "mock":
            models = [MockNLI()]
        else:
            models = [_MODEL_TYPES[m["type"]](m) for m in cfg["models"]]
        self.names = [m.name for m in models]
        self._batchers = [_Batcher(m, cfg.get("max_wait_ms", 20) / 1000, self.stats)
                          for m in models]

    async def entail(self, premise, hypothesis):
        """Verdict of every model, in config order: [bool, ...]."""
        self.stats["nli_pairs"] = self.stats.get("nli_pairs", 0) + 1
        return list(await asyncio.gather(*(b.submit(premise, hypothesis) for b in self._batchers)))

    def close(self):
        for batcher in self._batchers:
            if batcher.task:
                batcher.task.cancel()
            batcher.executor.shutdown(wait=False, cancel_futures=True)
