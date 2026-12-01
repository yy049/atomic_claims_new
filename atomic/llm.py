"""Minimal OpenAI-compatible chat client for a local vLLM server.

Standard library only (urllib + a thread pool), so the same code runs on a
laptop without pip and on the cluster. Proxies are bypassed on purpose: HPC
login environments often export http_proxy, which breaks calls to localhost.
"""
import asyncio
import json
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class LLMError(RuntimeError):
    pass


class LLMUnprocessable(LLMError):
    """This request can never succeed (output hit max_tokens, or the server rejected it,
    e.g. prompt too long), so it must not be retried on resume."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def parse_json(text):
    """Parse a JSON object, tolerating code fences or stray text around it."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start:end + 1])
    raise json.JSONDecodeError("no JSON object found", text or "", 0)


class LLMClient:
    def __init__(self, cfg, stats=None):
        self.cfg = cfg
        self.url = cfg["base_url"].rstrip("/") + "/chat/completions"
        self.stats = stats if stats is not None else {}
        self._pool = ThreadPoolExecutor(max_workers=cfg["concurrency"], thread_name_prefix="llm")
        self._lock = threading.Lock()   # stats are updated from the worker threads
        self.aborted = False            # set by the pipeline: fail pending requests at once
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _payload(self, messages, schema, name, max_tokens, temperature, seed=None):
        payload = {
            "model": self.cfg["model"],
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or self.cfg["max_tokens"],
        }
        seed = self.cfg.get("seed") if seed is None else seed
        if seed is not None:
            payload["seed"] = seed
        mode = self.cfg.get("structured_mode", "json_schema")
        if mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": schema},
            }
        elif mode == "guided_json":
            payload["guided_json"] = schema
        return payload

    def _post(self, payload):
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.get('api_key', 'EMPTY')}",
        }
        retries = self.cfg["http_retries"]
        for attempt in range(retries + 1):
            if self.aborted:
                raise LLMError("run aborted")
            request = urllib.request.Request(self.url, data=body, headers=headers)
            try:
                with self._opener.open(request, timeout=self.cfg["timeout"]) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", "replace")[:500]
                if err.code in (400, 413, 422) and "response_format" in detail:
                    # the server does not take the structured output we ask for (12-01: vLLM 0.5.4 in the wrong
                    # environment): a setup error that fails every request, never a verdict on one item
                    raise LLMError(f"服务器不接受 response_format（结构化输出），多半是 vLLM 版本不对，第二阶段要在 "
                                   f"data-labeling 环境里跑。HTTP {err.code}: {detail}") from err
                if err.code in (400, 413, 422):
                    raise LLMUnprocessable("request_rejected", f"HTTP {err.code}: {detail}") from err
                if err.code not in (408, 429) and err.code < 500:
                    raise LLMError(f"HTTP {err.code}: {detail}") from err
                error = f"HTTP {err.code}: {detail}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
                error = repr(err)
            if attempt == retries:
                raise LLMError(f"request failed after {retries + 1} attempts: {error}")
            time.sleep(min(60, 2 ** attempt) + random.random())

    def _record(self, name, seconds, usage):
        with self._lock:
            for key, value in (("llm_seconds", seconds),
                               ("llm_prompt_tokens", usage.get("prompt_tokens") or 0),
                               ("llm_completion_tokens", usage.get("completion_tokens") or 0)):
                self.stats[f"{key}.{name}"] = self.stats.get(f"{key}.{name}", 0) + value

    def _chat_json(self, messages, schema, name, max_tokens, temperature, seed=None):
        error = None
        for attempt in range(self.cfg["parse_retries"] + 1):
            if attempt:  # a deterministic retry would fail the same way
                temperature = max(temperature, self.cfg["retry_temperature"])
            started = time.monotonic()
            data = self._post(self._payload(messages, schema, name, max_tokens, temperature, seed))
            self._record(name, time.monotonic() - started, data.get("usage") or {})
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                limit = max_tokens or self.cfg["max_tokens"]
                raise LLMUnprocessable("output_truncated", f"output longer than {limit} tokens")
            try:
                result = parse_json(choice["message"]["content"])
            except json.JSONDecodeError as err:
                error = f"invalid JSON: {err}"
                continue
            if isinstance(result, dict):
                return result
            error = "JSON output is not an object"
        raise LLMError(error)

    async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None, seed=None):
        """One chat completion constrained to `schema`; returns the parsed object. `seed`
        replaces llm.seed, for drawing several different answers to the same prompt."""
        if temperature is None:
            temperature = self.cfg["temperature"]
        self.stats[f"llm_calls.{name}"] = self.stats.get(f"llm_calls.{name}", 0) + 1
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._pool, self._chat_json, messages, schema, name, max_tokens, temperature, seed
        )
