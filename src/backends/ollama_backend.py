"""Ollama HTTP backend.

Talks to a running Ollama daemon over its REST API. Each worker can target the
same daemon (Ollama itself decides scheduling) or a per-worker daemon if the
user starts one. Token timings are taken from the streaming response.
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

import httpx

from .base import Backend, GenerationResult


class OllamaBackend(Backend):
    name = "ollama"

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://127.0.0.1:11434",
        keep_alive: str = "10m",
        request_timeout_s: float = 300.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self.request_timeout_s = request_timeout_s
        self._client: Optional[httpx.Client] = None

    def load(self) -> None:
        self._client = httpx.Client(base_url=self.base_url, timeout=self.request_timeout_s)
        # Force model into memory with an empty prompt so latency for the first
        # benchmark prompt isn't dominated by model load.
        try:
            r = self._client.post(
                "/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": "",
                    "keep_alive": self.keep_alive,
                    "stream": False,
                },
            )
            r.raise_for_status()
        except Exception as e:
            raise RuntimeError(
                f"Failed to warm Ollama model {self.model_name!r} at {self.base_url}: {e}"
            ) from e

    def unload(self) -> None:
        if self._client is not None:
            try:
                self._client.post(
                    "/api/generate",
                    json={"model": self.model_name, "keep_alive": 0, "prompt": ""},
                )
            except Exception:
                pass
            self._client.close()
            self._client = None

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> GenerationResult:
        if self._client is None:
            return GenerationResult(
                text="", prompt_tokens=0, completion_tokens=0,
                first_token_latency_s=0.0, total_latency_s=0.0,
                tokens_per_second=0.0, error="client not initialized",
            )

        body = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        }

        chunks = []
        first_token_t: Optional[float] = None
        prompt_tokens = 0
        completion_tokens = 0
        eval_count = 0
        eval_duration_ns = 0
        prompt_eval_duration_ns = 0
        start = time.perf_counter()
        try:
            with self._client.stream("POST", "/api/generate", json=body) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    piece = obj.get("response", "")
                    if piece:
                        if first_token_t is None:
                            first_token_t = time.perf_counter()
                        chunks.append(piece)
                    if obj.get("done"):
                        prompt_tokens = int(obj.get("prompt_eval_count", 0))
                        eval_count = int(obj.get("eval_count", 0))
                        eval_duration_ns = int(obj.get("eval_duration", 0))
                        prompt_eval_duration_ns = int(obj.get("prompt_eval_duration", 0))
                        completion_tokens = eval_count
        except Exception as e:
            end = time.perf_counter()
            return GenerationResult(
                text="".join(chunks),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                first_token_latency_s=(first_token_t or end) - start,
                total_latency_s=end - start,
                tokens_per_second=0.0,
                error=f"{type(e).__name__}: {e}",
            )

        end = time.perf_counter()
        first_token_latency = (first_token_t - start) if first_token_t else (end - start)
        # Prefer Ollama-reported eval_duration for tokens/sec (excludes prefill).
        if eval_count > 0 and eval_duration_ns > 0:
            tps = eval_count / (eval_duration_ns / 1e9)
        else:
            gen_window = max(end - (first_token_t or start), 1e-6)
            tps = completion_tokens / gen_window if completion_tokens else 0.0

        return GenerationResult(
            text="".join(chunks),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            first_token_latency_s=first_token_latency,
            total_latency_s=end - start,
            tokens_per_second=tps,
        )

    def stats(self) -> dict:
        return {
            "model_name": self.model_name,
            "base_url": self.base_url,
            "keep_alive": self.keep_alive,
        }
