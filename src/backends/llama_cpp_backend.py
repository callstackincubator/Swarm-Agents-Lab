"""llama-cpp-python backend.

Runs the model in-process via the llama_cpp.Llama wrapper. Streaming mode is
used so we can record the wall-clock arrival of the first token.
"""
from __future__ import annotations

import os
import time
from typing import Any, Optional

from .base import Backend, GenerationResult


class LlamaCppBackend(Backend):
    name = "llama_cpp"

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
        n_batch: int = 256,
        n_threads: int = 4,
        flash_attn: bool = True,
        verbose: bool = False,
        gpu_id: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.n_batch = n_batch
        self.n_threads = n_threads
        self.flash_attn = flash_attn
        self.verbose = verbose
        self.gpu_id = gpu_id
        self._llm = None  # type: ignore[assignment]

    def load(self) -> None:
        # Pin to a specific GPU before importing CUDA-aware code so the ctx is
        # built on the right device. The orchestrator should also set this in
        # the subprocess env, but we re-apply it here defensively.
        if self.gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)

        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "llama-cpp-python is not installed. Install with:\n"
                "  pip install llama-cpp-python "
                "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124"
            ) from e

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self._llm = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            n_batch=self.n_batch,
            n_threads=self.n_threads,
            flash_attn=self.flash_attn,
            verbose=self.verbose,
            logits_all=False,
        )

    def unload(self) -> None:
        self._llm = None

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> GenerationResult:
        if self._llm is None:
            return GenerationResult(
                text="", prompt_tokens=0, completion_tokens=0,
                first_token_latency_s=0.0, total_latency_s=0.0,
                tokens_per_second=0.0, error="model not loaded",
            )

        text_chunks = []
        first_token_t: Optional[float] = None
        completion_tokens = 0
        prompt_tokens = 0

        start = time.perf_counter()
        try:
            stream = self._llm.create_completion(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=True,
            )
            for chunk in stream:
                # llama-cpp-python streaming chunks look like OpenAI completions.
                choice = chunk.get("choices", [{}])[0]
                piece = choice.get("text", "")
                if piece:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    text_chunks.append(piece)
                    completion_tokens += 1
                # Final chunk often carries usage info.
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
        except Exception as e:
            end = time.perf_counter()
            return GenerationResult(
                text="".join(text_chunks),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                first_token_latency_s=(first_token_t or end) - start,
                total_latency_s=end - start,
                tokens_per_second=0.0,
                error=f"{type(e).__name__}: {e}",
            )

        end = time.perf_counter()
        first_token_latency = (first_token_t - start) if first_token_t else (end - start)
        gen_window = max(end - (first_token_t or start), 1e-6)
        tps = completion_tokens / gen_window if completion_tokens else 0.0

        # Best-effort prompt token count if usage didn't report it.
        if prompt_tokens == 0:
            try:
                prompt_tokens = len(self._llm.tokenize(prompt.encode("utf-8")))
            except Exception:
                prompt_tokens = 0

        return GenerationResult(
            text="".join(text_chunks),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            first_token_latency_s=first_token_latency,
            total_latency_s=end - start,
            tokens_per_second=tps,
        )

    def stats(self) -> dict:
        return {
            "model_path": self.model_path,
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "n_batch": self.n_batch,
            "gpu_id": self.gpu_id,
        }
