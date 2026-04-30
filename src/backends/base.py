"""Abstract backend interface.

A backend owns a single in-memory model. It is loaded once per worker process
and kept resident for the lifetime of the worker. `generate()` is synchronous
and returns precise timing for first-token and total latency.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    first_token_latency_s: float
    total_latency_s: float
    tokens_per_second: float           # completion_tokens / (total - first_token)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Backend(ABC):
    """Stateful model wrapper. Subclasses must be safe to use from a single thread."""

    name: str = "base"

    def __init__(self, **kwargs: Any) -> None:
        self.config: Dict[str, Any] = dict(kwargs)

    @abstractmethod
    def load(self) -> None:
        """Load the model. Raises on failure."""

    @abstractmethod
    def unload(self) -> None:
        """Free model resources."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> GenerationResult:
        """Generate a completion and return timing data."""

    def stats(self) -> Dict[str, Any]:
        """Optional backend-specific stats (e.g. resident set)."""
        return {}


def get_backend(backend_name: str, **kwargs: Any) -> Backend:
    """Factory. Imported lazily so optional deps don't break the CLI."""
    name = backend_name.lower().strip()
    if name in ("llama_cpp", "llamacpp", "llama-cpp"):
        from .llama_cpp_backend import LlamaCppBackend
        return LlamaCppBackend(**kwargs)
    if name == "ollama":
        from .ollama_backend import OllamaBackend
        return OllamaBackend(**kwargs)
    raise ValueError(f"Unknown backend: {backend_name!r}")
