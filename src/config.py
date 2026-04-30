"""Config loading + override application.

The CLI accepts --override 'a.b.c=value' so users can sweep one knob without
editing YAML. Values are parsed as JSON if possible, else kept as strings.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in {p} must be a mapping")
    return data


def apply_overrides(cfg: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    """Apply --override 'a.b.c=value' style mutations."""
    for spec in overrides or []:
        if "=" not in spec:
            raise ValueError(f"Override must be 'key=value', got {spec!r}")
        path, raw = spec.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        keys = path.split(".")
        node = cfg
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
        node[keys[-1]] = value
    return cfg


@dataclass
class Thresholds:
    interactive_first_token_s: float = 2.0
    interactive_min_tps: float = 20.0
    usable_first_token_s: float = 5.0
    usable_min_tps: float = 10.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Thresholds":
        d = d or {}
        i = d.get("interactive", {}) or {}
        u = d.get("usable", {}) or {}
        return cls(
            interactive_first_token_s=float(i.get("max_first_token_latency_s", 2.0)),
            interactive_min_tps=float(i.get("min_tokens_per_second", 20.0)),
            usable_first_token_s=float(u.get("max_first_token_latency_s", 5.0)),
            usable_min_tps=float(u.get("min_tokens_per_second", 10.0)),
        )

    def classify(self, first_token_s: float, tps: float) -> str:
        """Return 'interactive' | 'usable' | 'background'."""
        if first_token_s <= self.interactive_first_token_s and tps >= self.interactive_min_tps:
            return "interactive"
        if first_token_s <= self.usable_first_token_s and tps >= self.usable_min_tps:
            return "usable"
        return "background"


@dataclass
class SwarmConfig:
    workers: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    prompts_per_worker: int = 5
    concurrent_requests_per_worker: int = 1
    warmup_prompts: int = 1
    worker_ready_timeout_s: float = 120.0
    request_timeout_s: float = 180.0


@dataclass
class GpuConfig:
    strategy: str = "auto"           # auto | round_robin | pin
    allow_multi_model_per_gpu: bool = True
    per_worker_vram_budget_mb: Optional[int] = None
    pin: List[int] = field(default_factory=list)


@dataclass
class BenchmarkConfig:
    backend: str
    model_path: Optional[str]
    model_name: Optional[str]
    prompt_file: str
    max_tokens: int
    temperature: float
    top_p: float
    swarm: SwarmConfig
    thresholds: Thresholds
    gpu: GpuConfig
    llama_cpp_opts: Dict[str, Any]
    ollama_opts: Dict[str, Any]
    results_dir: str
    reports_dir: str
    tag: Optional[str]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BenchmarkConfig":
        gen = d.get("generation", {}) or {}
        swarm = d.get("swarm", {}) or {}
        gpu = d.get("gpu", {}) or {}
        out = d.get("output", {}) or {}
        return cls(
            backend=str(d.get("backend", "llama_cpp")),
            model_path=d.get("model_path"),
            model_name=d.get("model_name"),
            prompt_file=str(d.get("prompt_file", "prompts/basic.txt")),
            max_tokens=int(gen.get("max_tokens", 128)),
            temperature=float(gen.get("temperature", 0.2)),
            top_p=float(gen.get("top_p", 0.9)),
            swarm=SwarmConfig(
                workers=list(swarm.get("workers", [1, 2, 4, 8, 16])),
                prompts_per_worker=int(swarm.get("prompts_per_worker", 5)),
                concurrent_requests_per_worker=int(swarm.get("concurrent_requests_per_worker", 1)),
                warmup_prompts=int(swarm.get("warmup_prompts", 1)),
                worker_ready_timeout_s=float(swarm.get("worker_ready_timeout_s", 120.0)),
                request_timeout_s=float(swarm.get("request_timeout_s", 180.0)),
            ),
            thresholds=Thresholds.from_dict(d.get("performance_thresholds", {}) or {}),
            gpu=GpuConfig(
                strategy=str(gpu.get("strategy", "auto")),
                allow_multi_model_per_gpu=bool(gpu.get("allow_multi_model_per_gpu", True)),
                per_worker_vram_budget_mb=gpu.get("per_worker_vram_budget_mb"),
                pin=list(gpu.get("pin", []) or []),
            ),
            llama_cpp_opts=dict(d.get("llama_cpp", {}) or {}),
            ollama_opts=dict(d.get("ollama", {}) or {}),
            results_dir=str(out.get("results_dir", "results")),
            reports_dir=str(out.get("reports_dir", "reports")),
            tag=out.get("tag"),
        )


def load_prompts(path: str | Path) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Prompt file not found: {p}")
    lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Prompt file {p} is empty")
    return lines
