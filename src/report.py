"""Markdown report generator.

Reads a results JSON (one model, multiple swarm sizes) and produces a
Markdown summary highlighting the maximum swarm size that still meets each
threshold (interactive / usable).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _max_workers_meeting(
    runs: List[Dict[str, Any]],
    classification: str,
) -> Optional[int]:
    rank = {"interactive": 3, "usable": 2, "background": 1, "failed": 0}
    target = rank[classification]
    best: Optional[int] = None
    for r in runs:
        if rank.get(r.get("classification", "failed"), 0) >= target:
            n = int(r["n_workers"])
            if best is None or n > best:
                best = n
    return best


def _load(json_path: Path) -> Dict[str, Any]:
    with json_path.open("r") as f:
        return json.load(f)


def _row(run: Dict[str, Any]) -> str:
    agg = run.get("aggregate", {})
    peaks = run.get("gpu_peaks", {}) or {}
    peak_used = max((v["peak_used_mb"] for v in peaks.values()), default=0)
    peak_util = max((v["peak_util_gpu"] for v in peaks.values()), default=0)
    return (
        f"| {run['n_workers']} | {run.get('classification', 'failed')} | "
        f"{agg.get('first_token_s_p50', 0):.2f} | "
        f"{agg.get('first_token_s_p95', 0):.2f} | "
        f"{agg.get('tps_p50', 0):.1f} | "
        f"{agg.get('tps_min', 0):.1f} | "
        f"{peak_used} | {peak_util}% | "
        f"{run.get('cpu_peak_pct', 0):.0f}% | "
        f"{run.get('rss_peak_mb', 0)} | "
        f"{run.get('failures', 0)} |"
    )


def render_report(payload: Dict[str, Any]) -> str:
    cfg = payload.get("config", {})
    runs = payload.get("runs", [])
    label = payload.get("label", "benchmark")

    lines: List[str] = []
    lines.append(f"# swarm-bench report: {label}")
    lines.append("")
    lines.append(f"_Generated: {dt.datetime.now().isoformat(timespec='seconds')}_")
    lines.append("")

    # ---- Headline
    interactive_max = _max_workers_meeting(runs, "interactive")
    usable_max = _max_workers_meeting(runs, "usable")
    background_max = _max_workers_meeting(runs, "background")

    lines.append("## Headline")
    lines.append("")
    lines.append(f"- **Interactive ceiling**: {interactive_max if interactive_max else 'none'} concurrent workers")
    lines.append(f"- **Usable ceiling**: {usable_max if usable_max else 'none'} concurrent workers")
    lines.append(f"- **Stable-but-slow ceiling**: {background_max if background_max else 'none'} concurrent workers")
    lines.append("")

    # ---- Config
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- Backend: `{cfg.get('backend')}`")
    if cfg.get("model_path"):
        lines.append(f"- Model path: `{cfg['model_path']}`")
    if cfg.get("model_name"):
        lines.append(f"- Model name: `{cfg['model_name']}`")
    gen = {k: cfg.get(k) for k in ("max_tokens", "temperature", "top_p")}
    lines.append(f"- Generation: `{gen}`")
    th = cfg.get("thresholds", {})
    lines.append(
        f"- Thresholds: interactive=(first_token≤{th.get('interactive_first_token_s')}s, "
        f"tps≥{th.get('interactive_min_tps')}); "
        f"usable=(first_token≤{th.get('usable_first_token_s')}s, "
        f"tps≥{th.get('usable_min_tps')})"
    )
    swarm = cfg.get("swarm", {})
    lines.append(
        f"- Swarm sizes tested: {swarm.get('workers')}; "
        f"prompts/worker={swarm.get('prompts_per_worker')}; "
        f"concurrent/worker={swarm.get('concurrent_requests_per_worker')}"
    )
    lines.append("")

    # ---- Results table
    lines.append("## Results")
    lines.append("")
    lines.append(
        "| workers | class | ft p50 (s) | ft p95 (s) | tps p50 | tps min | "
        "peak VRAM (MB) | peak util | cpu peak | rss peak (MB) | failures |"
    )
    lines.append(
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for r in runs:
        lines.append(_row(r))
    lines.append("")

    # ---- Per-run notes for failures
    failure_runs = [r for r in runs if r.get("failures", 0) > 0 or r.get("classification") == "failed"]
    if failure_runs:
        lines.append("## Failures")
        lines.append("")
        for r in failure_runs:
            agg = r.get("aggregate", {})
            fws = agg.get("failed_workers", [])
            lines.append(f"### {r['n_workers']} workers — {r['failures']} failure(s)")
            if fws:
                for fw in fws:
                    lines.append(f"- `{fw.get('worker_id')}` on gpu={fw.get('gpu_id')}: "
                                 f"{fw.get('reason')} (log: `{fw.get('log')}`)")
            req_fail = [req for req in r.get("requests", []) if not req.get("ok")]
            if req_fail:
                seen_errors = {}
                for req in req_fail:
                    err = (req.get("error") or "")[:120]
                    seen_errors[err] = seen_errors.get(err, 0) + 1
                lines.append("")
                lines.append("Distinct request errors:")
                for err, count in sorted(seen_errors.items(), key=lambda x: -x[1]):
                    lines.append(f"- `{err}` ×{count}")
            lines.append("")

    # ---- Notes
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- `ft p50`/`ft p95` are first-token latency percentiles; `tps` is "
        "tokens/sec measured per request, then aggregated across workers."
    )
    lines.append(
        "- Classification is decided by `first_token_s_p95` and `tps_p50` against "
        "the configured thresholds."
    )
    lines.append(
        "- `peak VRAM` reflects the busiest GPU in the run, not the sum across GPUs."
    )
    lines.append(
        "- On unified-memory boards (e.g. DGX Spark / GB10), pynvml's reported "
        "`memory.used` includes both model weights and pinned host memory — "
        "compare against system RSS for a fuller picture."
    )

    return "\n".join(lines) + "\n"


def write_report(json_path: Path, reports_dir: Path) -> Path:
    payload = _load(json_path)
    reports_dir.mkdir(parents=True, exist_ok=True)
    md = render_report(payload)
    out = reports_dir / (json_path.stem + ".md")
    out.write_text(md)
    return out


def render_sweep_report(payloads: List[Tuple[str, Dict[str, Any]]]) -> str:
    """Multi-model sweep report. Each payload is (model_name, results_dict)."""
    lines: List[str] = []
    lines.append("# swarm-bench sweep report")
    lines.append("")
    lines.append(f"_Generated: {dt.datetime.now().isoformat(timespec='seconds')}_")
    lines.append("")
    lines.append("## Density summary")
    lines.append("")
    lines.append("| model | interactive max | usable max | stable max |")
    lines.append("|---|---:|---:|---:|")
    for name, payload in payloads:
        runs = payload.get("runs", [])
        i = _max_workers_meeting(runs, "interactive")
        u = _max_workers_meeting(runs, "usable")
        b = _max_workers_meeting(runs, "background")
        lines.append(f"| {name} | {i or '—'} | {u or '—'} | {b or '—'} |")
    lines.append("")

    for name, payload in payloads:
        lines.append(f"## {name}")
        lines.append("")
        lines.append(render_report(payload))
        lines.append("")
    return "\n".join(lines)


def write_sweep_report(payloads: List[Tuple[str, Dict[str, Any]]], reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = reports_dir / f"sweep_{ts}.md"
    out.write_text(render_sweep_report(payloads))
    return out
