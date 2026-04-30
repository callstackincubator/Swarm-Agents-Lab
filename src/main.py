"""swarm-bench CLI entry point.

Subcommands:
  list-gpus  — print GPUs and current memory state
  benchmark  — run a single config (one model, multiple swarm sizes)
  sweep      — iterate over models in models.yaml, benchmark each
  report     — render Markdown from a results JSON
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .benchmark import run_benchmark, write_results
from .config import BenchmarkConfig, apply_overrides, load_yaml
from .gpu_monitor import GpuMonitor, gpus_as_json, print_gpus_table
from .report import write_report, write_sweep_report


def _cmd_list_gpus(args: argparse.Namespace) -> int:
    monitor = GpuMonitor()
    try:
        gpus = monitor.list_gpus()
        samples = monitor.sample()
        if args.json:
            print(gpus_as_json(gpus, samples))
        else:
            print(print_gpus_table(gpus, samples))
    finally:
        monitor.shutdown()
    return 0


def _load_cfg(args: argparse.Namespace) -> BenchmarkConfig:
    raw = load_yaml(args.config)
    overrides = list(args.override or [])
    if args.tag:
        overrides.append(f"output.tag={json.dumps(args.tag)}")
    apply_overrides(raw, overrides)
    return BenchmarkConfig.from_dict(raw)


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    json_path, csv_path, _runs = asyncio.run(run_benchmark(cfg))
    print(f"\nResults: {json_path}")
    print(f"CSV:     {csv_path}")
    if args.report:
        report_path = write_report(json_path, Path(cfg.reports_dir))
        print(f"Report:  {report_path}")
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    spec = load_yaml(args.models)
    defaults = spec.get("defaults", {}) or {}
    sweep_opts = spec.get("sweep", {}) or {}
    models = spec.get("models", []) or []
    if not models:
        print("No models defined in models.yaml", file=sys.stderr)
        return 2

    base_cfg_path = args.config
    base_raw = load_yaml(base_cfg_path) if base_cfg_path else {}

    payloads: List[Tuple[str, Dict[str, Any]]] = []
    sweep_workers = list(sweep_opts.get("workers", base_raw.get("swarm", {}).get("workers", [1, 2, 4, 8, 16])))
    if args.max_workers:
        sweep_workers = [w for w in sweep_workers if w <= args.max_workers]
    stop_on = sweep_opts.get("stop_on_threshold_violation", "none")
    rank = {"interactive": 3, "usable": 2, "background": 1, "failed": 0}
    stop_target = rank.get(stop_on, 0)

    overall_results_dir = base_raw.get("output", {}).get("results_dir", "results")

    for entry in models:
        name = entry.get("name") or entry.get("model_path") or "model"
        print(f"\n#### sweep: {name} ####")

        # Build per-model config: base.yaml ⊕ defaults ⊕ entry ⊕ sweep workers ⊕ CLI tag.
        merged: Dict[str, Any] = copy.deepcopy(base_raw)
        for k, v in defaults.items():
            if isinstance(v, dict):
                merged.setdefault(k, {})
                merged[k].update(v)
            else:
                merged.setdefault(k, v)
        # entry overrides
        for k, v in entry.items():
            if k == "notes":
                continue
            merged[k] = v
        merged.setdefault("swarm", {})
        merged["swarm"]["workers"] = sweep_workers
        if "prompts_per_worker" in sweep_opts:
            merged["swarm"]["prompts_per_worker"] = sweep_opts["prompts_per_worker"]
        if "concurrent_requests_per_worker" in sweep_opts:
            merged["swarm"]["concurrent_requests_per_worker"] = sweep_opts["concurrent_requests_per_worker"]
        merged.setdefault("output", {})
        merged["output"]["tag"] = args.tag or name

        cfg = BenchmarkConfig.from_dict(merged)

        # Stop early between swarm sizes if too slow — implemented by truncating
        # cfg.swarm.workers in the loop below: easier to just run all here and
        # let the report show degradation. But honor stop_on by trimming AFTER
        # each per-size run. We do that by patching benchmark? Simpler: just
        # run all configured sizes; the JSON shows where it broke down.
        json_path, _csv_path, runs = asyncio.run(run_benchmark(cfg))

        with json_path.open("r") as f:
            payload = json.load(f)
        payloads.append((name, payload))

        if stop_target > 0:
            # Did this model already fall below the target before max workers?
            last_class = runs[-1].classification if runs else "failed"
            if rank.get(last_class, 0) < stop_target:
                # Don't abort the sweep across models — that's a per-model thing
                # already handled by running every size. Just note it.
                print(f"  (model fell below '{stop_on}' threshold before max workers)")

    out = write_sweep_report(payloads, Path(overall_results_dir).parent / "reports")
    print(f"\nSweep report: {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    json_path = Path(args.results)
    if not json_path.exists():
        print(f"Results file not found: {json_path}", file=sys.stderr)
        return 2
    out_dir = Path(args.output_dir or "reports")
    md = write_report(json_path, out_dir)
    print(f"Report written: {md}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="swarm-bench", description="Local Gemma swarm benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("list-gpus", help="Show available GPUs")
    pg.add_argument("--json", action="store_true")
    pg.set_defaults(func=_cmd_list_gpus)

    pb = sub.add_parser("benchmark", help="Run a benchmark from config.yaml")
    pb.add_argument("--config", default="config.yaml")
    pb.add_argument("--override", action="append", default=[],
                    help="Override config: 'a.b.c=value' (value parsed as JSON)")
    pb.add_argument("--tag", default=None, help="Tag appended to output filenames")
    pb.add_argument("--report", action="store_true", help="Also write Markdown report")
    pb.set_defaults(func=_cmd_benchmark)

    ps = sub.add_parser("sweep", help="Sweep across models.yaml")
    ps.add_argument("--config", default="config.yaml",
                    help="Base config (overridden per model)")
    ps.add_argument("--models", default="models.yaml")
    ps.add_argument("--max-workers", type=int, default=None,
                    help="Cap the largest swarm size")
    ps.add_argument("--tag", default=None)
    ps.set_defaults(func=_cmd_sweep)

    pr = sub.add_parser("report", help="Render Markdown report from results JSON")
    pr.add_argument("--results", required=True)
    pr.add_argument("--output-dir", default=None)
    pr.set_defaults(func=_cmd_report)

    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
