"""Benchmark orchestrator.

Spawns N model_worker subprocesses, waits for each to report READY on stdout,
fires concurrent generate requests over HTTP via httpx.AsyncClient, and writes
JSON + CSV results. GPU memory is sampled in the background for the duration
of each swarm-size run so we can report peak VRAM.
"""
from __future__ import annotations

import asyncio
import csv
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import psutil

from .config import BenchmarkConfig, load_prompts
from .gpu_monitor import GpuMonitor


# ------------------------------------------------------------------ data types


@dataclass
class WorkerHandle:
    worker_id: str
    port: int
    pid: int
    gpu_id: Optional[int]
    proc: subprocess.Popen
    load_seconds: float = 0.0
    base_url: str = ""

    def alive(self) -> bool:
        return self.proc.poll() is None


@dataclass
class RequestRecord:
    worker_id: str
    prompt_idx: int
    ok: bool
    first_token_s: float
    total_s: float
    tokens_per_second: float
    completion_tokens: int
    prompt_tokens: int
    error: Optional[str] = None
    started_at: float = 0.0


@dataclass
class SwarmRunResult:
    n_workers: int
    started_at: str
    duration_s: float
    workers: List[Dict[str, Any]]
    requests: List[Dict[str, Any]]
    aggregate: Dict[str, Any]
    gpu_peaks: Dict[str, Any]
    cpu_peak_pct: float
    rss_peak_mb: int
    failures: int
    classification: str           # interactive | usable | background | failed


# ------------------------------------------------------------------ GPU policy


def assign_gpus(n_workers: int, n_gpus: int, cfg: BenchmarkConfig) -> List[Optional[int]]:
    """Decide which GPU each worker pins to. None means 'no pin' (visible to all)."""
    if n_gpus <= 0:
        return [None] * n_workers
    strategy = cfg.gpu.strategy
    if strategy == "pin" and cfg.gpu.pin:
        pin = cfg.gpu.pin
        return [pin[i % len(pin)] for i in range(n_workers)]
    if strategy in ("auto", "round_robin"):
        return [i % n_gpus for i in range(n_workers)]
    return [None] * n_workers


# ------------------------------------------------------------------ worker spawn


def _build_worker_cmd(
    cfg: BenchmarkConfig,
    worker_id: str,
    port: int,
    gpu_id: Optional[int],
) -> List[str]:
    cmd = [
        sys.executable, "-u", "-m", "src.model_worker",
        "--backend", cfg.backend,
        "--worker-id", worker_id,
        "--port", str(port),
    ]
    if gpu_id is not None:
        cmd.extend(["--gpu-id", str(gpu_id)])

    if cfg.backend == "llama_cpp":
        if not cfg.model_path:
            raise ValueError("config.model_path required for llama_cpp backend")
        opts = cfg.llama_cpp_opts
        cmd.extend([
            "--model-path", cfg.model_path,
            "--n-ctx", str(opts.get("n_ctx", 2048)),
            "--n-gpu-layers", str(opts.get("n_gpu_layers", -1)),
            "--n-batch", str(opts.get("n_batch", 256)),
            "--n-threads", str(opts.get("n_threads", 4)),
        ])
        if opts.get("flash_attn", True):
            cmd.append("--flash-attn")
        else:
            cmd.append("--no-flash-attn")
    elif cfg.backend == "ollama":
        if not cfg.model_name:
            raise ValueError("config.model_name required for ollama backend")
        opts = cfg.ollama_opts
        cmd.extend([
            "--model-name", cfg.model_name,
            "--ollama-base-url", str(opts.get("base_url", "http://127.0.0.1:11434")),
            "--keep-alive", str(opts.get("keep_alive", "10m")),
        ])
    else:
        raise ValueError(f"Unknown backend {cfg.backend!r}")
    return cmd


def _spawn_worker(
    cfg: BenchmarkConfig,
    worker_id: str,
    port: int,
    gpu_id: Optional[int],
) -> Tuple[subprocess.Popen, List[str]]:
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = _build_worker_cmd(cfg, worker_id, port, gpu_id)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    return proc, cmd


def _wait_ready(proc: subprocess.Popen, timeout_s: float) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Read worker stdout until we see a READY event or it dies."""
    deadline = time.monotonic() + timeout_s
    log_lines: List[str] = []
    while time.monotonic() < deadline:
        if proc.stdout is None:
            break
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.05)
            continue
        line = line.rstrip()
        log_lines.append(line)
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("event") == "ready":
            return obj, log_lines
        if obj.get("event") == "load_failed":
            return None, log_lines
    return None, log_lines


# ------------------------------------------------------------------ port pool


def _pick_free_ports(n: int, start: int = 18000) -> List[int]:
    import socket
    ports: List[int] = []
    p = start
    while len(ports) < n and p < 65535:
        try:
            s = socket.socket()
            s.bind(("127.0.0.1", p))
            s.close()
            ports.append(p)
        except OSError:
            pass
        p += 1
    if len(ports) < n:
        raise RuntimeError(f"Could not allocate {n} free TCP ports")
    return ports


# ------------------------------------------------------------------ orchestration


async def _drive_worker(
    client: httpx.AsyncClient,
    worker: WorkerHandle,
    prompts: List[str],
    cfg: BenchmarkConfig,
    record_sink: List[RequestRecord],
    sem: asyncio.Semaphore,
) -> None:
    # Warmup
    for _ in range(cfg.swarm.warmup_prompts):
        try:
            await client.post(
                f"{worker.base_url}/generate",
                json={
                    "prompt": prompts[0],
                    "max_tokens": min(16, cfg.max_tokens),
                    "temperature": cfg.temperature,
                    "top_p": cfg.top_p,
                },
                timeout=cfg.swarm.request_timeout_s,
            )
        except Exception:
            pass

    async def one(idx: int, prompt: str) -> None:
        async with sem:
            t = time.time()
            try:
                r = await client.post(
                    f"{worker.base_url}/generate",
                    json={
                        "prompt": prompt,
                        "max_tokens": cfg.max_tokens,
                        "temperature": cfg.temperature,
                        "top_p": cfg.top_p,
                    },
                    timeout=cfg.swarm.request_timeout_s,
                )
                if r.status_code != 200:
                    detail = r.json().get("detail", {}) if r.headers.get("content-type", "").startswith("application/json") else {}
                    record_sink.append(RequestRecord(
                        worker_id=worker.worker_id, prompt_idx=idx, ok=False,
                        first_token_s=detail.get("first_token_latency_s", 0.0),
                        total_s=detail.get("total_latency_s", 0.0),
                        tokens_per_second=0.0,
                        completion_tokens=detail.get("completion_tokens", 0),
                        prompt_tokens=detail.get("prompt_tokens", 0),
                        error=str(detail.get("error", f"http {r.status_code}")),
                        started_at=t,
                    ))
                    return
                data = r.json()
                record_sink.append(RequestRecord(
                    worker_id=worker.worker_id, prompt_idx=idx, ok=True,
                    first_token_s=float(data["first_token_latency_s"]),
                    total_s=float(data["total_latency_s"]),
                    tokens_per_second=float(data["tokens_per_second"]),
                    completion_tokens=int(data["completion_tokens"]),
                    prompt_tokens=int(data["prompt_tokens"]),
                    started_at=t,
                ))
            except Exception as e:
                record_sink.append(RequestRecord(
                    worker_id=worker.worker_id, prompt_idx=idx, ok=False,
                    first_token_s=0.0, total_s=0.0, tokens_per_second=0.0,
                    completion_tokens=0, prompt_tokens=0,
                    error=f"{type(e).__name__}: {e}",
                    started_at=t,
                ))

    tasks = []
    for i in range(cfg.swarm.prompts_per_worker):
        prompt = prompts[i % len(prompts)]
        tasks.append(asyncio.create_task(one(i, prompt)))
    await asyncio.gather(*tasks, return_exceptions=True)


async def run_swarm(
    cfg: BenchmarkConfig,
    n_workers: int,
    prompts: List[str],
    monitor: GpuMonitor,
) -> SwarmRunResult:
    started = dt.datetime.now(dt.timezone.utc)
    gpus = monitor.list_gpus()
    n_gpus = len(gpus)
    gpu_assignments = assign_gpus(n_workers, n_gpus, cfg)
    ports = _pick_free_ports(n_workers)

    workers: List[WorkerHandle] = []
    log_dir = Path(cfg.results_dir) / "_worker_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Spawn all workers and wait for ready in parallel
    spawn_records: List[Tuple[str, subprocess.Popen, int, Optional[int], List[str]]] = []
    for i in range(n_workers):
        wid = f"w{i:02d}"
        proc, cmd = _spawn_worker(cfg, wid, ports[i], gpu_assignments[i])
        spawn_records.append((wid, proc, ports[i], gpu_assignments[i], cmd))

    ready_results: List[Tuple[str, subprocess.Popen, int, Optional[int], Optional[Dict[str, Any]], List[str], List[str]]] = []
    loop = asyncio.get_event_loop()
    wait_tasks = []
    for wid, proc, port, gpu_id, cmd in spawn_records:
        wait_tasks.append(loop.run_in_executor(None, _wait_ready, proc, cfg.swarm.worker_ready_timeout_s))
    waited = await asyncio.gather(*wait_tasks)
    for (wid, proc, port, gpu_id, cmd), (ready, log_lines) in zip(spawn_records, waited):
        ready_results.append((wid, proc, port, gpu_id, ready, log_lines, cmd))

    failed_workers: List[Dict[str, Any]] = []
    for wid, proc, port, gpu_id, ready, log_lines, cmd in ready_results:
        log_path = log_dir / f"{wid}_n{n_workers}.log"
        log_path.write_text("\n".join(log_lines) + "\n")
        if not ready:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            failed_workers.append({
                "worker_id": wid, "gpu_id": gpu_id, "port": port,
                "reason": "did_not_become_ready",
                "log": str(log_path),
                "cmd": " ".join(shlex.quote(c) for c in cmd),
            })
            continue
        workers.append(WorkerHandle(
            worker_id=wid, port=port, pid=proc.pid, gpu_id=gpu_id, proc=proc,
            load_seconds=float(ready.get("load_seconds", 0.0)),
            base_url=f"http://127.0.0.1:{port}",
        ))

    # If no workers came up, bail.
    if not workers:
        return SwarmRunResult(
            n_workers=n_workers,
            started_at=started.isoformat(),
            duration_s=0.0,
            workers=[],
            requests=[],
            aggregate={"failed_workers": failed_workers},
            gpu_peaks={},
            cpu_peak_pct=0.0,
            rss_peak_mb=0,
            failures=n_workers,
            classification="failed",
        )

    # Drive load
    records: List[RequestRecord] = []
    sem = asyncio.Semaphore(cfg.swarm.concurrent_requests_per_worker)
    proc_handles = [psutil.Process(w.pid) for w in workers]

    cpu_peak = 0.0
    rss_peak_mb = 0
    t_start = time.perf_counter()

    async with httpx.AsyncClient() as client:
        with monitor.poll(interval_s=0.5) as gpu_poll:
            # Sample CPU/RSS periodically alongside the run.
            stop_proc_sampler = asyncio.Event()

            async def proc_sampler():
                nonlocal cpu_peak, rss_peak_mb
                # Prime CPU percent samplers (psutil needs an initial call).
                for ph in proc_handles:
                    try:
                        ph.cpu_percent(None)
                    except Exception:
                        pass
                while not stop_proc_sampler.is_set():
                    total_cpu = 0.0
                    total_rss = 0
                    for ph in proc_handles:
                        try:
                            total_cpu += ph.cpu_percent(None)
                            total_rss += ph.memory_info().rss
                        except Exception:
                            pass
                    cpu_peak = max(cpu_peak, total_cpu)
                    rss_peak_mb = max(rss_peak_mb, total_rss // (1024 * 1024))
                    try:
                        await asyncio.wait_for(stop_proc_sampler.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass

            sampler_task = asyncio.create_task(proc_sampler())

            try:
                worker_tasks = [
                    asyncio.create_task(_drive_worker(client, w, prompts, cfg, records, sem))
                    for w in workers
                ]
                await asyncio.gather(*worker_tasks)
            finally:
                stop_proc_sampler.set()
                await sampler_task

            gpu_peaks = gpu_poll.peak()

    duration_s = time.perf_counter() - t_start

    # Tear down workers
    for w in workers:
        try:
            httpx.post(f"{w.base_url}/shutdown", timeout=2.0)
        except Exception:
            pass
    for w in workers:
        try:
            w.proc.wait(timeout=10)
        except Exception:
            try:
                w.proc.kill()
            except Exception:
                pass

    # Aggregate
    ok = [r for r in records if r.ok]
    fail = [r for r in records if not r.ok]
    failures = len(fail) + len(failed_workers)
    if ok:
        first_tokens = sorted(r.first_token_s for r in ok)
        tps_vals = [r.tokens_per_second for r in ok]
        agg = {
            "n_requests": len(records),
            "n_ok": len(ok),
            "n_fail": len(fail),
            "first_token_s_p50": _pct(first_tokens, 50),
            "first_token_s_p95": _pct(first_tokens, 95),
            "first_token_s_max": max(first_tokens),
            "tps_avg": sum(tps_vals) / len(tps_vals),
            "tps_p50": _pct(sorted(tps_vals), 50),
            "tps_min": min(tps_vals),
            "completion_tokens_total": sum(r.completion_tokens for r in ok),
            "failed_workers": failed_workers,
        }
        cls = cfg.thresholds.classify(agg["first_token_s_p95"], agg["tps_p50"])
    else:
        agg = {
            "n_requests": len(records),
            "n_ok": 0,
            "n_fail": len(fail),
            "failed_workers": failed_workers,
        }
        cls = "failed"

    return SwarmRunResult(
        n_workers=n_workers,
        started_at=started.isoformat(),
        duration_s=duration_s,
        workers=[{
            "worker_id": w.worker_id, "pid": w.pid, "port": w.port,
            "gpu_id": w.gpu_id, "load_seconds": w.load_seconds,
        } for w in workers],
        requests=[asdict(r) for r in records],
        aggregate=agg,
        gpu_peaks={str(k): v for k, v in gpu_peaks.items()},
        cpu_peak_pct=cpu_peak,
        rss_peak_mb=int(rss_peak_mb),
        failures=failures,
        classification=cls,
    )


def _pct(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


# ------------------------------------------------------------------ persistence


def write_results(
    cfg: BenchmarkConfig,
    runs: List[SwarmRunResult],
    label: str,
) -> Tuple[Path, Path]:
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"_{cfg.tag}" if cfg.tag else ""
    base = f"{label}_{ts}{tag}"
    json_path = Path(cfg.results_dir) / f"{base}.json"
    csv_path = Path(cfg.results_dir) / f"{base}.csv"

    payload = {
        "label": label,
        "config": {
            "backend": cfg.backend,
            "model_path": cfg.model_path,
            "model_name": cfg.model_name,
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "swarm": cfg.swarm.__dict__,
            "thresholds": cfg.thresholds.__dict__,
            "gpu": cfg.gpu.__dict__,
            "llama_cpp": cfg.llama_cpp_opts,
            "ollama": cfg.ollama_opts,
        },
        "runs": [asdict(r) for r in runs],
    }
    json_path.write_text(json.dumps(payload, indent=2))

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "n_workers", "classification", "duration_s",
            "n_ok", "n_fail",
            "first_token_p50_s", "first_token_p95_s",
            "tps_p50", "tps_min", "tps_avg",
            "peak_vram_used_mb", "peak_util_gpu",
            "cpu_peak_pct", "rss_peak_mb", "failures",
        ])
        for r in runs:
            agg = r.aggregate
            peak_used = max((v["peak_used_mb"] for v in r.gpu_peaks.values()), default=0)
            peak_util = max((v["peak_util_gpu"] for v in r.gpu_peaks.values()), default=0)
            w.writerow([
                r.n_workers, r.classification, f"{r.duration_s:.2f}",
                agg.get("n_ok", 0), agg.get("n_fail", 0),
                f"{agg.get('first_token_s_p50', 0):.3f}",
                f"{agg.get('first_token_s_p95', 0):.3f}",
                f"{agg.get('tps_p50', 0):.2f}",
                f"{agg.get('tps_min', 0):.2f}",
                f"{agg.get('tps_avg', 0):.2f}",
                peak_used, peak_util,
                f"{r.cpu_peak_pct:.1f}", r.rss_peak_mb, r.failures,
            ])

    # Also maintain a "latest.json" symlink for convenience.
    latest = Path(cfg.results_dir) / "latest.json"
    try:
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(json_path.name)
    except Exception:
        pass

    return json_path, csv_path


# ------------------------------------------------------------------ entry points


async def run_benchmark(cfg: BenchmarkConfig) -> Tuple[Path, Path, List[SwarmRunResult]]:
    prompts = load_prompts(cfg.prompt_file)
    monitor = GpuMonitor()
    runs: List[SwarmRunResult] = []
    try:
        for n in cfg.swarm.workers:
            print(f"\n=== swarm size: {n} workers ===", flush=True)
            run = await run_swarm(cfg, n, prompts, monitor)
            runs.append(run)
            agg = run.aggregate
            if run.classification == "failed":
                print(f"  classification: FAILED  failures={run.failures}", flush=True)
                if agg.get("failed_workers"):
                    for fw in agg["failed_workers"][:3]:
                        print(f"  ! {fw['worker_id']}: {fw['reason']} (log: {fw['log']})", flush=True)
            else:
                print(
                    f"  classification: {run.classification}  "
                    f"first_token p95={agg.get('first_token_s_p95', 0):.2f}s  "
                    f"tps p50={agg.get('tps_p50', 0):.1f}  "
                    f"failures={run.failures}",
                    flush=True,
                )
    finally:
        monitor.shutdown()

    json_path, csv_path = write_results(cfg, runs, label="benchmark")
    return json_path, csv_path, runs
