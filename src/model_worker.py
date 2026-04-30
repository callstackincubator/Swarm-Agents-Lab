"""Standalone model-worker subprocess.

Runs a single Backend in a single process and exposes it over HTTP. The
orchestrator spawns one of these per swarm slot. Crashes (OOM, segfault,
backend bug) are contained: the orchestrator just sees a dead worker.

Run directly:
    python -m src.model_worker \
        --backend llama_cpp \
        --model-path /models/gemma-3-270m.gguf \
        --port 8001 \
        --gpu-id 0
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Allow `python -m src.model_worker` and `python src/model_worker.py`
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.backends.base import Backend, get_backend  # type: ignore
else:
    from .backends.base import Backend, get_backend


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.2
    top_p: float = 0.9


def build_app(backend: Backend, worker_id: str) -> FastAPI:
    app = FastAPI(title=f"swarm-bench worker {worker_id}")
    state: Dict[str, Any] = {
        "started_at": time.time(),
        "request_count": 0,
        "error_count": 0,
    }

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "worker_id": worker_id,
            "backend": backend.name,
            "uptime_s": time.time() - state["started_at"],
            "requests": state["request_count"],
            "errors": state["error_count"],
        }

    @app.get("/stats")
    def stats() -> Dict[str, Any]:
        return {
            "worker_id": worker_id,
            "backend": backend.name,
            "backend_stats": backend.stats(),
            **state,
        }

    @app.post("/generate")
    def generate(req: GenerateRequest) -> Dict[str, Any]:
        state["request_count"] += 1
        result = backend.generate(
            prompt=req.prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
        )
        if result.error:
            state["error_count"] += 1
            raise HTTPException(status_code=500, detail=result.to_dict())
        return result.to_dict()

    @app.post("/shutdown")
    def shutdown() -> Dict[str, str]:
        # Trigger a graceful exit by sending SIGTERM to ourselves.
        os.kill(os.getpid(), signal.SIGTERM)
        return {"status": "shutting_down"}

    return app


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="swarm-bench model worker")
    p.add_argument("--backend", required=True, choices=["llama_cpp", "ollama"])
    p.add_argument("--worker-id", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--gpu-id", type=int, default=None)

    # llama_cpp options
    p.add_argument("--model-path")
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--n-gpu-layers", type=int, default=-1)
    p.add_argument("--n-batch", type=int, default=256)
    p.add_argument("--n-threads", type=int, default=4)
    p.add_argument("--flash-attn", action="store_true")
    p.add_argument("--no-flash-attn", dest="flash_attn", action="store_false")
    p.set_defaults(flash_attn=True)

    # ollama options
    p.add_argument("--model-name")
    p.add_argument("--ollama-base-url", default="http://127.0.0.1:11434")
    p.add_argument("--keep-alive", default="10m")

    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)

    if args.backend == "llama_cpp":
        if not args.model_path:
            print("ERROR: --model-path required for llama_cpp backend", file=sys.stderr)
            return 2
        backend = get_backend(
            "llama_cpp",
            model_path=args.model_path,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            n_batch=args.n_batch,
            n_threads=args.n_threads,
            flash_attn=args.flash_attn,
            verbose=False,
            gpu_id=args.gpu_id,
        )
    else:  # ollama
        if not args.model_name:
            print("ERROR: --model-name required for ollama backend", file=sys.stderr)
            return 2
        backend = get_backend(
            "ollama",
            model_name=args.model_name,
            base_url=args.ollama_base_url,
            keep_alive=args.keep_alive,
        )

    # Load the model BEFORE starting the HTTP server. The "READY" line on
    # stdout tells the orchestrator the worker is live (it polls /health too,
    # but the line is a faster, cheaper signal).
    t0 = time.perf_counter()
    try:
        backend.load()
    except Exception as e:
        msg = json.dumps({"event": "load_failed", "error": f"{type(e).__name__}: {e}"})
        print(msg, flush=True)
        return 1
    load_s = time.perf_counter() - t0
    print(
        json.dumps({
            "event": "ready",
            "worker_id": args.worker_id,
            "backend": args.backend,
            "load_seconds": load_s,
            "port": args.port,
            "pid": os.getpid(),
            "gpu_id": args.gpu_id,
        }),
        flush=True,
    )

    app = build_app(backend, args.worker_id)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    server = uvicorn.Server(config)

    def _handle_sig(_signum, _frame):
        server.should_exit = True
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        server.run()
    finally:
        try:
            backend.unload()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
