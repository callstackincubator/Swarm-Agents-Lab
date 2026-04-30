"""GPU discovery and live memory/utilization sampling.

Primary path: pynvml. Fallback: parse `nvidia-smi --query-gpu=...` output.
Sampling runs in a background thread so the orchestrator does not block on it.

Unified-memory boards (e.g. NVIDIA GB10 / DGX Spark): NVML and nvidia-smi
report VRAM as N/A because the GPU shares physical memory with the CPU. In
that case we mark the GPU as `unified_memory=True` and fall back to system
RAM (via psutil) as the practical "GPU memory" proxy.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:
    import pynvml  # type: ignore
    _HAS_NVML = True
except ImportError:
    _HAS_NVML = False

try:
    import psutil  # type: ignore
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


def _decode(x):
    return x.decode() if isinstance(x, bytes) else x


def _safe(fn, default=None):
    """Call NVML fn, swallow NotSupported / other errors, return default."""
    try:
        return fn()
    except Exception:
        return default


@dataclass
class GpuInfo:
    index: int
    name: str
    uuid: str
    total_mb: int                # 0 if unknown
    driver_version: str
    cuda_version: Optional[str] = None
    unified_memory: bool = False


@dataclass
class GpuSample:
    index: int
    used_mb: int
    free_mb: int
    util_gpu: int                # percent; 0 if unknown
    util_mem: int                # percent
    temperature_c: Optional[int] = None
    power_w: Optional[float] = None
    unified_memory: bool = False
    timestamp: float = field(default_factory=time.time)


def _system_ram_mb() -> tuple[int, int]:
    """Return (used_mb, free_mb) of system RAM via psutil, or (0, 0) if unavailable."""
    if not _HAS_PSUTIL:
        return 0, 0
    vm = psutil.virtual_memory()
    return int(vm.used // (1024 * 1024)), int(vm.available // (1024 * 1024))


def _system_ram_total_mb() -> int:
    if not _HAS_PSUTIL:
        return 0
    return int(psutil.virtual_memory().total // (1024 * 1024))


class GpuMonitor:
    """Discovers GPUs and provides snapshot + background polling."""

    def __init__(self) -> None:
        self._nvml_init = False
        if _HAS_NVML:
            try:
                pynvml.nvmlInit()
                self._nvml_init = True
            except Exception:
                self._nvml_init = False

    # ---------- discovery ----------

    def list_gpus(self) -> List[GpuInfo]:
        if self._nvml_init:
            try:
                return self._list_nvml()
            except Exception:
                pass
        return self._list_smi()

    def _list_nvml(self) -> List[GpuInfo]:
        gpus: List[GpuInfo] = []
        driver = _decode(_safe(pynvml.nvmlSystemGetDriverVersion, "unknown")) or "unknown"
        cuda_raw = _safe(pynvml.nvmlSystemGetCudaDriverVersion)
        cuda = f"{cuda_raw // 1000}.{(cuda_raw % 1000) // 10}" if cuda_raw else None

        count = pynvml.nvmlDeviceGetCount()
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = _decode(_safe(lambda h=h: pynvml.nvmlDeviceGetName(h), "unknown")) or "unknown"
            uuid = _decode(_safe(lambda h=h: pynvml.nvmlDeviceGetUUID(h), "unknown")) or "unknown"
            mem = _safe(lambda h=h: pynvml.nvmlDeviceGetMemoryInfo(h))
            if mem is None:
                # Try v2; if still nothing, treat as unified memory.
                mem = _safe(lambda h=h: pynvml.nvmlDeviceGetMemoryInfo_v2(h))
            if mem is None:
                gpus.append(GpuInfo(
                    index=i, name=name, uuid=uuid,
                    total_mb=_system_ram_total_mb(),
                    driver_version=driver, cuda_version=cuda,
                    unified_memory=True,
                ))
            else:
                gpus.append(GpuInfo(
                    index=i, name=name, uuid=uuid,
                    total_mb=int(mem.total // (1024 * 1024)),
                    driver_version=driver, cuda_version=cuda,
                ))
        return gpus

    def _list_smi(self) -> List[GpuInfo]:
        if not shutil.which("nvidia-smi"):
            return []
        try:
            out = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,name,uuid,memory.total,driver_version",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True,
            ).stdout
        except Exception:
            return []
        gpus: List[GpuInfo] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            try:
                total_mb = int(float(parts[3]))
                unified = False
            except ValueError:
                # "[N/A]" — unified memory device.
                total_mb = _system_ram_total_mb()
                unified = True
            gpus.append(GpuInfo(
                index=int(parts[0]), name=parts[1], uuid=parts[2],
                total_mb=total_mb, driver_version=parts[4],
                unified_memory=unified,
            ))
        return gpus

    # ---------- sampling ----------

    def sample(self, indices: Optional[List[int]] = None) -> List[GpuSample]:
        if self._nvml_init:
            try:
                return self._sample_nvml(indices)
            except Exception:
                pass
        return self._sample_smi(indices)

    def _sample_nvml(self, indices: Optional[List[int]]) -> List[GpuSample]:
        out: List[GpuSample] = []
        count = pynvml.nvmlDeviceGetCount()
        targets = indices if indices is not None else list(range(count))
        sys_used, sys_free = _system_ram_mb()
        for i in targets:
            if i >= count:
                continue
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = _safe(lambda h=h: pynvml.nvmlDeviceGetMemoryInfo(h))
            if mem is None:
                mem = _safe(lambda h=h: pynvml.nvmlDeviceGetMemoryInfo_v2(h))
            if mem is None:
                used_mb, free_mb = sys_used, sys_free
                unified = True
            else:
                used_mb = int(mem.used // (1024 * 1024))
                free_mb = int(mem.free // (1024 * 1024))
                unified = False

            util = _safe(lambda h=h: pynvml.nvmlDeviceGetUtilizationRates(h))
            util_gpu = int(util.gpu) if util else 0
            util_mem = int(util.memory) if util else 0
            temp = _safe(lambda h=h: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
            power_raw = _safe(lambda h=h: pynvml.nvmlDeviceGetPowerUsage(h))
            power = power_raw / 1000.0 if power_raw is not None else None

            out.append(GpuSample(
                index=i, used_mb=used_mb, free_mb=free_mb,
                util_gpu=util_gpu, util_mem=util_mem,
                temperature_c=int(temp) if temp is not None else None,
                power_w=power, unified_memory=unified,
            ))
        return out

    def _sample_smi(self, indices: Optional[List[int]]) -> List[GpuSample]:
        if not shutil.which("nvidia-smi"):
            return []
        try:
            out = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True,
            ).stdout
        except Exception:
            return []
        sys_used, sys_free = _system_ram_mb()
        samples: List[GpuSample] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            try:
                idx = int(parts[0])
            except ValueError:
                continue
            if indices is not None and idx not in indices:
                continue

            def num(s, default=0):
                if s in ("[N/A]", "N/A", ""):
                    return default
                try:
                    return float(s)
                except ValueError:
                    return default

            used_raw = parts[1]
            free_raw = parts[2]
            if used_raw in ("[N/A]", "N/A"):
                used_mb, free_mb = sys_used, sys_free
                unified = True
            else:
                used_mb = int(num(used_raw))
                free_mb = int(num(free_raw))
                unified = False
            samples.append(GpuSample(
                index=idx, used_mb=used_mb, free_mb=free_mb,
                util_gpu=int(num(parts[3])), util_mem=int(num(parts[4])),
                temperature_c=int(num(parts[5])) if parts[5] not in ("[N/A]", "N/A") else None,
                power_w=num(parts[6]) if parts[6] not in ("[N/A]", "N/A") else None,
                unified_memory=unified,
            ))
        return samples

    # ---------- background polling ----------

    def poll(self, interval_s: float = 0.5, indices: Optional[List[int]] = None) -> "PollHandle":
        return PollHandle(self, interval_s, indices)

    def shutdown(self) -> None:
        if self._nvml_init:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_init = False


class PollHandle:
    """Background sampler. Use `with monitor.poll() as h:` then read `h.peak()` after."""

    def __init__(self, monitor: GpuMonitor, interval_s: float, indices: Optional[List[int]]) -> None:
        self._monitor = monitor
        self._interval = interval_s
        self._indices = indices
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: List[GpuSample] = []
        self._lock = threading.Lock()

    def __enter__(self) -> "PollHandle":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                samples = self._monitor.sample(self._indices)
                with self._lock:
                    self._samples.extend(samples)
            except Exception:
                pass
            self._stop.wait(self._interval)

    def all_samples(self) -> List[GpuSample]:
        with self._lock:
            return list(self._samples)

    def peak(self) -> Dict[int, Dict[str, int]]:
        """Return {gpu_index: {peak_used_mb, min_free_mb, peak_util_gpu}}."""
        peaks: Dict[int, Dict[str, int]] = {}
        with self._lock:
            for s in self._samples:
                p = peaks.setdefault(
                    s.index,
                    {"peak_used_mb": 0, "min_free_mb": 10**9, "peak_util_gpu": 0,
                     "unified_memory": int(s.unified_memory)},
                )
                p["peak_used_mb"] = max(p["peak_used_mb"], s.used_mb)
                p["min_free_mb"] = min(p["min_free_mb"], s.free_mb)
                p["peak_util_gpu"] = max(p["peak_util_gpu"], s.util_gpu)
        return peaks


def print_gpus_table(gpus: List[GpuInfo], samples: List[GpuSample]) -> str:
    if not gpus:
        return "No NVIDIA GPUs detected (or pynvml/nvidia-smi unavailable)."
    sample_by_idx = {s.index: s for s in samples}
    lines = [
        f"{'idx':>3}  {'name':<28}  {'driver':<12}  {'cuda':<6}  "
        f"{'total_MB':>9}  {'used_MB':>8}  {'free_MB':>8}  {'util%':>5}  mem_kind"
    ]
    for g in gpus:
        s = sample_by_idx.get(g.index)
        used = f"{s.used_mb:>8}" if s else f"{'-':>8}"
        free = f"{s.free_mb:>8}" if s else f"{'-':>8}"
        util = f"{s.util_gpu:>5}" if s else f"{'-':>5}"
        kind = "unified*" if g.unified_memory else "discrete"
        lines.append(
            f"{g.index:>3}  {g.name[:28]:<28}  {g.driver_version[:12]:<12}  "
            f"{(g.cuda_version or '-'):<6}  {g.total_mb:>9}  {used}  {free}  {util}  {kind}"
        )
    if any(g.unified_memory for g in gpus):
        lines.append("")
        lines.append(
            "* unified-memory device: shown values reflect SYSTEM RAM (NVML reports VRAM as N/A)."
        )
    return "\n".join(lines)


def gpus_as_json(gpus: List[GpuInfo], samples: List[GpuSample]) -> str:
    sample_by_idx = {s.index: s for s in samples}
    payload = []
    for g in gpus:
        s = sample_by_idx.get(g.index)
        payload.append({
            "index": g.index,
            "name": g.name,
            "uuid": g.uuid,
            "driver_version": g.driver_version,
            "cuda_version": g.cuda_version,
            "total_mb": g.total_mb,
            "unified_memory": g.unified_memory,
            "used_mb": s.used_mb if s else None,
            "free_mb": s.free_mb if s else None,
            "util_gpu": s.util_gpu if s else None,
        })
    return json.dumps(payload, indent=2)
