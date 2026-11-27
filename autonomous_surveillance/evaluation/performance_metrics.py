"""Runtime / resource performance metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import psutil


@dataclass
class PerformanceTracker:
    frame_times: list[float] = field(default_factory=list)
    inference_ms: list[float] = field(default_factory=list)
    e2e_ms: list[float] = field(default_factory=list)
    cpu_samples: list[float] = field(default_factory=list)
    ram_samples_mb: list[float] = field(default_factory=list)
    gpu_util_samples: list[float] = field(default_factory=list)
    vram_samples_mb: list[float] = field(default_factory=list)
    _process: psutil.Process = field(default_factory=psutil.Process)
    _last_frame_t: float | None = None

    def mark_frame(self, inference_ms: float, e2e_ms: float) -> None:
        now = time.perf_counter()
        if self._last_frame_t is not None:
            self.frame_times.append(now - self._last_frame_t)
        self._last_frame_t = now
        self.inference_ms.append(inference_ms)
        self.e2e_ms.append(e2e_ms)
        self.cpu_samples.append(self._process.cpu_percent(interval=None))
        self.ram_samples_mb.append(self._process.memory_info().rss / (1024 * 1024))
        gpu_u, vram = _gpu_stats()
        if gpu_u is not None:
            self.gpu_util_samples.append(gpu_u)
        if vram is not None:
            self.vram_samples_mb.append(vram)

    @property
    def fps(self) -> float:
        if not self.frame_times:
            if self.e2e_ms:
                avg = sum(self.e2e_ms) / len(self.e2e_ms)
                return 1000.0 / avg if avg > 0 else 0.0
            return 0.0
        avg_dt = sum(self.frame_times) / len(self.frame_times)
        return 1.0 / avg_dt if avg_dt > 0 else 0.0

    def summary(self) -> dict:
        def avg(xs: list[float]) -> float:
            return round(sum(xs) / len(xs), 3) if xs else 0.0

        out = {
            "fps": round(self.fps, 3),
            "inference_latency_ms": avg(self.inference_ms),
            "end_to_end_latency_ms": avg(self.e2e_ms),
            "cpu_percent": avg(self.cpu_samples),
            "ram_mb": avg(self.ram_samples_mb),
            "frames_processed": len(self.e2e_ms),
        }
        if self.gpu_util_samples:
            out["gpu_util_percent"] = avg(self.gpu_util_samples)
        if self.vram_samples_mb:
            out["vram_mb"] = avg(self.vram_samples_mb)
        return out

    def reset(self) -> None:
        self.frame_times.clear()
        self.inference_ms.clear()
        self.e2e_ms.clear()
        self.cpu_samples.clear()
        self.ram_samples_mb.clear()
        self.gpu_util_samples.clear()
        self.vram_samples_mb.clear()
        self._last_frame_t = None


def _gpu_stats() -> tuple[float | None, float | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None
        # Utilisation is not always available via torch; report VRAM at least.
        vram = torch.cuda.memory_allocated() / (1024 * 1024)
        return None, float(vram)
    except Exception:
        return None, None
