from __future__ import annotations

import time
import logging
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameMetrics:
    frame_id: int
    latency_ms: float
    fps: float
    mode: str
    num_detections: int

    def __str__(self) -> str:
        return (
            f"[Frame {self.frame_id:06d}] "
            f"Mode={self.mode:<12s}  "
            f"Latency={self.latency_ms:6.1f}ms  "
            f"FPS={self.fps:5.1f}  "
            f"Dets={self.num_detections}"
        )


class CUDATimer:
    def __init__(self, device: str = "cuda:0") -> None:
        self.use_cuda = torch.cuda.is_available() and "cuda" in device
        self.elapsed_ms: float = 0.0

        if self.use_cuda:
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
        else:
            self._start_time: float = 0.0

    def __enter__(self) -> "CUDATimer":
        if self.use_cuda:
            self._start_event.record()
        else:
            self._start_time = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        if self.use_cuda:
            self._end_event.record()
            torch.cuda.synchronize()
            self.elapsed_ms = self._start_event.elapsed_time(self._end_event)
        else:
            self.elapsed_ms = (time.perf_counter() - self._start_time) * 1000.0


class MetricsTracker:
    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._buffer: Deque[FrameMetrics] = deque(maxlen=window_size)
        self._total_frames: int = 0

    def record(self, metrics: FrameMetrics) -> None:
        self._buffer.append(metrics)
        self._total_frames += 1

    @property
    def rolling_fps(self) -> float:
        if not self._buffer:
            return 0.0
        return sum(m.fps for m in self._buffer) / len(self._buffer)

    @property
    def rolling_latency_ms(self) -> float:
        if not self._buffer:
            return 0.0
        return sum(m.latency_ms for m in self._buffer) / len(self._buffer)

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def latest(self) -> Optional[FrameMetrics]:
        return self._buffer[-1] if self._buffer else None

    def report(self) -> str:
        if not self._buffer:
            return "No frames processed yet."

        latest = self._buffer[-1]
        mode_counts = {}
        for m in self._buffer:
            mode_counts[m.mode] = mode_counts.get(m.mode, 0) + 1

        mode_str = ", ".join(f"{k}: {v}" for k, v in mode_counts.items())

        lines = [
            "─" * 50,
            "  PERFORMANCE REPORT",
            "─" * 50,
            f"  Total Frames    : {self._total_frames}",
            f"  Rolling FPS     : {self.rolling_fps:.1f}",
            f"  Rolling Latency : {self.rolling_latency_ms:.1f} ms",
            f"  Window Modes    : {mode_str}",
            f"  Latest Frame    : {latest}",
            "─" * 50,
        ]
        return "\n".join(lines)
