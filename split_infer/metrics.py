"""内存度量：精确的张量级字节核算 + psutil RSS 峰值采样，两者互相印证。"""

from __future__ import annotations

import threading
import time

import numpy as np
import psutil


def tensor_bytes(a: np.ndarray) -> int:
    return int(a.size) * a.dtype.itemsize


def params_bytes(params: dict[str, np.ndarray]) -> int:
    return sum(tensor_bytes(v) for v in params.values())


class MemorySampler:
    """后台轮询本进程 RSS，给出一段时间内的峰值/起止驻留内存。

    显式字节核算不受分配器缓存影响、可完全复现；RSS 采样反映真实驻留峰值，
    两者一起报告，避免只信其中一个。
    """

    def __init__(self, interval_sec: float = 0.002):
        self._proc = psutil.Process()
        self._interval = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak = 0
        self._start_rss = 0
        self._end_rss = 0

    def _run(self) -> None:
        peak = self._peak
        while not self._stop.is_set():
            rss = self._proc.memory_info().rss
            if rss > peak:
                peak = rss
            self._stop.wait(self._interval)
        self._peak = peak

    def __enter__(self) -> "MemorySampler":
        self._start_rss = self._proc.memory_info().rss
        self._peak = self._start_rss
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        assert self._thread is not None
        self._thread.join(timeout=1.0)
        self._end_rss = self._proc.memory_info().rss
        self._peak = max(self._peak, self._end_rss)

    @property
    def start_rss(self) -> int:
        return self._start_rss

    @property
    def peak_rss(self) -> int:
        return self._peak

    @property
    def end_rss(self) -> int:
        return self._end_rss

    @property
    def peak_delta(self) -> int:
        return self._peak - self._start_rss


class AccountedMemory:
    """按“边缘端 / 目标端”两侧，逐请求精确累加张量字节。"""

    def __init__(self) -> None:
        self.edge_bytes = 0
        self.target_bytes = 0
        self.edge_peak = 0
        self.target_peak = 0

    def edge_add(self, n: int) -> None:
        self.edge_bytes += n
        self.edge_peak = max(self.edge_peak, self.edge_bytes)

    def edge_free(self, n: int) -> None:
        self.edge_bytes -= n

    def target_add(self, n: int) -> None:
        self.target_bytes += n
        self.target_peak = max(self.target_peak, self.target_peak)

    def target_free(self, n: int) -> None:
        self.target_bytes -= n

    def snapshot(self) -> dict[str, int]:
        return {
            "edge_peak_accounted_bytes": self.edge_peak,
            "target_peak_accounted_bytes": self.target_peak,
            "edge_live_accounted_bytes": max(0, self.edge_bytes),
            "target_live_accounted_bytes": max(0, self.target_bytes),
        }


class Timer:
    """perf_counter 计时，返回秒。"""

    def __init__(self) -> None:
        self._t0 = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0
