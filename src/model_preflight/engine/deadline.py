"""One absolute wall-clock budget for bounded preflight."""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager


class PreflightTimeout(TimeoutError):
    """The shared preflight deadline expired, rather than a candidate failing."""


class Deadline:
    def __init__(self, seconds: float = 300.0) -> None:
        self.started = time.monotonic()
        self.limit = min(float(seconds), 300.0)
        self.stage = "submission_contract"
        self.armed = False

    def remaining(self) -> float:
        remaining = self.started + self.limit - time.monotonic()
        if remaining <= 0:
            raise PreflightTimeout(f"total preflight budget exhausted during {self.stage}")
        return remaining

    def shorten(self, seconds: float) -> None:
        self.limit = min(self.limit, float(seconds))
        if self.armed:
            signal.setitimer(signal.ITIMER_REAL, self.remaining())

    def evidence(self) -> dict[str, object]:
        return {"target_seconds": 300, "hard_limit_seconds": self.limit,
                "elapsed_seconds": time.monotonic() - self.started,
                "current_stage": self.stage, "queue_time_included": False,
                "cpu_resource_wait_included": True,
                "scope": "API entry through setup, analysis, workers and report construction"}

    @contextmanager
    def guard(self) -> Iterator[None]:
        # Threaded integrations supervise a fresh main-thread API process instead.
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("bounded preflight requires a supervised main-thread process")
        previous = signal.getsignal(signal.SIGALRM)
        previous_timer = signal.getitimer(signal.ITIMER_REAL)
        if previous_timer != (0.0, 0.0):
            raise RuntimeError("preflight deadline cannot replace an existing process alarm")

        def expire(_signal: int, _frame: object) -> None:
            raise PreflightTimeout(f"total preflight budget exhausted during {self.stage}")

        remaining = self.remaining()
        signal.signal(signal.SIGALRM, expire)
        try:
            self.armed = True
            signal.setitimer(signal.ITIMER_REAL, remaining)
            yield
        finally:
            self.armed = False
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
