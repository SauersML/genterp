"""Structured progress logging for long-running Genterp workflows."""

from __future__ import annotations

import faulthandler
import signal
import time
from dataclasses import dataclass, field


@dataclass
class ProgressLogger:
    """Print what a workflow did, with the seconds since the logger was made."""

    name: str
    total_units: int | None = None
    started_at: float = field(default_factory=time.monotonic)

    def log(self, action: str, detail: str = "") -> None:
        elapsed = time.monotonic() - self.started_at
        print(f"[{self.name} t+{elapsed:8.1f}s] {action}{' | ' if detail else ''}{detail}", flush=True)

    def start_unit(self, action: str, detail: str = "") -> None:
        self.log(f"START {action}", detail)

    def finish_unit(self, action: str, detail: str = "") -> None:
        self.log(f"DONE  {action}", detail)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def install_crash_diagnostics() -> None:
    """Print Python stacks on a native crash and before SIGTERM or SIGHUP ends the process."""
    faulthandler.enable()
    for sig in (signal.SIGTERM, signal.SIGHUP):
        faulthandler.register(sig, chain=True)
