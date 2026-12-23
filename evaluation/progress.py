"""Live progress reporting for long runs.

Two output modes, picked automatically:

  * **TTY** -- a single line redrawn in place with a bar, rate and ETA.
  * **Not a TTY** (`nohup`, a redirected log, a parallel worker) -- periodic
    newline-terminated lines instead.  Writing `\\r` into a log file produces an
    unreadable smear, and these runs are almost always backgrounded.

No dependency on tqdm: the package stays at numpy + torch + PyYAML.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from typing import Optional

BAR_FILLED = "█"
BAR_EMPTY = "░"


def _fmt_eta(seconds: float) -> str:
    if seconds != seconds or seconds < 0 or seconds > 86400 * 7:
        return "--"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class Progress:
    """One task's progress. Call `update(done, phase)`, then `finish(note)`."""

    def __init__(
        self,
        label: str,
        total: int,
        stream=None,
        min_interval: float = 0.25,
        log_interval: float = 15.0,
        enabled: bool = True,
        force_lines: bool = False,
    ):
        self.label = label
        self.total = max(1, int(total))
        self.stream = stream or sys.stdout
        self.enabled = enabled and not os.environ.get("MAGARL_NO_PROGRESS")
        # force_lines: several processes share this stream, so `\r` redraws would
        # overwrite each other.  Newline-terminated lines interleave safely.
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)()) and not force_lines
        self.min_interval = min_interval if self.tty else log_interval
        self.started = time.time()
        self._last = 0.0
        self._done = 0
        self._phase = ""
        self._printed = False

    # ------------------------------------------------------------------ draw
    def _bar(self, frac: float, width: int) -> str:
        filled = int(round(frac * width))
        return BAR_FILLED * filled + BAR_EMPTY * (width - filled)

    def _line(self) -> str:
        frac = min(1.0, self._done / self.total)
        elapsed = max(1e-6, time.time() - self.started)
        rate = self._done / elapsed
        eta = (self.total - self._done) / rate if rate > 0 else float("nan")
        phase = f" {self._phase}" if self._phase else ""
        head = f"{self.label}{phase}"
        tail = f"{frac * 100:5.1f}% {self._done}/{self.total} · {rate:,.0f}/s · ETA {_fmt_eta(eta)}"
        if not self.tty:
            return f"  {head} — {tail}"
        width = shutil.get_terminal_size((100, 24)).columns
        room = max(8, min(28, width - len(head) - len(tail) - 8))
        return f"  {head} {self._bar(frac, room)} {tail}"

    def update(self, done: int, phase: Optional[str] = None, force: bool = False) -> None:
        if not self.enabled:
            return
        self._done = int(done)
        # A phase change always prints, however brief: the point of this display
        # is to say *what* is happening, and a phase that never announces itself
        # looks identical to a stalled one.
        if phase is not None and phase != self._phase:
            self._phase = phase
            force = True
        elif phase is not None:
            self._phase = phase
        now = time.time()
        if not force and (now - self._last) < self.min_interval:
            return
        self._last = now
        line = self._line()
        if self.tty:
            self.stream.write("\r\033[K" + line)
        else:
            self.stream.write(line + "\n")
        self.stream.flush()
        self._printed = True

    def clear(self) -> None:
        """Erase the in-place line without printing a summary.

        Used when the caller prints its own completion row, so the bar does not
        duplicate it.
        """
        if self.enabled and self.tty and self._printed:
            self.stream.write("\r\033[K")
            self.stream.flush()
            self._printed = False

    def finish(self, note: str = "") -> None:
        if not self.enabled:
            return
        elapsed = time.time() - self.started
        msg = f"  {self.label} done in {_fmt_eta(elapsed)}"
        if note:
            msg += f" — {note}"
        if self.tty and self._printed:
            self.stream.write("\r\033[K")
        self.stream.write(msg + "\n")
        self.stream.flush()

    # convenience: a callback matching agent.learn(progress=...)
    def as_callback(self, phase: str = "training"):
        def cb(done: int, total: int, phase_override: Optional[str] = None) -> None:
            self.total = max(1, int(total))
            self.update(done, phase_override or phase)
        return cb
