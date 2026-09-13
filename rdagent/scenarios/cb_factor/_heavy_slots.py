"""Cross-worker heavy-task admission leases and memory instrumentation.

2026-09-12 batch-1. The four cb_factor workers are separate containers, so
"at most two heavy tasks (snapshot build / factor execution / IC evaluation)
machine-wide" is a cross-container constraint: it is enforced with slot lock
files on the shared myAKShare bind mount, NOT with an in-process semaphore.

Lease protocol (lock-free for readers, one lock file per slot):
- acquire = ``os.open(path, O_CREAT | O_EXCL)`` — atomic on POSIX and Windows;
- the lock file embeds a random owner token; the holder rewrites it
  (write-temp + ``os.replace``) every ``heartbeat_s`` so the mtime stays
  fresh even on mounts where ``utime`` is unreliable — a missing heartbeat
  ages the mtime past ``ttl_s`` and any waiter may steal the slot (crashed
  container self-heals);
- release / heartbeat touch the file ONLY after re-reading it and matching
  the embedded token (2026-09-13 fix): previously a stale holder that woke
  up after its slot had been stolen would unconditionally unlink or
  overwrite the NEW holder's lock, re-opening the slot while the new holder
  was running (over-admission). The read-then-act check still has a tiny
  TOCTOU window by design — this is advisory cross-container locking, not a
  mutex; it closes the minutes-wide stale-release window.

Memory accounting per heavy task (``heavy_metrics.jsonl`` next to the slice
cache): process-tree RSS peak sampled from /proc (containers), cgroup memory
peak delta where available, slot wait time and duration. The eval RSS kill
line (``CB_FACTOR_EVAL_RSS_LIMIT_GB``) turns a ballooning trusted eval
subprocess into an engineering error instead of a cgroup OOM kill; it is NOT
a factor verdict.

All knobs default OFF (``heavy_slots = 0``); the four live workers keep their
current behavior until each flag is enabled per worker at rollout.
"""

from __future__ import annotations

import json
import os
import subprocess
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

_METRICS_LOG = "heavy_metrics.jsonl"

# in-process guard: one heavy task at a time per worker process (the runner is
# sequential today; this makes the invariant explicit for future concurrency)
_PROCESS_HEAVY_LOCK = threading.Lock()


def proc_tree_rss_bytes(pid: int) -> int | None:
    """Sum VmRSS over the process tree rooted at ``pid``; None off-Linux."""
    if os.name != "posix" or not os.path.isdir("/proc"):
        return None
    total = 0
    seen: set[int] = set()
    frontier = [pid]
    while frontier:
        p = frontier.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            with open(f"/proc/{p}/status", encoding="ascii", errors="replace") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) * 1024
                        break
            with open(f"/proc/{p}/children", encoding="ascii", errors="replace") as f:
                frontier.extend(int(x) for x in f.read().split())
        except (OSError, ValueError, IndexError):
            continue
    return total


def cgroup_memory_peak_bytes() -> int | None:
    """Current cgroup memory peak (v2 ``memory.peak``, v1 fallback); None if
    neither file exists (host / non-Linux)."""
    for path in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            with open(path, encoding="ascii", errors="replace") as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            continue
    return None


class HeavySlotLease:
    """One acquired heavy-task slot (or an acquisition attempt)."""

    def __init__(
        self,
        root: str,
        slots: int,
        ttl_s: float = 120.0,
        heartbeat_s: float = 20.0,
        poll_s: float = 2.0,
        holder: str | None = None,
        prefix: str = "slot",
    ) -> None:
        self.dir = Path(root)
        if prefix == "slot":
            self.dir = self.dir / "heavy_slots"
        else:
            self.dir = self.dir / "locks"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.slots = int(slots)
        self.prefix = prefix
        self.ttl_s = float(ttl_s)
        self.heartbeat_s = float(heartbeat_s)
        self.poll_s = float(poll_s)
        self.holder = holder or f"{socket.gethostname()}#{os.getpid()}"
        self._token = uuid.uuid4().hex
        self._path: Path | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _write_holder(self, path: Path) -> None:
        tmp = path.parent / f".tmp_{path.name}.{os.getpid()}"
        tmp.write_text(
            json.dumps(
                {
                    "holder": self.holder,
                    "pid": os.getpid(),
                    "token": self._token,
                    "ts": round(time.time(), 3),
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp, path)

    def _still_owner(self, path: Path) -> bool:
        """True only if the lock file still carries THIS lease's token."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(data, dict) and data.get("token") == self._token

    def _heartbeat_loop(self, path: Path) -> None:
        while not self._stop.wait(self.heartbeat_s):
            try:
                if not self._still_owner(path):
                    return  # slot stolen: never touch the new holder's file
                self._write_holder(path)
            except OSError:
                return  # slot stolen or mount gone; stop touching it

    def acquire(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + float(timeout_s)
        while True:
            for i in range(self.slots):
                path = self.dir / f"{self.prefix}_{i}.lock"
                try:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                    os.close(fd)
                except FileExistsError:
                    try:
                        age = time.time() - os.stat(path).st_mtime
                    except OSError:
                        continue  # released inside the race window; retry
                    if age > self.ttl_s:
                        try:
                            path.unlink()  # stale holder (crashed worker)
                        except OSError:
                            pass
                        continue
                    continue
                try:
                    self._write_holder(path)
                except OSError:
                    try:
                        path.unlink()
                    except OSError:
                        pass
                    continue
                self._path = path
                self._thread = threading.Thread(
                    target=self._heartbeat_loop, args=(path,), daemon=True,
                    name=f"heavy-slot-{i}",
                )
                self._thread.start()
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(self.poll_s)

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._path is not None:
            # ownership check: if this lease went stale and the slot was
            # stolen, the file on disk belongs to the new holder — unlinking
            # it would re-open the slot mid-task (over-admission)
            try:
                if self._still_owner(self._path):
                    self._path.unlink()
            except OSError:
                pass
            self._path = None


class HeavyTaskHandle:
    """What the caller sees inside the ``heavy_task`` context."""

    def __init__(self, lease: HeavySlotLease | None, wait_s: float) -> None:
        self.lease = lease
        self.wait_s = wait_s
        self.peak_rss_bytes: int | None = None
        self.cg_peak_start: int | None = cgroup_memory_peak_bytes() if lease else None

    @property
    def enabled(self) -> bool:
        return self.lease is not None


@contextmanager
def heavy_task(setting: Any, *, kind: str, label: str):
    """Admit one heavy task: per-process lock -> cross-container slot lease ->
    yield a handle; on exit release and append a metrics line.

    Yields ``None``-lease handle when ``setting.heavy_slots <= 0`` (default,
    live workers unchanged) — the context is then a no-op passthrough.
    """
    wait_s = 0.0
    lease: HeavySlotLease | None = None
    if getattr(setting, "heavy_slots", 0) and not _PROCESS_HEAVY_LOCK.acquire(blocking=False):
        raise RuntimeError(
            "HEAVY_SLOT: this process already holds a heavy task; refusing a "
            "second one (engineering limit, not a factor verdict)"
        )
    try:
        start = time.monotonic()
        if getattr(setting, "heavy_slots", 0):
            lease = HeavySlotLease(
                setting.shared_cache_root,
                slots=setting.heavy_slots,
                ttl_s=setting.heavy_slot_ttl_s,
                heartbeat_s=setting.heavy_slot_heartbeat_s,
                poll_s=setting.heavy_slot_poll_s,
            )
            if not lease.acquire(setting.heavy_slot_wait_timeout_s):
                raise RuntimeError(
                    f"HEAVY_SLOT: no slot free within {setting.heavy_slot_wait_timeout_s}s "
                    f"(kind={kind}); engineering limit, not a factor verdict"
                )
        wait_s = time.monotonic() - start
        handle = HeavyTaskHandle(lease, wait_s)
        start_run = time.monotonic()
        try:
            yield handle
        finally:
            dur_s = time.monotonic() - start_run
            if lease is not None:  # metrics only when slot admission is on
                cg_end = cgroup_memory_peak_bytes()
                cg_delta = (
                    max(0, cg_end - handle.cg_peak_start)
                    if cg_end is not None and handle.cg_peak_start is not None
                    else None
                )
                peak = handle.peak_rss_bytes
                _append_metrics(
                    Path(setting.shared_cache_root),
                    {
                        "ts": round(time.time(), 3),
                        "host": socket.gethostname(),
                        "kind": kind,
                        "label": label,
                        "wait_s": round(wait_s, 2),
                        "dur_s": round(dur_s, 2),
                        "peak_rss_gb": round(peak / 1024**3, 3) if peak else None,
                        "cg_peak_delta_gb": round(cg_delta / 1024**3, 3) if cg_delta else None,
                    },
                )
    finally:
        if lease is not None:
            lease.release()
        if getattr(setting, "heavy_slots", 0):
            _PROCESS_HEAVY_LOCK.release()


def _append_metrics(root: Path, record: dict) -> None:
    try:
        with (root / _METRICS_LOG).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass  # metrics must never break the mining loop


def run_with_watch(
    args: list[str],
    *,
    cwd: str | Path | None = None,
    timeout: float | None = None,
    rss_limit_gb: float = 0.0,
    poll_s: float = 2.0,
    on_result: Callable[[dict], None] | None = None,
) -> dict:
    """``subprocess.run`` replacement for heavy children: same captured
    output, plus an RSS watchdog. Returns
    ``{returncode, stdout, stderr, reason, peak_rss_bytes, cg_peak_delta_bytes,
    duration_s}`` where ``reason`` is ``None`` (exited on its own),
    ``"timeout"`` or ``"rss_kill"`` (both kill the whole process group).

    Kill decision (2026-09-13): the sampled process-tree RSS may miss a peak
    that fits between two ``poll_s`` samples, so when the cgroup exposes a
    monotonic ``memory.peak`` the delta since task start joins the decision
    (kill if EITHER the sampled tree RSS or the cgroup peak delta exceeds the
    limit). On shared-cgroup hosts that delta includes neighbours' memory —
    keep the limit loose enough or raise ``poll_s`` granularity accordingly.
    After a kill the child is reaped (``wait``) so ``returncode`` is a real
    value (typically -9) instead of None."""
    popen_kwargs: dict[str, Any] = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(cwd) if cwd else None,
        **popen_kwargs,
    )
    out_lines: list[str] = []
    err_lines: list[str] = []

    def _drain(pipe, sink: list[str]) -> None:
        try:
            for line in pipe:
                sink.append(line)
        finally:
            pipe.close()

    readers = [
        threading.Thread(target=_drain, args=(proc.stdout, out_lines), daemon=True),
        threading.Thread(target=_drain, args=(proc.stderr, err_lines), daemon=True),
    ]
    for t in readers:
        t.start()

    def _kill_tree() -> None:
        try:
            if os.name == "posix" and hasattr(os, "killpg"):
                import signal

                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except (OSError, ProcessLookupError):
            pass

    reason: str | None = None
    peak_rss: int | None = None
    limit_bytes = float(rss_limit_gb) * 1024**3 if rss_limit_gb and rss_limit_gb > 0 else 0.0
    cg_peak_start = cgroup_memory_peak_bytes()
    cg_peak_delta: int | None = None
    start = time.monotonic()
    while proc.poll() is None:
        rss = proc_tree_rss_bytes(proc.pid)
        if rss is not None:
            if peak_rss is None or rss > peak_rss:
                peak_rss = rss
        if limit_bytes:
            over_rss = rss is not None and rss > limit_bytes
            if not over_rss:
                cg_now = cgroup_memory_peak_bytes()
                if cg_now is not None and cg_peak_start is not None:
                    cg_peak_delta = max(cg_peak_delta or 0, cg_now - cg_peak_start)
                    over_rss = cg_peak_delta > limit_bytes
            if over_rss:
                reason = "rss_kill"
                _kill_tree()
                break
        if timeout is not None and time.monotonic() - start > timeout:
            reason = "timeout"
            _kill_tree()
            break
        time.sleep(max(0.2, poll_s))
    if reason is not None:
        # reap the killed child so returncode is meaningful, not None
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            _kill_tree()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
    else:
        cg_now = cgroup_memory_peak_bytes()
        if cg_now is not None and cg_peak_start is not None:
            cg_peak_delta = max(cg_peak_delta or 0, cg_now - cg_peak_start)
    duration_s = time.monotonic() - start
    for t in readers:
        t.join(timeout=10.0)
    result = {
        "returncode": proc.returncode,
        "stdout": "".join(out_lines),
        "stderr": "".join(err_lines),
        "reason": reason,
        "peak_rss_bytes": peak_rss,
        "cg_peak_delta_bytes": cg_peak_delta,
        "duration_s": duration_s,
    }
    if on_result is not None:
        try:
            on_result(result)
        except Exception:  # noqa: BLE001 - callback must not break the run
            pass
    return result
