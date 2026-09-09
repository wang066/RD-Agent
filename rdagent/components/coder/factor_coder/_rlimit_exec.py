"""RLIMIT_AS wrapper for executing LLM-generated factor code.

Usage:
    python _rlimit_exec.py factor.py [args...]      # like `python factor.py`
    python _rlimit_exec.py -c "print(1)"            # like `python -c`

Sets RLIMIT_AS (soft = hard) from CB_FACTOR_MEM_LIMIT_GB (default 6.0 GB,
<= 0 disables), then runs the target in-process via runpy. The memory cap
turns a runaway factor (full-panel pivot, per-group copies) into a Python
MemoryError whose traceback flows back through the existing error-feedback
channels, instead of an OOM that kills the shared WSL2 VM / worker container.

A wrapper script is used rather than subprocess ``preexec_fn`` because the
caller is a multi-threaded asyncio process where preexec_fn has a documented
fork-deadlock hazard. Trusted subprocesses (snapshot build, IC evaluation)
are intentionally NOT routed through this wrapper.

Importing this module is side-effect free (the run lives under __main__),
so the cb_factor runner imports it just to locate this file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MEM_LIMIT_ENV = "CB_FACTOR_MEM_LIMIT_GB"
DEFAULT_MEM_LIMIT_GB = 6.0


def apply_mem_limit() -> None:
    """Apply RLIMIT_AS in the current process; no-op outside POSIX or when disabled."""
    raw = os.environ.get(MEM_LIMIT_ENV, str(DEFAULT_MEM_LIMIT_GB))
    try:
        limit_gb = float(raw)
    except ValueError:
        print(f"[rlimit_exec] invalid {MEM_LIMIT_ENV}={raw!r}, using {DEFAULT_MEM_LIMIT_GB}", file=sys.stderr)
        limit_gb = DEFAULT_MEM_LIMIT_GB
    if limit_gb <= 0:
        print(f"[rlimit_exec] {MEM_LIMIT_ENV}<=0, running without memory limit", file=sys.stderr)
        return
    try:
        import resource
    except ImportError:
        print("[rlimit_exec] resource module unavailable (non-POSIX), running without memory limit", file=sys.stderr)
        return
    lim = int(limit_gb * 1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    print(f"[rlimit_exec] RLIMIT_AS={lim} bytes ({limit_gb:g} GB) - a MemoryError below means the factor "
          "construction exceeds the memory budget and must be restructured", file=sys.stderr)


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "-c":
        code, rest = sys.argv[2], sys.argv[3:]
        sys.argv = ["-c", *rest]
        apply_mem_limit()
        exec(compile(code, "<string>", "exec"), {"__name__": "__main__"})  # noqa: S102
        return
    if len(sys.argv) >= 2 and not sys.argv[1].startswith("-"):
        target = Path(sys.argv[1]).resolve()
        sys.path.insert(0, str(target.parent))
        sys.argv = [str(target), *sys.argv[2:]]
        import runpy

        apply_mem_limit()
        runpy.run_path(str(target), run_name="__main__")
        return
    print(__doc__)
    sys.exit(2)


if __name__ == "__main__":
    main()
