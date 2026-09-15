"""Cross-run session resume for the cb_factor mining loop (2026-09-15).

The worker wrapper restarts ``loop.py`` after OOM kills / crash backoff.
Historically every restart began a fresh session (Loop 0, empty
``trace.hist``), discarding the hypothesis trajectory the proposer needs.
The framework already pickles the whole loop instance after every
successful step (``LoopBase.dump`` -> ``log/<ts>/__session__/<li>/<si>_<name>``);
this module turns that into a resume:

- ``find_latest_session`` scans this worker's own log tree (cwd-relative
  ``log/``; each worker container mounts its own log volume at the same
  path, so discovery is worker-local by construction) for the newest
  session pickle by mtime - i.e. "continue what was last running".
- ``sanitize_resumed_loop`` prunes per-loop step outputs that no step will
  read again (steps only consume the CURRENT loop's ``loop_prev_out``;
  ``withdraw_loop`` restores from session files, not memory). A resumed
  process therefore starts at fresh-run memory weight instead of carrying
  the full history that motivated the 2026-09-12 OOM fixes.
  ``trace.hist`` - the knowledge the proposer consumes - is kept intact.
- ``translate_loop_n`` converts the CLI's "run N more loops" into the
  framework's absolute loop budget: ``run()`` resets ``loop_idx`` to 0 and
  ``kickoff_loop`` consumes budget for every recorded loop it walks past,
  so the budget must be ``max_recorded_loop + 1 + N``. In-flight loops
  finish without consuming N.

Known limitation: if the newest pickle is truncated (killed mid-dump) the
load fails and the caller falls back to a fresh session - no worse than
the pre-resume behavior; delete the corrupt file or pass an explicit older
pickle path to recover the trace manually.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional

from rdagent.log import rdagent_logger as logger
from rdagent.log.timer import RD_Agent_TIMER_wrapper


def find_latest_session(root: str | Path = "log") -> Optional[Path]:
    """Return the newest session pickle under ``root`` (mtime order), or None.

    Layout on disk: ``<root>/<run_ts>/__session__/<loop_idx>/<step_idx>_<name>``.
    """
    root = Path(root)

    def _mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    try:
        candidates = [p for p in root.glob("*/__session__/*/*_*") if p.is_file()]
    except OSError:
        return None
    if not candidates:
        return None
    return max(candidates, key=_mtime)


def sanitize_resumed_loop(loop) -> int:
    """Prune dead per-loop step outputs; return how many loops were dropped.

    Only loops with unfinished steps (in-flight) can still be read by a step;
    completed loops' outputs are dead weight. The proposer's knowledge lives
    in ``loop.trace.hist`` and is deliberately untouched.
    """
    n_steps = len(loop.steps)
    inflight = sorted(li for li, si in loop.step_idx.items() if si < n_steps)
    kept = defaultdict(dict)
    for li in inflight:
        kept[li] = loop.loop_prev_out[li]
    dropped = len(loop.loop_prev_out) - len(inflight)
    loop.loop_prev_out = kept
    # A timer exhausted in the dumped run would terminate the resumed run at
    # the first exit-condition check; swap in the default (not-started)
    # timer so a new ``all_duration`` passed to run() still takes effect.
    if loop.timer.started:
        loop.timer = RD_Agent_TIMER_wrapper.timer
    if dropped:
        logger.info(f"Resume sanitize: dropped loop_prev_out of {dropped} finished loops, kept in-flight {inflight}")
    return dropped


def translate_loop_n(loop, extra: int) -> int:
    """Absolute loop budget so that exactly ``extra`` NEW loops are started.

    ``kickoff_loop`` walks loop indices 0..M-1 (all recorded loops, finished
    or in-flight) consuming one budget unit each before starting new loops,
    so the budget is (number of recorded loop indices) + extra.
    """
    n_recorded = max(loop.step_idx.keys(), default=-1) + 1
    return n_recorded + extra
