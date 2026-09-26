"""CLI entry for the myAKShare convertible-bond factor evolution loop."""

import asyncio
import os
from pathlib import Path
from typing import Any, Optional

import fire

from rdagent.components.workflow.conf import BasePropSetting
from rdagent.components.workflow.rd_loop import RDLoop
from rdagent.core.exception import CoderError, FactorEmptyError
from rdagent.log import rdagent_logger as logger


class CB_PROP_SETTING(BasePropSetting):
    scen: str = "rdagent.scenarios.cb_factor.scen.CBFactorScenario"
    hypothesis_gen: str = "rdagent.scenarios.cb_factor.proposal.CBFactorHypothesisGen"
    hypothesis2experiment: str = "rdagent.scenarios.cb_factor.proposal.CBFactorHypothesis2Experiment"
    coder: str = "rdagent.scenarios.cb_factor.coder.CBFactorCoSTEER"
    runner: str = "rdagent.scenarios.cb_factor.runner.CBFactorRunner"
    summarizer: str = "rdagent.scenarios.cb_factor.runner.CBFactorExperiment2Feedback"


class CBFactorRDLoop(RDLoop):
    # A failed coding round (e.g. all implementations rejected) should surface
    # as negative feedback for the next hypothesis instead of killing the run.
    skip_loop_error = (FactorEmptyError, CoderError)
    skip_loop_error_stepname = "feedback"


def _start_stall_watchdog() -> None:
    """Kill-and-dump watchdog for silent CPU stalls (2026-09-13 rollout incident).

    Once, a live worker sat 40+ min at ~37% CPU with zero log output and zero
    proxy requests right after a hypothesis LLM response — unreproducible
    offline (the fake-LLM full loop runs clean). Instead of hanging forever,
    this daemon watches the loop's OWN log size; after ``threshold_s`` of no
    growth it dumps every thread's stack (faulthandler) to the shared cache
    root (host-visible) and to stderr, then exits 70 so the bash wrapper's
    backoff restarts the loop. Threshold is set above the longest legitimate
    quiet phase observed (a ~23 min single LLM call); disable with
    CB_FACTOR_STALL_WATCHDOG=0.
    """
    import faulthandler
    import threading
    import time

    if os.environ.get("CB_FACTOR_STALL_WATCHDOG", "1") != "1":
        return

    from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING

    interval_s = 300.0
    threshold = int(os.environ.get("CB_FACTOR_STALL_WATCHDOG_S", "2700"))
    log_path = Path(
        CB_FACTOR_SETTING.shared_cache_root
    ) / f"stall_watchdog_{os.environ.get('HOSTNAME', 'host')}.log"

    def _run() -> None:
        import sys

        started = time.time()
        stale = 0
        while True:
            time.sleep(interval_s)
            newest = 0.0
            try:
                for p in Path("log").rglob("*"):
                    try:
                        m = p.stat().st_mtime
                    except OSError:
                        continue
                    if m > newest:
                        newest = m
            except OSError:
                newest = 0.0
            now = time.time()
            # no log artifacts yet: judge freshness from watchdog start time
            # (covers a first-round stall before any trace pickle exists)
            fresh = (now - newest) < threshold if newest else (now - started) < threshold
            if fresh:
                stale = 0
                continue
            stale += 1
            if stale < 2:
                continue
            msg = (
                f"\n=== STALL WATCHDOG {time.strftime('%F %T')}: no log "
                f"heartbeat for >{threshold}s; dumping all thread stacks ===\n"
            )
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(msg)
                    faulthandler.dump_traceback(file=f)
                    f.write("=== watchdog: exiting 70 for wrapper restart ===\n")
            except OSError:
                pass
            print(msg, file=sys.stderr, flush=True)
            faulthandler.dump_traceback()  # also into the worker log
            os._exit(70)

    t = threading.Thread(target=_run, daemon=True, name="stall-watchdog")
    t.start()


def main(
    path: Optional[str] = None,
    step_n: Optional[int] = None,
    loop_n: Optional[int] = None,
    all_duration: str | None = None,
    checkout: bool = True,
    checkout_path: Optional[str] = None,
    report_context_path: Optional[str] = None,
    myakshare_path: Optional[str] = None,
    data_snapshot_path: Optional[str] = None,
    factor_warehouse_path: Optional[str] = None,
    factor_output_path: Optional[str] = None,
    resume: Optional[str] = None,
    **kwargs,
):
    """
    Auto R&D evolving loop for myAKShare convertible-bond factors.

    Continue a previous session:
    .. code-block:: python
        dotenv run -- python rdagent/scenarios/cb_factor/loop.py $LOG_PATH/__session__/1/0_propose --step_n 1

    Resume the newest session of THIS worker's log volume and run N MORE
    loops (loop numbering continues, trace.hist is preserved, a failed load
    falls back to a fresh session):
    .. code-block:: python
        dotenv run -- python rdagent/scenarios/cb_factor/loop.py --loop_n 20 --resume latest

    With ``path`` or ``resume``, ``loop_n`` counts NEW loops: in-flight
    loops from the resumed session finish without consuming the budget.
    """
    config_overrides = {
        "CB_FACTOR_REPORT_CONTEXT_PATH": report_context_path,
        "CB_FACTOR_MYAKSHARE_PATH": myakshare_path,
        "CB_FACTOR_DATA_SNAPSHOT_PATH": data_snapshot_path,
        "CB_FACTOR_FACTOR_WAREHOUSE_PATH": factor_warehouse_path,
        "CB_FACTOR_FACTOR_OUTPUT_PATH": factor_output_path,
        # CoSTEER executes the generated factor.py directly and reads this
        # framework-level variable from its fixed __main__ contract.
        "CB_SNAPSHOT_PATH": data_snapshot_path,
    }
    for env_name, value in config_overrides.items():
        if value is not None:
            os.environ[env_name] = value

    if checkout_path is not None:
        checkout = Path(checkout_path)

    _start_stall_watchdog()

    from rdagent.scenarios.cb_factor import _resume

    extra_loops = loop_n
    target: Optional[str] = None
    if path is not None:
        target = path
    elif resume == "latest":
        found = _resume.find_latest_session()
        if found is None:
            logger.info("Resume requested but no previous session found under log/; starting fresh.")
        else:
            target = str(found)
    elif resume:
        target = resume

    loop: CBFactorRDLoop | None = None
    if target is not None:
        try:
            loop = CBFactorRDLoop.load(target, checkout=checkout)
            _resume.sanitize_resumed_loop(loop)
            n_recorded = max(loop.step_idx.keys(), default=-1) + 1
            logger.info(
                f"Resumed session from {target}: {n_recorded} loops recorded, "
                f"trace.hist={len(loop.trace.hist)}"
            )
            if extra_loops is not None:
                loop_n = _resume.translate_loop_n(loop, extra_loops)
        except Exception as e:  # noqa: BLE001 - never block the worker wrapper
            logger.warning(
                f"Resume from {target} failed ({type(e).__name__}: {e!s:.200s}); starting a fresh session."
            )
            loop = None
    if loop is None:
        loop = CBFactorRDLoop(CB_PROP_SETTING())
    try:
        asyncio.run(loop.run(step_n=step_n, loop_n=loop_n, all_duration=all_duration))
    except Exception as e:  # noqa: BLE001
        from rdagent.scenarios.cb_factor.proposal import QueueExhaustedError

        if not isinstance(e, QueueExhaustedError):
            raise
        # Park instead of exiting: the wrapper bash loop would otherwise
        # restart loop.py every ~30s and re-hit the exhausted queue (the
        # 2026-09-22/25 rc=1 crash-loop). Parked = zero CPU, zero LLM calls;
        # register new seeds (status=registered) and `docker restart` to resume.
        import time

        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING

        marker = (
            Path(CB_FACTOR_SETTING.shared_cache_root)
            / f"queue_parked_{os.environ.get('HOSTNAME', 'host')}.flag"
        )
        try:
            marker.write_text(f"{e}\n", encoding="utf-8")
        except OSError:  # marker is observability only, never fatal
            pass
        logger.info(
            f"QUEUE PARKED: {e}. No unconsumed registered seed remains; parking "
            f"(no further LLM calls). To resume: add seeds and docker restart."
        )
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    fire.Fire(main)
