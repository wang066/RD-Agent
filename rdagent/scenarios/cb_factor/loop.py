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
    **kwargs,
):
    """
    Auto R&D evolving loop for myAKShare convertible-bond factors.

    Continue a previous session:
    .. code-block:: python
        dotenv run -- python rdagent/scenarios/cb_factor/loop.py $LOG_PATH/__session__/1/0_propose --step_n 1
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

    if path is None:
        loop = CBFactorRDLoop(CB_PROP_SETTING())
    else:
        loop = CBFactorRDLoop.load(path, checkout=checkout)
    asyncio.run(loop.run(step_n=step_n, loop_n=loop_n, all_duration=all_duration))


if __name__ == "__main__":
    fire.Fire(main)
