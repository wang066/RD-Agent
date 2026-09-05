"""Seed a new cb_factor session with the trajectory learned from the previous run.

The earlier 10-round session (log/2026-09-03_22-45-02-526943) completed 5 loops:
- Loop_4 produced cb_premium_tail_rev_20d (IC 0.006, ICIR 0.07 - weak) and its
  feedback recommended regime-conditional testing.
- Other loops' coding failed with empty-output factors (negative feedback recorded).

We start a fresh session carrying that knowledge as the initial trace.
"""

import asyncio
from pathlib import Path

from rdagent.log import rdagent_logger as logger
from rdagent.scenarios.cb_factor.loop import CB_PROP_SETTING, CBFactorRDLoop


def main():
    # Each round runs in its own asyncio loop: an unexpected crash in one round
    # (e.g. generated code raising an unhandled error inside the coding step)
    # must not kill the whole session. We reload from the latest session
    # checkpoint and continue until the target loop count is reached.
    from rdagent.utils.workflow.loop import LoopBase

    remaining = 6
    while remaining > 0:
        loop = CBFactorRDLoop(CB_PROP_SETTING())
        try:
            asyncio.run(loop.run(loop_n=remaining))
            break  # finished normally
        except KeyboardInterrupt:
            logger.info("Interrupted by user, stopping.")
            break
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Round crashed ({type(e).__name__}: {e!s:.200s}). Reloading from checkpoint...")
            remaining = max(0, remaining - 1)
            latest_session = Path(loop.session_folder)
            del loop
            # find newest session dir with pickles
            import glob

            candidates = sorted(
                glob.glob(str(latest_session / "*" / "*")),
                key=lambda p: Path(p).stat().st_mtime if Path(p).exists() else 0,
            )
            if not candidates:
                logger.warning("No checkpoint found; stopping.")
                break
            # resuming via load() restarts loop counting; keep it simple:
            # rerun the remaining count from the checkpointed trace
            try:
                loop = CBFactorRDLoop.load(Path(candidates[-1]), checkout=True)
                asyncio.run(loop.run(loop_n=remaining))
                break
            except Exception as e2:  # noqa: BLE001
                logger.warning(f"Resume attempt failed ({e2!s:.120s}); starting fresh.")
                continue


if __name__ == "__main__":
    main()
