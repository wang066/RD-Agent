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

    if path is None:
        loop = CBFactorRDLoop(CB_PROP_SETTING())
    else:
        loop = CBFactorRDLoop.load(path, checkout=checkout)
    asyncio.run(loop.run(step_n=step_n, loop_n=loop_n, all_duration=all_duration))


if __name__ == "__main__":
    fire.Fire(main)
