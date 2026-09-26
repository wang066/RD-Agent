"""Smoke test for the queue-exhausted park fix (2026-09-26).

Run: python rdagent/scenarios/cb_factor/_smoke_test_queue_park.py
Covers the 2026-09-22/25 rc=1 crash-loop root cause: an exhausted queue must
raise the terminal QueueExhaustedError (NOT the skip-handled FactorEmptyError),
while the upstream-outage translation keeps its skip semantics.
"""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from rdagent.core.exception import FactorEmptyError
from rdagent.scenarios.cb_factor import _queue_eval
from rdagent.scenarios.cb_factor.proposal import (
    CBFactorHypothesisGen,
    QueueExhaustedError,
    _raise_outage_as_empty,
)
from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING

# 1. Terminal type must NOT be caught by the framework's skip tuple.
assert not issubclass(QueueExhaustedError, FactorEmptyError), (
    "QueueExhaustedError must not subclass FactorEmptyError, otherwise the "
    "skip_loop_error handler spins the loop instead of letting main() park it"
)

tmp = Path(tempfile.mkdtemp())
dummy = tmp / "seeds.json"
dummy.write_text(
    json.dumps({
        "seeds": [
            {"seed_id": "X-1", "factor_name": "already_landed_x", "queue": "defensive",
             "status": "registered", "hypothesis": "h", "s0": {}, "construction": "c",
             "citation": "", "eval_config": {"kind": "defensive"}},
        ]
    }),
    encoding="utf-8",
)
old_path = _queue_eval._SEEDS_PATH
_queue_eval._SEEDS_PATH = str(dummy)
try:
    # 2. No registered seeds at all -> terminal.
    try:
        CBFactorHypothesisGen._seeded_hypothesis(SimpleNamespace(), None, "terms")
        raise AssertionError("expected QueueExhaustedError for empty queue")
    except QueueExhaustedError as e:
        assert "no registered seeds" in str(e)

    # 3. Registered but every seed already landed -> terminal.
    #    Point all three taken_dirs at tmp, where the parquet exists.
    (tmp / "already_landed_x.parquet").write_bytes(b"x")
    old_dirs = (CB_FACTOR_SETTING.factor_warehouse_path,
                CB_FACTOR_SETTING.factor_output_path,
                CB_FACTOR_SETTING.rejected_output_path)
    CB_FACTOR_SETTING.factor_warehouse_path = str(tmp)
    CB_FACTOR_SETTING.factor_output_path = None
    CB_FACTOR_SETTING.rejected_output_path = str(tmp)
    try:
        try:
            CBFactorHypothesisGen._seeded_hypothesis(SimpleNamespace(), None, "defensive")
            raise AssertionError("expected QueueExhaustedError for drained queue")
        except QueueExhaustedError as e:
            assert "exhausted" in str(e)
    finally:
        (CB_FACTOR_SETTING.factor_warehouse_path,
         CB_FACTOR_SETTING.factor_output_path,
         CB_FACTOR_SETTING.rejected_output_path) = old_dirs
finally:
    _queue_eval._SEEDS_PATH = old_path

# 4. Outage translation keeps the skip semantics (FactorEmptyError).
try:
    _raise_outage_as_empty(
        RuntimeError("Failed to create chat completion after 10 retries"), "gen"
    )
    raise AssertionError("expected FactorEmptyError for outage")
except FactorEmptyError as e:
    assert "LLM upstream unavailable" in str(e)

print("ALL QUEUE-PARK SMOKE ASSERTIONS PASSED")
