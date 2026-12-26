import contextlib
import io
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from rdagent.scenarios.cb_factor import myakshare_adapter as adapter

PROPOSAL = dict(probe_id="probe", factor="double_low", hypothesis="rank signal", kill_criterion="no observations")
DAYS = [20260820, 20260821, 20260824, 20260825, 20260826, 20260827, 20260828, 20260831]


@pytest.mark.parametrize("proposal,end", [
    ({**PROPOSAL, "expression": "close"}, DAYS[-1]),
    ({**PROPOSAL, "factor": "other"}, DAYS[-1]),
    ({**PROPOSAL, "probe_id": "../escape"}, DAYS[-1]),
    (PROPOSAL, 20260904),
    (PROPOSAL, 20260832),
])
def test_rejects_noncontract_proposals(proposal, end):
    with pytest.raises(ValueError):
        adapter._queue(proposal, ["double_low"], "run", DAYS[0], end)


@pytest.mark.parametrize("decision,reason,status", [
    ("KILL", "REGISTRY_BLACKLIST_BLOCKED: weak", "killed"),
    ("KILL", "EXEC_ERROR: ValueError: bad data", "error"),
])
def test_retains_probe_failure_with_successful_cli_exit(tmp_path, decision, reason, status):
    queue = adapter._queue(PROPOSAL, ["double_low"], "run", DAYS[0], DAYS[-1])
    record = dict(PROPOSAL, decision=decision, reason=reason, status=status)
    response = {"scout_id": "run", "results": [record]}
    assert adapter._digest(json.dumps(response), queue, tmp_path)["reason"] == reason
    for malformed in ("{broken", json.dumps({**response, "scout_id": "another"}),
                      json.dumps({**response, "results": [{**record, "decision": "KEEP"}]})):
        with pytest.raises(adapter.ScoutProtocolError):
            adapter._digest(malformed, queue, tmp_path)


def test_real_scout_cli_and_sqlite_with_synthetic_inputs(tmp_path, monkeypatch):
    root = os.environ.get("RDAGENT_TEST_MYAKSHARE_ROOT")
    if not root:
        pytest.skip("RDAGENT_TEST_MYAKSHARE_ROOT selects a myAKShare checkout")
    monkeypatch.syspath_prepend(root)
    monkeypatch.setenv("MYAKSHARE_DATA_BACKEND", "clickhouse")
    import pandas as pd
    from common import calendar_utils
    from data_layer.access import storage
    from research_layer.factor_lab import data, scout
    from research_layer.factor_registry import store

    monkeypatch.setattr(store, "DEFAULT_REGISTRY_DB", tmp_path / "legacy.sqlite")
    db = tmp_path / "registry.sqlite"
    store.FactorRegistryStore(db).init_db()
    code = "123001.SZ"
    opens = pd.DataFrame({code: range(100, 108)}, index=DAYS)
    scores = pd.DataFrame({code: [1.0] * len(DAYS)}, index=DAYS)
    monkeypatch.setattr(storage, "factor_catalog_identity", lambda *a, **k: {"date_min": DAYS[0]})
    monkeypatch.setattr(calendar_utils, "get_trading_days", lambda *a, **k: DAYS)
    monkeypatch.setattr(data, "resolve_candidates", lambda cfg: [SimpleNamespace(name=PROPOSAL["factor"])])
    monkeypatch.setattr(data, "_load_price_panels", lambda cfg: (opens, None, None, {}))
    monkeypatch.setattr(data, "load_wide", lambda *a, **k: scores)

    def run(argv, **kwargs):
        assert argv[1:3] == ["-m", "research_layer.factor_lab.scout"] and kwargs["shell"] is False
        assert kwargs["cwd"] == Path(root).resolve()
        assert "--no-blacklist" not in argv and "--no-registry" not in argv
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = scout.main(argv[3:])
        return SimpleNamespace(returncode=status, stdout=stdout.getvalue())

    monkeypatch.setattr(adapter.subprocess, "run", run)
    digest = adapter.submit(PROPOSAL, allowed_factors=["double_low"], myakshare_root=root,
                            registry_db=db, run_dir=tmp_path / "run", start=DAYS[0], end=DAYS[-1])
    assert digest["decision"] == "KEEP"
    payload = digest["daily_short"]
    assert payload["pit_status"] == "PIT_PENDING" and payload["cost_bps"] == 20
    assert {k: v["observations"] for k, v in payload["metrics"].items()} == dict(H1=6, H2=5, H3=4, H5=2)
    with contextlib.closing(sqlite3.connect(db)) as conn:
        metrics, evidence = conn.execute("SELECT metrics_json, evidence_path FROM factor_evaluations").fetchone()
        review, = conn.execute("SELECT review_status FROM human_reviews").fetchone()
    assert review == "PENDING" and evidence == digest["evidence_path"]
    assert json.loads(metrics)["daily_short"] == payload

    monkeypatch.setattr(data, "load_wide", lambda *a, **k: scores * float("nan"))
    empty_db = tmp_path / "empty.sqlite"
    store.FactorRegistryStore(empty_db).init_db()
    empty = adapter.submit(PROPOSAL, allowed_factors=["double_low"], myakshare_root=root,
                           registry_db=empty_db, run_dir=tmp_path / "empty", start=DAYS[0], end=DAYS[-1])
    assert empty["decision"] == "KILL" and empty["reason"] == "DAILY_SHORT_NO_OBSERVATIONS"
    assert all(row["observations"] == 0 for row in empty["daily_short"]["metrics"].values())
