import contextlib
import hashlib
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


@pytest.fixture
def myakshare_checkout(tmp_path, monkeypatch):
    root = os.environ.get("RDAGENT_TEST_MYAKSHARE_ROOT")
    if not root:
        pytest.skip("RDAGENT_TEST_MYAKSHARE_ROOT selects a myAKShare checkout")
    monkeypatch.syspath_prepend(root)
    monkeypatch.setenv("MYAKSHARE_DATA_BACKEND", "clickhouse")
    from research_layer.factor_lab import scout
    from research_layer.factor_registry import store

    monkeypatch.setattr(store, "DEFAULT_REGISTRY_DB", tmp_path / "legacy.sqlite")

    def run(argv, **kwargs):
        assert argv[1:3] == ["-m", "research_layer.factor_lab.scout"] and kwargs["shell"] is False
        assert kwargs["cwd"] == Path(root).resolve()
        assert not {"--no-blacklist", "--no-registry", "--force-retest-reason"}.intersection(argv)
        assert Path(argv[argv.index("--registry-db") + 1]).parent == tmp_path
        assert Path(argv[argv.index("--output-dir") + 1]).is_relative_to(tmp_path)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = scout.main(argv[3:])
        return SimpleNamespace(returncode=status, stdout=stdout.getvalue())

    monkeypatch.setattr(adapter.subprocess, "run", run)
    return root


def test_real_scout_cli_and_sqlite_with_synthetic_inputs(tmp_path, monkeypatch, myakshare_checkout):
    root = myakshare_checkout
    import pandas as pd
    from common import calendar_utils
    from data_layer.access import storage
    from research_layer.factor_lab import data
    from research_layer.factor_registry import store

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


def test_registry_blacklist_stops_cross_repo_probe_before_data(tmp_path, monkeypatch, myakshare_checkout):
    from common import calendar_utils
    from data_layer.access import clickhouse_backend, storage
    from research_layer.factor_lab import data, scout
    from research_layer.factor_registry import store

    db = tmp_path / "registry.sqlite"
    registry = store.FactorRegistryStore(db)
    registry.init_db()
    asset, factor = "convertible_bond", PROPOSAL["factor"]
    candidate_id = store.named_candidate_id(asset, factor)
    with registry.connect() as conn:
        registry.upsert_candidate(
            conn, candidate_id=candidate_id, fingerprint=store.named_fingerprint(asset, factor),
            asset=asset, name=factor, origin_source="test", hypothesis=PROPOSAL["hypothesis"],
            asof_status="PIT_PENDING",
        )
    registry.set_review(candidate_id, status="REJECTED", reject_reason="weak")

    calls = []

    def unexpected(*args, **kwargs):
        calls.append("data or evaluation")
        pytest.fail("blacklisted proposal must stop before data access or evaluation")

    for module, names in (
        (clickhouse_backend, ("client",)), (storage, ("factor_catalog_identity",)),
        (calendar_utils, ("get_trading_days",)), (scout, ("_run_single_probe",)),
        (data, ("resolve_candidates", "_load_price_panels", "load_wide")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, unexpected)

    run = tmp_path / "run"
    result = adapter.submit(PROPOSAL, allowed_factors=[factor], myakshare_root=myakshare_checkout,
                            registry_db=db, run_dir=run, start=DAYS[0], end=DAYS[-1])
    assert not calls
    assert result["decision"] == "KILL" and result["status"] == "killed"
    assert result["blocked_by_registry"] is True
    assert result["reason"] == "REGISTRY_BLACKLIST_BLOCKED: weak"
    assert "daily_short" not in result and result["evidence_path"] == ""
    assert not list(run.rglob("daily_short.json"))
    with contextlib.closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT review_status, reject_reason FROM human_reviews").fetchall() == [
            ("REJECTED", "weak")
        ]
        audit, = conn.execute(
            "SELECT candidate_id, decision, verdict, raw_ic, rank_ic, metrics_json FROM factor_evaluations"
        ).fetchall()
        assert audit[:5] == (candidate_id, "KILL", "REGISTRY_BLACKLIST_BLOCKED", None, None)
        assert "daily_short" not in json.loads(audit[5])


def test_restricted_formula_binds_subprocess_receipt_and_artifact(tmp_path, monkeypatch):
    proposal = dict(schema=adapter.FORMULA_SCHEMA, probe_id="formula", template="T1", field="premium_rt",
                    hypothesis="rank signal", kill_criterion="unavailable source")
    root = tmp_path / "myakshare"
    entry = root / "research_layer/factor_mining/restricted_formula.py"
    entry.parent.mkdir(parents=True)
    entry.touch()
    run_dir = tmp_path / "run"
    output = run_dir / "formula"
    relpath = "artifacts/one.parquet"
    artifact = output / relpath
    start, end = DAYS[0], DAYS[-1]

    def run(argv, **kwargs):
        assert argv[1:3] == ["-m", "research_layer.factor_mining.restricted_formula"]
        assert kwargs["cwd"] == root and kwargs["shell"] is False
        assert kwargs["env"]["MYAKSHARE_DATA_BACKEND"] == "clickhouse"
        assert json.loads(Path(argv[4]).read_text("utf-8")) == proposal
        payload = b"test artifact"
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(payload)
        inputs = dict(backend="clickhouse", start_date=start, end_date=end, fields={"premium_rt": {}})
        inputs["record_digest"] = adapter._content_digest(inputs)
        definition = dict(candidate_id="one", expression="cs_rank(premium_rt)", generated_by="template:T1",
                          params={"field": "premium_rt"}, source_fields=["premium_rt"])
        receipt = dict(schema=adapter.FORMULA_SCHEMA, mode="materialization_only", probe_id="formula",
                       proposal_digest=adapter._content_digest(proposal), window=[start, end],
                       pit_status="PIT_PENDING", review_status="NOT_REGISTERED", definition=definition,
                       research_inputs=inputs, artifact=dict(candidate_id="one", expression=definition["expression"],
                           source_fields=["premium_rt"], date_min=start, date_max=end, path=relpath,
                           sha256=hashlib.sha256(payload).hexdigest()))
        (output / "formula_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(adapter.subprocess, "run", run)
    with pytest.raises(ValueError, match="without executable content"):
        adapter.submit_formula({**proposal, "path": "anywhere"}, myakshare_root=root, run_dir=run_dir,
                               start=start, end=end)
    assert not run_dir.exists()
    receipt = adapter.submit_formula(proposal, myakshare_root=root, run_dir=run_dir, start=start, end=end)
    assert receipt["review_status"] == "NOT_REGISTERED"
    artifact.write_bytes(b"changed after receipt")
    with pytest.raises(adapter.ScoutProtocolError, match="formula evidence"):
        adapter._formula_receipt(output, proposal, start, end)
