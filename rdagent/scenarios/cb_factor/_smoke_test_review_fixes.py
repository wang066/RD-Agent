# -*- coding: utf-8 -*-
"""Host-side unit smoke for the 2026-09-13 REQUEST_CHANGES review fixes.

No rdagent install needed (rdagent.log is stubbed for _prompt_budget). Covers:
1. output contract strictness: inf / fractional trade_date, numeric ts_code,
   extra columns are rejected with DATA_INVALID reasons (previously inf
   raised OverflowError and fractional dates passed validation);
2. per-file source fingerprint: a same-size rewrite whose new mtime stays
   under the directory max changes the fingerprint — the old
   (count, max_mtime, total_bytes) tuple missed exactly this case;
3. lease ownership: a stale holder's release() and heartbeat must NOT delete
   or overwrite the NEW holder's lock (owner-token check);
4. the watchdog reaps a killed child (returncode is a real value, not None);
5. the prompt budget caps the FINAL rendered request (final_render +
   verify_final), including the corrective-retry path.
"""

import importlib.util
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

# --- stub rdagent.log so _prompt_budget loads standalone ---
_rd = types.ModuleType("rdagent")
_log = types.ModuleType("rdagent.log")


class _Logger:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        print("[warn]", *a)


_log.rdagent_logger = _Logger()
_rd.log = _log
sys.modules.setdefault("rdagent", _rd)
sys.modules.setdefault("rdagent.log", _log)

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


oc = _load("_output_contract")
sc = _load("_shared_cache")
hs = _load("_heavy_slots")
pb = _load("_prompt_budget")


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": [20180131, 20180131, 20180228, 20180228],
            "ts_code": ["A", "B", "A", "B"],
            "factor_value": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_contract_strict() -> None:
    win = dict(start_date=20180101, end_date=20180228)
    ok, why = oc.validate_factor_frame(_frame(), **win)
    assert ok, why

    inf = _frame().astype({"trade_date": float})
    inf.loc[0, "trade_date"] = np.inf
    ok, why = oc.validate_factor_frame(inf, **win)
    assert not ok and "non-finite" in why, (ok, why)  # was OverflowError

    frac = _frame().astype({"trade_date": float})
    frac.loc[0, "trade_date"] = 20180131.5
    ok, why = oc.validate_factor_frame(frac, **win)
    assert not ok and "non-integer" in why, (ok, why)

    num_ts = _frame()
    num_ts["ts_code"] = [1, 2, 1, 2]
    ok, why = oc.validate_factor_frame(num_ts, **win)
    assert not ok and "strings" in why, (ok, why)

    extra = _frame()
    extra["bonus"] = 1.0
    ok, why = oc.validate_factor_frame(extra, **win)
    assert not ok and "extra columns" in why, (ok, why)
    print("contract strictness OK: inf/fractional date, numeric ts_code, extra cols rejected")


def test_fingerprint_per_file(root: Path) -> None:
    d = root / "fp"
    d.mkdir()
    a, b = d / "a.parquet", d / "b.parquet"
    a.write_bytes(b"A" * 1000)
    b.write_bytes(b"B" * 500)
    # a holds the directory-max mtime (far future), b sits under it
    future = time.time() + 86400 * 365
    os.utime(a, (future, future))

    def old_tuple():
        entries = [(e.name, e.stat()) for e in os.scandir(d)]
        return (
            len(entries),
            max(s.st_mtime_ns for _, s in entries),
            sum(s.st_size for _, s in entries),
        )

    fp1, old1 = sc.source_dir_fingerprint(d), old_tuple()
    # same-size rewrite of b: normal mtime (now) still below a's future max —
    # exactly the collision the review constructed against the old tuple
    b.write_bytes(b"C" * 500)
    fp2, old2 = sc.source_dir_fingerprint(d), old_tuple()
    assert old1 == old2, "fixture broken: old tuple should NOT see this rewrite"
    assert fp1 != fp2, "same-size rewrite under the dir-max mtime must change the fingerprint"
    print("per-file fingerprint OK: collision case caught (old tuple unchanged)")


def test_lease_owner_token(root: Path) -> None:
    # --- the review's repro: stale holder releases AFTER the slot was stolen
    d = root / "lease"
    d.mkdir()
    A = hs.HeavySlotLease(d, slots=1, ttl_s=0.2, heartbeat_s=5.0, poll_s=0.05)
    assert A.acquire(1.0)
    A._path.unlink()  # simulate TTL steal by an external waiter
    B = hs.HeavySlotLease(d, slots=1, ttl_s=60, heartbeat_s=5.0, poll_s=0.05)
    assert B.acquire(1.0)
    assert B._path.exists()  # new_before_release=True
    b_token = json.loads(B._path.read_text(encoding="utf-8"))["token"]
    A.release()  # stale holder releases late
    assert B._path.exists(), "stale release deleted the NEW holder's lock"
    assert json.loads(B._path.read_text(encoding="utf-8"))["token"] == b_token

    # --- heartbeat must not overwrite the new holder's lock file
    d2 = root / "lease2"
    d2.mkdir()
    C = hs.HeavySlotLease(d2, slots=2, ttl_s=60, heartbeat_s=0.15, poll_s=0.05)
    D = hs.HeavySlotLease(d2, slots=2, ttl_s=60, heartbeat_s=5.0, poll_s=0.05)
    assert C.acquire(1.0) and D.acquire(1.0)
    C._path.unlink()  # steal C's slot
    E = hs.HeavySlotLease(d2, slots=2, ttl_s=60, heartbeat_s=5.0, poll_s=0.05)
    assert E.acquire(1.0)
    e_token = json.loads(E._path.read_text(encoding="utf-8"))["token"]
    time.sleep(0.45)  # >= 2 of C's heartbeat ticks after the steal
    got = json.loads(E._path.read_text(encoding="utf-8"))["token"]
    assert got == e_token, "stale holder's heartbeat overwrote the new holder's lock"
    C.release()
    assert json.loads(E._path.read_text(encoding="utf-8"))["token"] == e_token
    B.release()
    D.release()
    E.release()
    print("lease owner-token OK: stale release/heartbeat leave the new holder intact")


def test_watchdog_reap() -> None:
    r = hs.run_with_watch(
        [sys.executable, "-c", "import time; time.sleep(30)"], timeout=1.0, poll_s=0.2
    )
    assert r["reason"] == "timeout", r
    assert r["returncode"] is not None, "killed child must be reaped (was None before)"
    assert r["returncode"] != 0
    print("watchdog reap OK: returncode set after kill")


class _Setting:
    def __init__(self, root: Path) -> None:
        self.shared_cache_root = str(root)


def test_budget_final_request(root: Path) -> None:
    b = pb.PromptBudget("unit-final", 3_000)
    calls = {"n": 0}

    def render(blob: str) -> str:
        calls["n"] += 1
        return "TEMPLATE HEADER + CONTRACT TAIL. " * 120 + blob  # ~2x300 tokens of wrapper

    out = b.final_render(
        required=[("spec", "must stay: " + "R" * 300)],
        optional=[("hist", "H" * 60_000)],
        render=render,
        system_prompt="S" * 900,
        setting=_Setting(root),
    )
    assert b.tokens_in <= 3_000, b.tokens_in
    assert "must stay" in out and calls["n"] >= 1
    rec = json.loads((Path(root) / "prompt_metrics.jsonl").read_text().strip().splitlines()[-1])
    assert rec["stage"] == "unit-final" and rec["tokens_in"] <= 3_000
    # retry path: re-measured within budget -> ok; over -> refuse to send
    b.verify_final(out, "S" * 900, _Setting(root), retry=1)
    try:
        b.verify_final(out + "X" * 9_000, "S" * 900, _Setting(root), retry=1)
        raise AssertionError("over-budget retry must raise")
    except RuntimeError as e:
        assert "refusing" in str(e)
    print(f"final-request budget OK: tokens_in={b.tokens_in}, renders={calls['n']}")


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp(prefix="cbf_reviewfix_"))
    try:
        test_contract_strict()
        test_fingerprint_per_file(tmp)
        test_lease_owner_token(tmp)
        test_watchdog_reap()
        test_budget_final_request(tmp)
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    print("\nREVIEW-FIXES HOST UNIT SMOKE PASSED")
