# -*- coding: utf-8 -*-
"""Host-side smoke test for the 2026-09-12 batch-1 changes.

Runs on the HOST (Windows or Linux) without importing the rdagent package:
the two touched modules are loaded directly by file path, so only
pandas/pyarrow are required. Everything stays inside sandbox temp dirs.

Covers: strict cache keys (build / no-op reuse / source-rewrite rebuild /
legacy-file shadowing), corrupt-slice quarantine + failure log, byte-budget
LRU eviction, slot-lease contention / TTL steal / heartbeat refresh, and the
watchdog subprocess runner (ok / timeout / RSS kill).
"""

import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sc = _load("_shared_cache")
hs = _load("_heavy_slots")


def make_src(path: Path, scale: float = 1.0) -> Path:
    """A warehouse-format factor parquet (trade_date column + codes), sized
    like a real month-end slice footprint (~tens of KB in memory)."""
    n_days, n_codes = 40, 200
    dates = [20180100 + i for i in range(2, n_days + 2)]
    data = {"trade_date": dates}
    for c in range(n_codes):
        data[f"C{c:03d}"] = [float((d + c) % 97) * scale for d in range(n_days)]
    pd.DataFrame(data).to_parquet(path)
    return path


def test_legacy_and_strict(root: Path) -> None:
    src = make_src(root / "f1.parquet")
    st = os.stat(src)

    # legacy mode: existence check, __m<seconds> filename
    legacy = sc.MonthEndSliceStore(root / "c1")
    df = legacy.ensure("f1", src)
    assert df is not None
    legacy_files = list((root / "c1" / "monthend").glob("f1__m*.parquet"))
    assert len(legacy_files) == 1 and "_s" not in legacy_files[0].name
    assert legacy.get("f1") is not None
    print("legacy existence-reuse OK:", legacy_files[0].name)

    # strict mode: v2 key (mtime_ns, size, algo version)
    strict = sc.MonthEndSliceStore(root / "c2", strict=True, algo_version=2)
    df2 = strict.ensure("f1", src)
    assert df2 is not None and strict.builds == 1
    v2 = list((root / "c2" / "monthend").glob("f1__m*_s*_v2.parquet"))
    assert len(v2) == 1
    assert str(st.st_mtime_ns) in v2[0].name and f"s{st.st_size}" in v2[0].name

    # unchanged source -> fresh store must NOT rebuild
    again = sc.MonthEndSliceStore(root / "c2", strict=True, algo_version=2)
    assert again.ensure("f1", src) is not None and again.builds == 0
    print("strict no-op reuse OK:", v2[0].name)

    # rewrite the source (new size + mtime) -> exactly one rebuild, old unlinked
    time.sleep(0.01)
    make_src(src, scale=2.0)
    future = time.time() + 10
    os.utime(src, (future, future))
    rebuilt = sc.MonthEndSliceStore(root / "c2", strict=True, algo_version=2)
    assert rebuilt.ensure("f1", src) is not None and rebuilt.builds == 1
    files = list((root / "c2" / "monthend").glob("f1__m*.parquet"))
    assert len(files) == 1 and str(os.stat(src).st_mtime_ns) in files[0].name

    # a stale legacy-format file must never satisfy a strict lookup
    (root / "c2" / "monthend" / "f1__m1234567890.parquet").write_bytes(b"x")
    shadow = sc.MonthEndSliceStore(root / "c2", strict=True, algo_version=2)
    assert shadow.ensure("f1", src) is not None and shadow.builds == 0  # v2 still valid
    print("strict invalidation + legacy shadow OK")


def test_quarantine(root: Path) -> None:
    src = make_src(root / "f2.parquet")
    store = sc.MonthEndSliceStore(root / "c3", strict=True)
    assert store.ensure("f2", src) is not None
    v2 = next((root / "c3" / "monthend").glob("f2__m*_s*_v*.parquet"))
    v2.write_bytes(b"NOT A PARQUET")
    fresh = sc.MonthEndSliceStore(root / "c3", strict=True)
    assert fresh.get("f2", key=None) is None  # strict miss (no key given)
    st = os.stat(src)
    assert fresh.ensure("f2", src) is not None  # rebuilt from source
    bad = list((root / "c3" / "monthend" / ".bad").glob("f2__m*.parquet.*"))
    assert len(bad) == 1, "corrupt slice not quarantined"
    log_lines = (root / "c3" / sc._FAILURE_LOG).read_text(encoding="utf-8").strip().splitlines()
    assert any('"kind": "slice_read"' in ln for ln in log_lines)
    print("quarantine + failure log OK:", bad[0].name)

    # build failure is recorded, not silent
    bad_src = root / "broken.parquet"
    bad_src.write_bytes(b"garbage")
    s2 = sc.MonthEndSliceStore(root / "c4", strict=True)
    assert s2.ensure("broken", bad_src) is None
    log2 = (root / "c4" / sc._FAILURE_LOG).read_text(encoding="utf-8")
    assert '"kind": "slice_build"' in log2
    print("build-failure recording OK")


def test_byte_lru(root: Path) -> None:
    store = sc.MonthEndSliceStore(root / "c5", lru_bytes=0.001)  # ~1 KiB
    for i in range(4):
        src = make_src(root / f"lru{i}.parquet", scale=1 + i)
        store.ensure(f"lru{i}", src)
    assert len(store._lru) <= 2, f"byte budget not enforced: {len(store._lru)}"
    assert store._lru_bytes_used <= 0.001 * 1024 * 1024 + 1024
    print(f"byte-budget LRU OK ({len(store._lru)} resident)")


def test_slots(root: Path) -> None:
    d = root / "slots"
    l1 = hs.HeavySlotLease(d, slots=2, ttl_s=60, heartbeat_s=5, poll_s=0.1)
    l2 = hs.HeavySlotLease(d, slots=2, ttl_s=60, heartbeat_s=5, poll_s=0.1)
    l3 = hs.HeavySlotLease(d, slots=2, ttl_s=60, heartbeat_s=5, poll_s=0.1)
    assert l1.acquire(1.0) and l2.acquire(1.0)
    assert not l3.acquire(0.5), "third contender acquired a 2-slot resource"
    l1.release()
    assert l3.acquire(1.0)
    l2.release()
    l3.release()
    print("slot contention OK")

    # stale lease (crashed holder) is stolen after ttl
    stale = d / "slot_0.lock"
    stale.write_text("{}")
    old = time.time() - 300
    os.utime(stale, (old, old))
    l4 = hs.HeavySlotLease(d, slots=2, ttl_s=60, heartbeat_s=5, poll_s=0.1)
    assert l4.acquire(2.0)
    l4.release()
    print("stale-lease steal OK")

    # heartbeat keeps the mtime fresh so a live holder is never stolen
    l5 = hs.HeavySlotLease(d, slots=1, ttl_s=1.0, heartbeat_s=0.2, poll_s=0.05)
    assert l5.acquire(1.0)
    m0 = os.stat(l5._path).st_mtime
    time.sleep(0.7)
    assert os.stat(l5._path).st_mtime > m0, "heartbeat did not refresh the lease"
    l6 = hs.HeavySlotLease(d, slots=1, ttl_s=1.0, heartbeat_s=0.2, poll_s=0.05)
    assert not l6.acquire(0.5), "live holder was stolen despite heartbeat"
    l5.release()
    print("heartbeat OK")


def test_watchdog(root: Path) -> None:
    r = hs.run_with_watch([sys.executable, "-c", "print('hello')"], timeout=10)
    assert r["returncode"] == 0 and "hello" in r["stdout"] and r["reason"] is None
    print("watchdog ok-run OK")

    r = hs.run_with_watch([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1.5, poll_s=0.3)
    assert r["reason"] == "timeout" and r["returncode"] != 0
    print("watchdog timeout-kill OK")

    # RSS kill path: fake /proc sampling (real sampling needs Linux /proc;
    # the container smoke exercises the real one)
    real = hs.proc_tree_rss_bytes
    hs.proc_tree_rss_bytes = lambda pid: 99 * 1024**3
    try:
        r = hs.run_with_watch(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=30, rss_limit_gb=2.5, poll_s=0.2,
        )
    finally:
        hs.proc_tree_rss_bytes = real
    assert r["reason"] == "rss_kill", r["reason"]
    print("watchdog rss-kill OK")


class _FakeSetting:
    def __init__(self, root: Path, slots: int) -> None:
        self.shared_cache_root = str(root / "metrics")
        self.heavy_slots = slots
        self.heavy_slot_ttl_s = 60.0
        self.heavy_slot_heartbeat_s = 5.0
        self.heavy_slot_poll_s = 0.1
        self.heavy_slot_wait_timeout_s = 5.0


def test_heavy_task_context(root: Path) -> None:
    with hs.heavy_task(_FakeSetting(root, slots=2), kind="eval", label="unit") as h:
        assert h.enabled and h.wait_s >= 0
    mlog = root / "metrics" / "heavy_metrics.jsonl"
    line = json.loads(mlog.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert line["kind"] == "eval" and line["label"] == "unit"
    # disabled -> passthrough, no metrics line added
    n_before = len(mlog.read_text(encoding="utf-8").splitlines())
    with hs.heavy_task(_FakeSetting(root, slots=0), kind="eval", label="off") as h:
        assert not h.enabled
    n_after = len(mlog.read_text(encoding="utf-8").splitlines())
    assert n_before == n_after, "disabled slots must not write metrics"
    print("heavy_task context + metrics OK")


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp(prefix="cbf_batch1_"))
    try:
        test_legacy_and_strict(tmp)
        test_quarantine(tmp)
        test_byte_lru(tmp)
        test_slots(tmp)
        test_watchdog(tmp)
        test_heavy_task_context(tmp)
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    print("\nBATCH-1 HOST SMOKE PASSED")
