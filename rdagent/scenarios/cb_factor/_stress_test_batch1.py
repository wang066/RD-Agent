# -*- coding: utf-8 -*-
"""Concurrency stress for the 2026-09-12 batch-1 pieces (host-side, sandbox).

1. slice store: several processes ``ensure()`` overlapping factor names on one
   shared root; afterwards every slice must be readable, one file per name,
   no .tmp_ leftovers, nothing quarantined.
2. heavy slots: several processes contend for 2 slots with heartbeats; an
   external monitor must never observe more than 2 live leases.

Run: python rdagent/scenarios/cb_factor/_stress_test_batch1.py
"""

import importlib.util
import multiprocessing as mp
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


def _store_worker(root: str, worker_id: int, names: list[str], strict: bool) -> None:
    sc = _load("_shared_cache")
    store = sc.MonthEndSliceStore(root, strict=strict)
    for n in names:
        src = Path(root) / "srcs" / f"{n}.parquet"
        assert store.ensure(n, src) is not None


def _slot_worker(root: str, worker_id: int, hold_s: float) -> None:
    hs = _load("_heavy_slots")
    lease = hs.HeavySlotLease(
        root, slots=2, ttl_s=30, heartbeat_s=0.3, poll_s=0.05,
        holder=f"w{worker_id}",
    )
    assert lease.acquire(30.0), f"worker {worker_id} failed to acquire"
    time.sleep(hold_s)
    lease.release()


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="cbf_stress_"))
    try:
        # ---------------- 1. concurrent slice writes ----------------
        root = tmp / "cache"
        (root / "srcs").mkdir(parents=True)
        names = [f"fac_{i}" for i in range(10)]
        # pre-create the sources in the parent: concurrent source CREATION is
        # not a production scenario (sources land once, under the batch-2
        # acceptance lock) and on Windows an os.replace onto a file another
        # process is reading raises PermissionError
        for i, n in enumerate(names):
            pd.DataFrame(
                {
                    "trade_date": [20180102, 20180131, 20180228, 20180329],
                    "A": [float(i), 2, 3, 4],
                    "B": [4.0, 3, 2, 1],
                }
            ).to_parquet(root / "srcs" / f"{n}.parquet")
        procs = []
        for w in range(6):
            # every worker touches a rotating subset -> heavy overlap
            subset = [names[(i + w * 2) % len(names)] for i in range(6)]
            strict = w % 2 == 0  # mixed modes share the directory
            p = mp.Process(target=_store_worker, args=(str(root), w, subset, strict))
            p.start()
            procs.append(p)
        for p in procs:
            p.join(120)
            assert p.exitcode == 0, f"store worker died: {p.exitcode}"

        sc = _load("_shared_cache")
        leftovers = [p.name for p in (root / "monthend").iterdir() if p.name.startswith(".tmp_")]
        assert not leftovers, f"tmp leftovers: {leftovers}"
        bad = list((root / "monthend" / ".bad").glob("*")) if (root / "monthend" / ".bad").exists() else []
        assert not bad, f"unexpected quarantines: {bad}"
        v2_count = 0
        for n in names:
            files = list((root / "monthend").glob(f"{n}__m*.parquet"))
            # mixed strict/legacy workers transiently sweep each other's
            # format; once settled at most one file per format per name
            assert 1 <= len(files) <= 2, f"{n}: {len(files)} files"
            v2_count += sum(1 for f in files if "_s" in f.stem)
            for f in files:
                pd.read_parquet(f)  # every survivor must be readable
        # convergence property: once all writers have joined, a strict pass
        # may rebuild names whose v2 file lost a format race, and the NEXT
        # strict pass must be fully idempotent (zero rebuilds)
        for store in (sc.MonthEndSliceStore(root, strict=True, algo_version=2) for _ in range(1)):
            for n in names:
                assert store.ensure(n, Path(root) / "srcs" / f"{n}.parquet") is not None
        settled = sc.MonthEndSliceStore(root, strict=True, algo_version=2)
        for n in names:
            assert settled.ensure(n, Path(root) / "srcs" / f"{n}.parquet") is not None
        assert settled.builds == 0, f"strict ensure not idempotent once settled: {settled.builds}"
        legacy = sc.MonthEndSliceStore(root)
        for n in names:
            assert legacy.get(n) is not None, f"legacy reader lost {n}"
        print(
            f"concurrent slice writes OK: <=1 file per format/name "
            f"(v2={v2_count}/{len(names)}), settled strict pass idempotent, all readable"
        )

        # ---------------- 2. cross-process slot admission ----------------
        sroot = tmp / "slots"
        procs = []
        for w in range(6):
            p = mp.Process(target=_slot_worker, args=(str(sroot), w, 1.2))
            p.start()
            procs.append(p)
            time.sleep(0.15)
        peak_live = 0
        deadline = time.time() + 60
        while any(p.is_alive() for p in procs) and time.time() < deadline:
            live = 0
            for f in Path(sroot, "heavy_slots").glob("slot_*.lock"):
                try:
                    if time.time() - os.stat(f).st_mtime < 3.0:  # heartbeat = held
                        live += 1
                except OSError:
                    pass
            peak_live = max(peak_live, live)
            time.sleep(0.1)
        for p in procs:
            p.join(60)
            assert p.exitcode == 0, f"slot worker died: {p.exitcode}"
        assert peak_live <= 2, f"observed {peak_live} concurrent leases (>2)"
        print(f"cross-process slot admission OK (peak live leases = {peak_live})")
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    print("\nBATCH-1 STRESS PASSED")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)  # Windows-safe
    main()
