"""Shared, cross-worker caches for the cb_factor scenario (2026-09-12).

Replaces the previous whole-inventory pickle caches (factor_monthend_cache.pkl /
exposure_monthend_cache.pkl / in-template rebuilds) whose full load and rebuild
transients (multi-GB at ~730 warehouse factors) were the dominant OOM driver.

Design:
- one small parquet slice per factor (month-end cross-sections, float32,
  ~(date x ts_code), typically ~200 KB); computed and written ONE factor at a
  time so per-process memory stays bounded regardless of warehouse size;
- writes use write-temp + ``os.replace`` (atomic rename) — concurrent workers
  on the shared myAKShare bind mount need no locks; content is deterministic
  from the source parquet so a lost race merely recomputes the same slice;
- filenames embed the cache key. Legacy key = source mtime seconds
  (``name__m<epoch>.parquet``); strict key (2026-09-12 batch-1) = source
  ``(mtime_ns, size)`` plus the algorithm version
  (``name__m<ns>_s<size>_v<ver>.parquet``) and — unlike the legacy path, which
  only embedded mtime at write time and never compared it — strict readers
  VALIDATE the embedded key against the current source stat, so a rewritten
  warehouse parquet or a semantics bump forces exactly its own rebuild;
- an instance-level bounded LRU keeps hot slices in memory (legacy: 256
  entries ~= ~50 MB; strict mode: an optional byte budget) instead of the
  whole warehouse;
- corrupt slice files are quarantined to ``monthend/.bad/`` with the reason
  appended to ``cache_failures.jsonl`` instead of crashing the reader or being
  silently treated as a passed dedup; slice build failures are recorded there
  too (previously ``ensure()`` swallowed them and returned None quietly).

The shared root defaults to the project tree
(``data_storage/cache/rdagent_cb``) so slices survive container rebuilds and
are inspectable from the host. It MUST NOT live inside the warehouse factor
directory itself: ``CBFactorRunner._reference_dirs`` globs ``*.parquet`` there.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

_MONTHEND_DIR = "monthend"
_FORWARD_DIR = "forward_returns"
_CBDAILY_DIR = "cb_daily"
_FAILURE_LOG = "cache_failures.jsonl"

CACHE_ALGO_VERSION = 2

FORWARD_SEMANTICS_VERSION = 4
"""Forward-return semantics version embedded in cache filenames.

v4 (2026-09-13): calendar-anchored targets — a missing/invalid price at the
exact panel-calendar target day yields NaN instead of a silent skip to the
next available row (both the close ``tail_fill='nan'`` path and next-open).
Any bump here MUST change the filenames of every forward-return cache so
pre-v4 caches are never reused.
"""


def _month_end_set(dates: "pd.Series[int]") -> set[int]:
    """Month-end trade dates present in ``dates`` (same rule as runner)."""
    return set(dates.groupby(dates // 100).max().tolist())


def build_monthend_slice(src_parquet: Path) -> pd.DataFrame:
    """Extract month-end rows from one warehouse parquet as float32 matrix.

    Streaming two-pass (2026-09-13 fix): read only the trade_date column to
    find month-end dates, then ``iter_batches`` over the file keeping
    month-end rows batch by batch. The previous ``pq.read_table(filters=...)``
    relied on row-group statistics; for sparse/constant matrices that
    compress >100:1 (observed: a <10 MB parquet demanding >4 GB when
    decompressed because pushdown could not skip row groups) the transient
    footprint was the FULL decompressed file — the cgroup OOM that killed
    every cold strict-build acceptance run at <=6 GB. Batch-wise filtering
    bounds the transient to one batch regardless of compression ratio.
    """
    pf = pq.ParquetFile(src_parquet)
    dates = pf.read(columns=["trade_date"]).column("trade_date").to_pylist()
    me = _month_end_set(pd.Series(dates, dtype="int64"))
    frames = []
    for batch in pf.iter_batches(batch_size=20_000):
        df = batch.to_pandas()
        if "trade_date" not in df.columns and df.index.name == "trade_date":
            # pandas-metadata index layout: batch.to_pandas() restores the
            # index instead of a column (warehouse files use both layouts)
            df = df.reset_index()
        df = df[df["trade_date"].isin(me)]
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if "trade_date" in df.columns:
        df = df.set_index("trade_date")
    # wide-matrix contract guard (2026-09-13): month-end cross-sections are
    # trade_date x ts_code WIDE matrices with a unique trade_date axis.
    # Long-format warehouse files (legacy 'rating' / 'maturity' exports:
    # trade_date/ts_code/value rows) used to reach the duplicated-index .loc
    # below and explode — a 1.9M-row 3-column file materialized an 88M-row
    # intermediate (~2.5 GB), which OOM-killed every cold strict-build
    # acceptance run at <=6 GB. Refuse loudly; ensure() records it and the
    # dedup loop treats the factor as "no slice available".
    if "ts_code" in df.columns or bool(df.index.duplicated().any()):
        raise ValueError(
            f"{src_parquet.name}: not a wide trade_date x ts_code matrix "
            "(ts_code column present or duplicated trade_date axis); "
            "refusing to build a month-end slice"
        )
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = df.index.astype(int)
    me_in_index = _month_end_set(pd.Series(df.index.values, dtype="int64"))
    # boolean mask, NOT .loc[list]: a duplicated index would multiply rows
    # (defense in depth behind the guard above)
    df = df[df.index.isin(me_in_index)]
    return df.sort_index().astype("float32")


def release_arrow_memory() -> None:
    """Return pyarrow's cached allocations to the OS.

    Observed 2026-09-12: building the full 731-slice cache in one process blew
    past a 2.5 GB cgroup (three OOM kills) because the arrow allocator keeps
    freed buffers. Called periodically during bulk builds.
    """
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:  # noqa: BLE001 - best effort only
        pass


# migrate_slice_file() was removed 2026-09-13: it stamped unverified legacy
# slice content with the CURRENT strict key (mtime_ns of the source at
# migration time) with no content comparison, so a stale slice would pass
# strict validation forever (and builds stayed 0, hiding the substitution).
# Strict-mode correctness relies on slices being built by build_monthend_slice
# for the exact source stat; pre-seeding from legacy files is no longer
# supported — a strict rollout pays the one-time rebuild.


class MonthEndSliceStore:
    """Bounded-memory, lock-free store of per-factor month-end slices."""

    def __init__(
        self,
        root: str,
        lru_size: int = 256,
        lru_bytes: float = 0.0,
        strict: bool = False,
        algo_version: int = CACHE_ALGO_VERSION,
    ) -> None:
        self.dir = Path(root) / _MONTHEND_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lru: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._lru_size = lru_size
        self._lru_bytes_budget = float(lru_bytes) * 1024 * 1024
        self._lru_bytes_used = 0
        self._lru_bytes: dict[str, int] = {}
        self._lru_keys: dict[str, tuple[int, int, int] | None] = {}
        self.strict = bool(strict)
        self.algo_version = int(algo_version)
        self.builds = 0
        """Slices built by this instance (observability for the dedup loop)."""
        self._refused: set[str] = set()
        """Names whose source violates the wide-matrix contract; build
        attempts are not retried within this instance (each would only
        re-raise, and per-eval retries would spam the failure log)."""
        self.failure_log = Path(root) / _FAILURE_LOG
        # Directory index: one scandir pass instead of one glob per factor name
        # (the shared mount is FUSE-backed; per-name globs over ~730 entries
        # would cost hundreds of directory scans per redundancy check).
        # name -> {key-tuple: path}; legacy keys are (mtime_s, None, None).
        self._index: dict[str, dict[tuple[int, int | None, int | None], Path]] | None = None

    # ------------------------------------------------------------ internals
    def _record_failure(self, kind: str, name: str, detail: str) -> None:
        try:
            line = json.dumps(
                {"ts": round(time.time(), 3), "kind": kind, "name": name, "error": detail[:500]},
                ensure_ascii=False,
            )
            with self.failure_log.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass  # the failure log must never break the mining loop

    def _quarantine(self, path: Path, name: str, error: BaseException) -> None:
        bad_dir = self.dir / ".bad"
        bad_dir.mkdir(exist_ok=True)
        dst = bad_dir / f"{path.name}.{int(time.time())}.{os.getpid()}"
        try:
            os.replace(path, dst)
        except OSError:
            dst = path
        self._record_failure("slice_read", name, f"{type(error).__name__}: {error} -> {dst.name}")

    def _refresh_index(self) -> dict[str, dict[tuple[int, int | None, int | None], Path]]:
        index: dict[str, dict[tuple[int, int | None, int | None], Path]] = {}
        for entry in os.scandir(self.dir):
            if not entry.name.endswith(".parquet") or entry.name.startswith(".tmp_"):
                continue
            stem = entry.name[: -len(".parquet")]
            if "__m" not in stem:
                continue
            name, _, key_raw = stem.rpartition("__m")
            if not name:
                continue
            mtime_s: int
            size: int | None = None
            ver: int | None = None
            parts = key_raw.split("_")
            if not parts[0].isdigit():
                continue
            mtime_s = int(parts[0])
            if len(parts) == 3 and parts[1].startswith("s") and parts[2].startswith("v"):
                if parts[1][1:].isdigit() and parts[2][1:].isdigit():
                    size = int(parts[1][1:])
                    ver = int(parts[2][1:])
            index.setdefault(name, {})[(mtime_s, size, ver)] = self.dir / entry.name
        self._index = index
        return index

    def _candidates(self, name: str) -> list[Path]:
        """All cached files for ``name``, newest-key last (legacy selection)."""
        if self._index is None:
            self._refresh_index()
        entries = self._index.get(name)  # type: ignore[union-attr]
        if not entries:
            return []
        return [entries[k] for k in sorted(entries)]

    def _select(self, name: str, key: tuple[int, int, int] | None) -> Path | None:
        """Pick the cached file for ``name``; strict mode requires an exact
        key match, legacy mode takes the highest embedded mtime."""
        if self._index is None:
            self._refresh_index()
        entries = self._index.get(name)  # type: ignore[union-attr]
        if not entries:
            return None
        if self.strict:
            return entries.get(key)
        return entries[max(entries)]

    def _lru_insert(self, name: str, df: pd.DataFrame) -> None:
        if name in self._lru:
            self._lru_bytes_used -= self._lru_bytes.get(name, 0)
            self._lru.move_to_end(name)
        self._lru[name] = df
        try:
            nbytes = int(df.memory_usage(deep=True).sum())
        except Exception:  # noqa: BLE001 - budgeting must never break serving
            nbytes = 0
        self._lru_bytes[name] = nbytes
        self._lru_bytes_used += nbytes
        if self._lru_bytes_budget > 0:
            while self._lru_bytes_used > self._lru_bytes_budget and len(self._lru) > 1:
                evicted, _df = self._lru.popitem(last=False)
                self._lru_bytes_used -= self._lru_bytes.pop(evicted, 0)
        elif len(self._lru) > self._lru_size:
            evicted, _df = self._lru.popitem(last=False)
            self._lru_bytes.pop(evicted, None)

    # ----------------------------------------------------------------- api
    def get(self, name: str, key: tuple[int, int, int] | None = None) -> pd.DataFrame | None:
        if name in self._lru and (not self.strict or self._lru_keys.get(name) == key):
            self._lru.move_to_end(name)
            return self._lru[name]
        path = self._select(name, key)
        if path is None:
            return None
        try:
            df = pd.read_parquet(path)
        except Exception as e:  # noqa: BLE001 - corrupt slice: quarantine + miss
            self._quarantine(path, name, e)
            return None
        self._lru_insert(name, df)
        self._lru_keys[name] = key
        return df

    def put(self, name: str, src_key: tuple[int, int, int], df: pd.DataFrame) -> None:
        """Write a slice; ``src_key`` is ``(mtime_ns, size, version)`` in
        strict mode or ``(mtime_seconds, 0, 0)`` in legacy mode."""
        mtime_s, size, ver = src_key
        if self.strict:
            final = self.dir / f"{name}__m{int(mtime_s)}_s{int(size)}_v{int(ver)}.parquet"
        else:
            final = self.dir / f"{name}__m{int(mtime_s)}.parquet"
        if not final.exists():
            tmp = self.dir / f".tmp_{final.name}.{os.getpid()}.parquet"
            df.to_parquet(tmp)
            os.replace(tmp, final)
        # ALWAYS sweep other keys for this name (including other formats
        # written concurrently by workers in a different mode); skipping this
        # on the exists-early-return left up to one stale file per format
        for old in self.dir.glob(f"{name}__m*.parquet"):
            if old != final:
                try:
                    old.unlink()
                except OSError:
                    pass
        if not final.exists():
            # mixed-mode race (2026-09-13): a concurrent writer's sweep can
            # remove our final AFTER our replace, transiently leaving zero
            # files for this name. Content is deterministic from the source,
            # so rewrite once; the next reader/ensure would rebuild anyway,
            # this just keeps the settled state non-empty.
            tmp = self.dir / f".tmp_{final.name}.{os.getpid()}.parquet"
            df.to_parquet(tmp)
            os.replace(tmp, final)
        if self._index is not None:
            # the sweep leaves exactly one file for this name on disk
            key = (int(mtime_s), int(size) if self.strict else None, int(ver) if self.strict else None)
            self._index[name] = {key: final}
        self._lru_insert(name, df)
        self._lru_keys[name] = (int(mtime_s), int(size), int(ver)) if self.strict else None

    def ensure(self, name: str, src_parquet: Path) -> pd.DataFrame | None:
        """Return the cached slice for ``name`` if valid, else rebuild it.

        Strict mode validates the embedded key (mtime_ns, size, algo version)
        against the current source stat, so a rewritten source forces exactly
        one rebuild. Build failures are recorded to the failure log (never
        silently treated as a passed dedup) and still return None, which the
        dedup loop treats as "no slice available".
        """
        stat = src_parquet.stat()
        if self.strict:
            key = (stat.st_mtime_ns, stat.st_size, self.algo_version)
        else:
            key = (int(stat.st_mtime), 0, 0)
        df = self.get(name, key=key if self.strict else None)
        if df is not None:
            return df
        if name in self._refused:
            return None  # known non-matrix source; do not retry this session
        try:
            df = build_monthend_slice(src_parquet)
        except ValueError as e:
            # contract refusal (long-format / duplicated-axis source): record
            # once, skip for this store instance
            self._refused.add(name)
            self._record_failure(
                "slice_build", name, f"{type(e).__name__}: {e} (src={src_parquet})"
            )
            return None
        except Exception as e:  # noqa: BLE001 - recorded, not swallowed
            self._record_failure(
                "slice_build", name, f"{type(e).__name__}: {e} (src={src_parquet})"
            )
            return None
        self.put(name, key, df)
        self.builds += 1
        return df

    def prebuild(self, refs: dict[str, Path]) -> int:
        """Incrementally materialize missing slices; returns how many were built.

        Bulk builds release the arrow allocator every 50 slices: without that,
        a cold 731-slice build exceeded a 2.5 GB cgroup (2026-09-12, three OOM
        kills) even though every individual slice is tiny.
        """
        for name, path in refs.items():
            self.ensure(name, path)
            if self.builds and self.builds % 50 == 0:
                release_arrow_memory()
        release_arrow_memory()
        return self.builds


def forward_returns_path(root: str, holding: int, start: str, end: str) -> Path:
    d = Path(root) / _FORWARD_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"h{holding}_{start}_{end}.parquet"


def compute_forward_returns_vectorized(cb_daily: pd.DataFrame, holding_days: int = 20, tail_fill: str = "last") -> pd.DataFrame:
    """Vectorized drop-in for ``ic_analyzer.compute_forward_returns``.

    Kept in sync with myAKShare's ic_analyzer (2026-09-13 语义 v4): tail_fill
    'last' = legacy drop-then-shift final-close fallback (unchanged); 'nan' =
    calendar-anchored — the target is the bond's close on the holding_days-th
    PANEL-WIDE calendar trading day after T; a missing row or invalid close
    (NaN/<=0) at that calendar day yields NaN instead of silently skipping to
    the next available row. Same row order, O(width) memory instead of a
    list-of-dicts intermediate.
    """
    if tail_fill == "nan":
        return _calendar_forward_returns(cb_daily, holding_days)
    df = cb_daily[["trade_date", "ts_code", "close"]].copy()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    df = df.sort_values(["ts_code", "trade_date"])
    g = df.groupby("ts_code", sort=False)["close"]
    future = g.shift(-holding_days)
    last = g.transform("last")
    fwd = (future.fillna(last) / df["close"] - 1.0) * 100.0
    return pd.DataFrame(
        {
            "trade_date": df["trade_date"].to_numpy(),
            "ts_code": df["ts_code"].to_numpy(),
            f"fwd_ret_{holding_days}d": fwd.to_numpy(),
        }
    )


def _calendar_forward_returns(cb_daily: pd.DataFrame, holding_days: int) -> pd.DataFrame:
    """Calendar-anchored forward returns (mirror of myAKShare 语义 v4).

    fwd(T) = close at panel-calendar position ord(T)+holding_days / close(T).
    Missing row or invalid close (NaN/<=0) at the target calendar day, or an
    incomplete tail, yields NaN (un-evaluable) — never a silent skip to the
    next available row. Two left-merges on (ts_code, calendar ordinal); no
    cartesian expansion. Signal rows require a valid own-day close (row
    coverage identical to the legacy drop-then-shift version).
    """
    import numpy as np

    df = cb_daily[["trade_date", "ts_code", "close"]].copy()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.sort_values(["ts_code", "trade_date"], kind="mergesort")
    cal = np.unique(df["trade_date"].to_numpy())
    ord_map = {d: i for i, d in enumerate(cal)}
    valid = df[df["close"].notna() & (df["close"] > 0)].copy()
    valid["_ord"] = valid["trade_date"].map(ord_map)
    # panel is unique per (ts_code, trade_date); defensive dedup keeps merges
    # from exploding rows if a duplicate ever slips in
    valid = valid.drop_duplicates(["ts_code", "_ord"], keep="last")
    sig = valid.rename(columns={"close": "_base_price"})
    sig["_target_ord"] = sig["_ord"] + holding_days
    out = sig.merge(
        valid[["ts_code", "_ord", "close"]].rename(
            columns={"_ord": "_target_ord", "close": "_target_price"}
        ),
        on=["ts_code", "_target_ord"],
        how="left",
    )
    fwd = (out["_target_price"] / out["_base_price"] - 1.0) * 100.0
    return pd.DataFrame(
        {
            "trade_date": out["trade_date"].to_numpy(),
            "ts_code": out["ts_code"].to_numpy(),
            f"fwd_ret_{holding_days}d": fwd.to_numpy(),
        }
    )


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.stem}.{os.getpid()}.parquet"
    df.to_parquet(tmp)
    os.replace(tmp, path)


def cbdaily_cache_path(root: str, start: str, end: str) -> Path:
    d = Path(root) / _CBDAILY_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"cb_daily_{start}_{end}.parquet"


def source_dir_fingerprint(directory: Path, pattern: str = "*.parquet") -> str:
    """Identity of a raw-source directory: sha256 over the sorted per-file
    (name, size, mtime_ns) tuples (hex, first 16 chars). Used to version the
    cb_daily / forward-return single-file caches so a source refresh
    invalidates them without loading anything.

    2026-09-13 fix: previously (file count, max mtime_ns, total bytes), which
    collided when a non-newest file was rewritten with the same size — its
    mtime stayed under the directory max and the fingerprint did not change.
    The per-file form catches every rewrite that updates mtime (the normal
    case). A rewrite that deliberately PRESERVES mtime (cp -p / rsync -a /
    touch -r) is still invisible; bump the relevant semantics version in that
    case.
    """
    import hashlib

    h = hashlib.sha256()
    entries = []
    for entry in os.scandir(directory):
        if not entry.name.endswith(pattern[1:]) or entry.name.startswith(".tmp_"):
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        entries.append((entry.name, st.st_size, st.st_mtime_ns))
    for name, size, mtime_ns in sorted(entries):
        h.update(f"{name}\t{size}\t{mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def versioned_cache_path(
    root: str, subdir: str, base_name: str, fingerprint: str, version: int = 0
) -> Path:
    """Path for a single-file shared cache whose inputs are summarized by
    ``fingerprint`` (see source_dir_fingerprint) and whose semantics are
    identified by ``version``; both are embedded in the filename so changed
    inputs or a semantics bump never reuse a stale cache."""
    d = Path(root) / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{base_name}__f{fingerprint}_v{int(version)}.parquet"
