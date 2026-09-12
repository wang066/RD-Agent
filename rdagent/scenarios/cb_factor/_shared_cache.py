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


def _month_end_set(dates: "pd.Series[int]") -> set[int]:
    """Month-end trade dates present in ``dates`` (same rule as runner)."""
    return set(dates.groupby(dates // 100).max().tolist())


def build_monthend_slice(src_parquet: Path) -> pd.DataFrame:
    """Extract month-end rows from one warehouse parquet as float32 matrix.

    Predicate pushdown: only the trade_date column is decoded first; the full
    read then filters to month-end rows, so the transient footprint is the
    slice itself, not the whole daily matrix.
    """
    dates = pq.read_table(src_parquet, columns=["trade_date"]).column("trade_date").to_pylist()
    me = _month_end_set(pd.Series(dates, dtype="int64"))
    table = pq.read_table(src_parquet, filters=[("trade_date", "in", sorted(me))])
    df = table.to_pandas()
    if "trade_date" in df.columns:
        df = df.set_index("trade_date")
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = df.index.astype(int)
    me_in_index = _month_end_set(pd.Series(df.index.values, dtype="int64"))
    df = df.loc[[d for d in df.index if d in me_in_index]]
    return df.sort_index().astype("float32")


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
        try:
            df = build_monthend_slice(src_parquet)
        except Exception as e:  # noqa: BLE001 - recorded, not swallowed
            self._record_failure(
                "slice_build", name, f"{type(e).__name__}: {e} (src={src_parquet})"
            )
            return None
        self.put(name, key, df)
        self.builds += 1
        return df

    def prebuild(self, refs: dict[str, Path]) -> int:
        """Incrementally materialize missing slices; returns how many were built."""
        for name, path in refs.items():
            self.ensure(name, path)
        return self.builds


def forward_returns_path(root: str, holding: int, start: str, end: str) -> Path:
    d = Path(root) / _FORWARD_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"h{holding}_{start}_{end}.parquet"


def compute_forward_returns_vectorized(cb_daily: pd.DataFrame, holding_days: int = 20, tail_fill: str = "last") -> pd.DataFrame:
    """Vectorized drop-in for ``ic_analyzer.compute_forward_returns``.

    Same semantics (tail_fill 'last' = legacy final-close fallback, 'nan' =
    incomplete holding periods un-evaluable; batch-2), same row order, but
    O(width) memory instead of a list-of-dicts intermediate that was ~5-10x
    the final frame on the ~685k-row panel. Kept in sync with myAKShare's
    ic_analyzer by shared_cache_parity_check / forward_returns_v3_parity_check.
    """
    df = cb_daily[["trade_date", "ts_code", "close"]].copy()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    df = df.sort_values(["ts_code", "trade_date"])
    g = df.groupby("ts_code", sort=False)["close"]
    future = g.shift(-holding_days)
    if tail_fill == "nan":
        fwd = (future / df["close"] - 1.0) * 100.0
    else:
        last = g.transform("last")
        fwd = (future.fillna(last) / df["close"] - 1.0) * 100.0
    return pd.DataFrame(
        {
            "trade_date": df["trade_date"].to_numpy(),
            "ts_code": df["ts_code"].to_numpy(),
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


def source_dir_fingerprint(directory: Path, pattern: str = "*.parquet") -> tuple[int, int, int]:
    """Cheap identity of a raw-source directory: (file count, max mtime_ns,
    total bytes). Used to version the cb_daily / forward-return single-file
    caches so a source refresh invalidates them without loading anything."""
    n_files = 0
    max_mtime = 0
    total = 0
    for entry in os.scandir(directory):
        if not entry.name.endswith(pattern[1:]) or entry.name.startswith(".tmp_"):
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        n_files += 1
        max_mtime = max(max_mtime, st.st_mtime_ns)
        total += st.st_size
    return (n_files, max_mtime, total)


def versioned_cache_path(root: str, subdir: str, base_name: str, fingerprint: tuple[int, int, int]) -> Path:
    """Path for a single-file shared cache whose inputs are summarized by
    ``fingerprint`` (see source_dir_fingerprint); the fingerprint is embedded
    in the filename so changed inputs never reuse a stale cache."""
    d = Path(root) / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{base_name}__f{fingerprint[0]}_{fingerprint[1]}_{fingerprint[2]}.parquet"
