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
- filenames embed the source parquet mtime (``name__m<epoch>.parquet``) so a
  rewritten warehouse file invalidates only its own slice;
- an instance-level bounded LRU keeps hot slices in memory (default 256
  entries ~= ~50 MB) instead of the whole warehouse.

The shared root defaults to the project tree
(``data_storage/cache/rdagent_cb``) so slices survive container rebuilds and
are inspectable from the host. It MUST NOT live inside the warehouse factor
directory itself: ``CBFactorRunner._reference_dirs`` globs ``*.parquet`` there.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

_MONTHEND_DIR = "monthend"
_FORWARD_DIR = "forward_returns"
_CBDAILY_DIR = "cb_daily"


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

    def __init__(self, root: str, lru_size: int = 256) -> None:
        self.dir = Path(root) / _MONTHEND_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lru: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._lru_size = lru_size
        # Directory index: one scandir pass instead of one glob per factor name
        # (the shared mount is FUSE-backed; per-name globs over ~730 entries
        # would cost hundreds of directory scans per redundancy check).
        self._index: dict[str, Path] | None = None

    def _refresh_index(self) -> dict[str, Path]:
        best: dict[str, tuple[int, Path]] = {}
        for entry in os.scandir(self.dir):
            if not entry.name.endswith(".parquet") or entry.name.startswith(".tmp_"):
                continue
            stem = entry.name[: -len(".parquet")]
            if "__m" not in stem:
                continue
            name, _, mtime_s = stem.rpartition("__m")
            if not name or not mtime_s.isdigit():
                continue
            mtime = int(mtime_s)
            cur = best.get(name)
            if cur is None or mtime > cur[0]:
                best[name] = (mtime, self.dir / entry.name)
        self._index = {name: p for name, (_, p) in best.items()}
        return self._index

    def _candidates(self, name: str) -> list[Path]:
        if self._index is None:
            self._refresh_index()
        p = self._index.get(name)  # type: ignore[union-attr]
        return [p] if p is not None else []

    def get(self, name: str) -> pd.DataFrame | None:
        if name in self._lru:
            self._lru.move_to_end(name)
            return self._lru[name]
        cands = self._candidates(name)
        if not cands:
            return None
        df = pd.read_parquet(cands[-1])
        self._lru[name] = df
        if len(self._lru) > self._lru_size:
            self._lru.popitem(last=False)
        return df

    def put(self, name: str, src_mtime: int, df: pd.DataFrame) -> None:
        final = self.dir / f"{name}__m{int(src_mtime)}.parquet"
        if final.exists():
            return
        tmp = self.dir / f".tmp_{name}__m{int(src_mtime)}.{os.getpid()}.parquet"
        df.to_parquet(tmp)
        os.replace(tmp, final)
        for old in self._candidates(name):
            if old != final:
                try:
                    old.unlink()
                except OSError:
                    pass
        if self._index is not None:
            self._index[name] = final
        self._lru[name] = df
        if len(self._lru) > self._lru_size:
            self._lru.popitem(last=False)

    def ensure(self, name: str, src_parquet: Path) -> pd.DataFrame | None:
        df = self.get(name)
        if df is not None:
            return df
        try:
            df = build_monthend_slice(src_parquet)
        except Exception:
            return None
        self.put(name, int(src_parquet.stat().st_mtime), df)
        return df

    def prebuild(self, refs: dict[str, Path]) -> int:
        """Incrementally materialize missing slices; returns how many were built."""
        built = 0
        for name, path in refs.items():
            if self.get(name) is None and self.ensure(name, path) is not None:
                built += 1
        return built


def forward_returns_path(root: str, holding: int, start: str, end: str) -> Path:
    d = Path(root) / _FORWARD_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"h{holding}_{start}_{end}.parquet"


def compute_forward_returns_vectorized(cb_daily: pd.DataFrame, holding_days: int = 20) -> pd.DataFrame:
    """Vectorized drop-in for ``ic_analyzer.compute_forward_returns``.

    Same semantics (delisted/ended series fall back to the last available
    close), same row order, but O(width) memory instead of a list-of-dicts
    intermediate that was ~5-10x the final frame on the ~685k-row panel.
    """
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


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.stem}.{os.getpid()}.parquet"
    df.to_parquet(tmp)
    os.replace(tmp, path)


def cbdaily_cache_path(root: str, start: str, end: str) -> Path:
    d = Path(root) / _CBDAILY_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"cb_daily_{start}_{end}.parquet"
