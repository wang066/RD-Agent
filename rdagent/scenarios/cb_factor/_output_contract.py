"""Deterministic output-contract validation and static future-data scan.

2026-09-12 batch-2. Applied to EVERY factor frame entering evaluation
(both execution paths: workspace result.h5 and the RLIMIT subprocess), so a
malformed output becomes an explicit DATA_INVALID engineering state instead
of feeding garbage into IC/dedup or landing in the factor repository.

`validate_factor_frame` is pure pandas/numpy with fixed rules:
- required columns trade_date / ts_code / factor_value;
- trade_date integer-like within [start_date, end_date]; ts_code non-null;
- factor_value numeric-coercible, at least one finite value, and the finite
  subset must be non-degenerate (not a single constant across the window);
- (trade_date, ts_code) unique;
- non-empty.

`static_future_scan` flags constructions that cannot be point-in-time safe in
a backward-looking factor: negative shifts, backward fills, centered rolling
windows. Static hits are heuristics (suspicion, not proof) — they combine
with the prefix recompute in the runner: a static hit whose prefix recompute
is clean stays DIAGNOSTIC_NOTED; a prefix mismatch is DATA_INVALID.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def validate_factor_frame(
    vals: pd.DataFrame, *, start_date: int, end_date: int
) -> tuple[bool, str]:
    """Return (ok, reason). reason is "" when ok, human-readable otherwise."""
    if not isinstance(vals, pd.DataFrame) or vals.empty:
        return False, "empty or non-DataFrame output"
    missing = [c for c in ("trade_date", "ts_code", "factor_value") if c not in vals.columns]
    if missing:
        return False, f"missing required columns {missing} (three-column contract)"
    dates = pd.to_numeric(vals["trade_date"], errors="coerce")
    if dates.isna().any():
        return False, "trade_date contains non-numeric values"
    d_min, d_max = int(dates.min()), int(dates.max())
    if d_min < int(start_date) or d_max > int(end_date):
        return False, f"trade_date range [{d_min},{d_max}] outside window [{start_date},{end_date}]"
    if vals["ts_code"].isna().any():
        return False, "ts_code contains nulls"
    fv = pd.to_numeric(vals["factor_value"], errors="coerce")
    if fv.notna().sum() == 0:
        return False, "factor_value has no numeric values (all-NaN or non-numeric)"
    if not np.isfinite(fv.dropna().to_numpy(dtype=float)).all():
        return False, "factor_value contains non-finite values (inf)"
    finite = fv.dropna()
    if finite.nunique() <= 1:
        return False, f"factor_value is constant ({finite.iloc[0]!r}); not a factor"
    dup = vals.duplicated(subset=["trade_date", "ts_code"]).sum()
    if dup:
        return False, f"{int(dup)} duplicated (trade_date, ts_code) keys"
    return True, ""


_STATIC_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\.shift\s*\(\s*-", "negative shift (uses future rows)"),
    (r"\bbfill\s*\(", "backward fill (propagates future values)"),
    (r"\bfill_method\s*=\s*['\"]bfill", "backward fill via fill_method"),
    (r"rolling\s*\([^)]*center\s*=\s*True", "centered rolling window (uses future rows)"),
)


def static_future_scan(code: str | None) -> list[str]:
    """Cheap textual scan of generated factor.py for non-PIT constructions.

    Returns human-readable findings; empty list when clean. Line comments
    are not stripped on purpose: generated factor code is data, not prose,
    and a commented-out shift(-k) is worth a second look anyway.
    """
    if not code:
        return []
    findings: list[str] = []
    for pattern, label in _STATIC_PATTERNS:
        m = re.search(pattern, code)
        if m:
            findings.append(f"{label}: '{m.group(0)}'")
    return findings
