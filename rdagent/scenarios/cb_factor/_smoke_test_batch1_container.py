# -*- coding: utf-8 -*-
"""In-container smoke for the 2026-09-12 batch-1 runner integration.

Runs INSIDE the dev container (docker compose run --rm rdagent python
rdagent/scenarios/cb_factor/_smoke_test_batch1_container.py). Everything is
sandboxed under git_ignore_folder/batch1_smoke: a MINI warehouse (the known
0.9998 twin, its dedup target, the ten tier1 exposures and a filler set), a
sandbox shared cache and sandbox output dirs. The real warehouse, the real
shared cache and the four live workers are never touched.

Checks:
1. real /proc RSS sampling works (run_with_watch sees a 300 MB child);
2. dedup parity: _evaluate_factor on the known twin with batch-1 flags OFF
   must equal flags ON (strict keys + single-pass + byte LRU) for every
   dedup and IC metric, and still flag REDUNDANT/quarantine;
3. strict cache artifacts exist (v2 slice names, fingerprinted single-file
   caches) and heavy_metrics.jsonl carries eval rows with a real RSS peak.
"""

import os
import sys

SB = "/app/RD-Agent/git_ignore_folder/batch1_smoke"
os.environ["CB_FACTOR_FACTOR_WAREHOUSE_PATH"] = f"{SB}/warehouse"
os.environ["CB_FACTOR_FACTOR_OUTPUT_PATH"] = f"{SB}/out"
os.environ["CB_FACTOR_REJECTED_OUTPUT_PATH"] = f"{SB}/rej"
os.environ["CB_FACTOR_EVAL_SCRATCH_PATH"] = f"{SB}/scratch"
os.environ["CB_FACTOR_SHARED_CACHE_ROOT"] = f"{SB}/cache"
os.environ["CB_FACTOR_HEAVY_SLOTS"] = "2"
os.environ["CB_FACTOR_HEAVY_SLOT_TTL_S"] = "120"
os.environ["CB_FACTOR_EVAL_RSS_LIMIT_GB"] = "6"  # wired, deliberately non-killing

import json
import shutil
from pathlib import Path

import pandas as pd

REAL_WH = Path("/app/myAKShare/data_storage/warehouse/factors/convertible_bond")
SBP = Path(SB)

# ---------------- build the sandbox mini warehouse ----------------
EXPOSURES = (
    "double_low,premium_rt,absolute_price,momentum_20d,cb_volatility_20d,"
    "turnover_ratio,remain_mkt_value,years_to_maturity,delta,stock_pe_ttm"
).split(",")
TWIN = "call_zone_upvolume_overhang"
TWIN_TARGET = "conversion_supply_absorb"

mini_wh = SBP / "warehouse"
if mini_wh.exists():
    shutil.rmtree(mini_wh)
mini_wh.mkdir(parents=True)
wanted = [TWIN, TWIN_TARGET] + EXPOSURES
filler = sorted(p.stem for p in REAL_WH.glob("*.parquet") if p.stem not in wanted)[:15]
for name in wanted + filler:
    src = REAL_WH / f"{name}.parquet"
    if src.exists():
        shutil.copy2(src, mini_wh / f"{name}.parquet")
print(f"mini warehouse: {len(list(mini_wh.glob('*.parquet')))} factors")

from rdagent.scenarios.cb_factor import _heavy_slots as hs
from rdagent.scenarios.cb_factor.runner import CBFactorRunner


def load_vals(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "trade_date" not in df.columns:
        df = df.reset_index()
    return df.melt(
        id_vars="trade_date", var_name="ts_code", value_name="factor_value"
    ).dropna(subset=["factor_value"])


# ---------------- 1. real /proc RSS sampling ----------------
r = hs.run_with_watch(
    [sys.executable, "-c", "x = bytearray(300 * 1024 * 1024)\nimport time\ntime.sleep(3)"],
    timeout=30,
    poll_s=0.3,
)
assert r["returncode"] == 0, r
assert r["peak_rss_bytes"] and r["peak_rss_bytes"] > 200 * 1024**2, r["peak_rss_bytes"]
print(f"/proc RSS sampling OK: child peak {r['peak_rss_bytes']/1024**3:.2f} GB")

# ---------------- 2. dedup parity: flags OFF vs flags ON ----------------
runner = CBFactorRunner(None)
twin_path = mini_wh / f"{TWIN}.parquet"
sig_before = (twin_path.stat().st_mtime_ns, twin_path.stat().st_size)

m1 = runner._evaluate_factor(TWIN, load_vals(twin_path))
assert m1.get("is_redundant") is True, m1.get("closest_factor")
assert m1.get("closest_factor") == TWIN_TARGET, m1.get("closest_factor")
assert "batch1_smoke" in str(m1.get("output_path")), m1.get("output_path")
print(f"legacy flags: REDUNDANT with {TWIN_TARGET}, mean|corr|={m1['max_abs_corr']}")

runner.setting.cache_strict = True
runner.setting.dedup_single_pass = True
runner.setting.cache_lru_bytes = 64.0
m2 = runner._evaluate_factor(TWIN, load_vals(twin_path))
assert m2.get("is_redundant") is True, m2.get("closest_factor")
assert m2.get("closest_factor") == TWIN_TARGET, m2.get("closest_factor")

COMPARE = [
    "IC_mean", "ICIR", "n_months", "IC_win_rate",
    "tier1_ic_mean", "tier1_ic_t", "tier1_icir", "tier1_n_months",
    "tier1_retention", "max_abs_corr",
]
for k in COMPARE:
    v1, v2 = m1.get(k), m2.get(k)
    if v1 is None or v2 is None:
        assert v1 is None and v2 is None, f"{k}: {v1} vs {v2}"
    else:
        assert abs(float(v1) - float(v2)) < 1e-9, f"{k}: {v1} vs {v2}"
print("dedup parity OK: flags OFF == flags ON for", len(COMPARE), "metrics")

assert (twin_path.stat().st_mtime_ns, twin_path.stat().st_size) == sig_before, "warehouse touched!"

# ---------------- 3. strict cache artifacts + heavy metrics ----------------
v2_slices = list((SBP / "cache" / "monthend").glob("*__m*_s*_v*.parquet"))
assert v2_slices, "no v2-keyed slices written in strict mode"
fp_panels = [p for p in (SBP / "cache").rglob("*__f*.parquet")]
assert fp_panels, "no fingerprinted cb_daily/forward cache written in strict mode"
print(f"strict artifacts OK: {len(v2_slices)} v2 slices, {len(fp_panels)} fingerprinted panels")

metrics = [json.loads(l) for l in (SBP / "cache" / "heavy_metrics.jsonl").read_text().splitlines()]
eval_rows = [m for m in metrics if m["kind"] == "eval"]
assert len(eval_rows) >= 2, "heavy metrics missing eval rows"
assert any((m.get("peak_rss_gb") or 0) > 0.1 for m in eval_rows), eval_rows
print(f"heavy metrics OK: {len(eval_rows)} eval rows, peak RSS up to "
      f"{max(m['peak_rss_gb'] or 0 for m in eval_rows):.2f} GB")

print("\nBATCH-1 CONTAINER SMOKE PASSED")
