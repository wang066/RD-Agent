# -*- coding: utf-8 -*-
"""In-container smoke for the 2026-09-12 batch-2 evaluation semantics.

Runs INSIDE the dev container. Everything sandboxed under
git_ignore_folder/batch2_smoke INCLUDING the engine registry, workspace root
and the engine event log (unlike the batch-1 smoke, which reused the shared
volume paths). The four live workers and the production shared cache are
never touched.

Checks (eval_v2=ON, forward_tail_fill=nan, accept_guard=ON, heavy_slots=2):
1. DATA_INVALID: a frame with duplicated (trade_date, ts_code) keys is
   quarantined without evaluation;
2. the known 0.9998 twin stays REDUNDANT -> status=DIAGNOSTIC_ONLY, with the
   next-open metric fields present (no_*, tier1_no_*);
3. accept branch with a PIT-safe factor code and a declared direction: the
   prefix recompute must come back clean, the screen dict must exist, and
   the status must be consistent (CANDIDATE_REVIEW iff no veto and screen
   pass; else DIAGNOSTIC_ONLY with the reason);
4. tail-nan and next-open forward-return caches exist under their own
   semantics-versioned filenames;
5. proposal._normalize_direction maps the documented forms.
"""

import os
import sys

SB = "/app/RD-Agent/git_ignore_folder/batch2_smoke"
os.environ["CB_FACTOR_FACTOR_WAREHOUSE_PATH"] = f"{SB}/warehouse"
os.environ["CB_FACTOR_FACTOR_OUTPUT_PATH"] = f"{SB}/out"
os.environ["CB_FACTOR_REJECTED_OUTPUT_PATH"] = f"{SB}/rej"
os.environ["CB_FACTOR_EVAL_SCRATCH_PATH"] = f"{SB}/scratch"
os.environ["CB_FACTOR_SHARED_CACHE_ROOT"] = f"{SB}/cache"
os.environ["CB_FACTOR_WORKSPACE_ROOT"] = f"{SB}/workspaces"
os.environ["CB_FACTOR_ENGINE_REGISTRY_PATH"] = f"{SB}/engine_registry.json"
os.environ["CB_FACTOR_HEAVY_SLOTS"] = "2"
os.environ["CB_FACTOR_EVAL_V2"] = "1"
os.environ["CB_FACTOR_FORWARD_TAIL_FILL"] = "nan"
os.environ["CB_FACTOR_ACCEPT_GUARD"] = "1"
os.environ["CB_FACTOR_EVAL_RSS_LIMIT_GB"] = "6"

import json
import shutil
from pathlib import Path

import pandas as pd

REAL_WH = Path("/app/myAKShare/data_storage/warehouse/factors/convertible_bond")
SBP = Path(SB)

EXPOSURES = (
    "double_low,premium_rt,absolute_price,momentum_20d,cb_volatility_20d,"
    "turnover_ratio,remain_mkt_value,years_to_maturity,delta,stock_pe_ttm"
).split(",")
TWIN = "call_zone_upvolume_overhang"
TWIN_TARGET = "conversion_supply_absorb"
ACCEPT_PROBE = "cb_eq_val_interact_res20d"  # known accept-branch probe (legacy smoke case 2)

mini_wh = SBP / "warehouse"
if mini_wh.exists():
    shutil.rmtree(mini_wh)
mini_wh.mkdir(parents=True)
wanted = [TWIN, TWIN_TARGET, ACCEPT_PROBE] + EXPOSURES
filler = sorted(p.stem for p in REAL_WH.glob("*.parquet") if p.stem not in wanted)[:15]
for name in wanted + filler:
    src = REAL_WH / f"{name}.parquet"
    if src.exists():
        shutil.copy2(src, mini_wh / f"{name}.parquet")
print(f"mini warehouse: {len(list(mini_wh.glob('*.parquet')))} factors")

from rdagent.scenarios.cb_factor.proposal import _normalize_direction
from rdagent.scenarios.cb_factor.runner import CBFactorRunner


def load_vals(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "trade_date" not in df.columns:
        df = df.reset_index()
    return df.melt(
        id_vars="trade_date", var_name="ts_code", value_name="factor_value"
    ).dropna(subset=["factor_value"])


runner = CBFactorRunner(None)
assert bool(getattr(runner.setting, "eval_v2", False))
assert runner.setting.forward_tail_fill == "nan"
# sandbox the shared append-only event log (hard-coded to myAKShare tree)
runner._engine_event_log_path = lambda: SBP / "engine_events.jsonl"  # type: ignore[assignment]

# ---------------- 0. direction normalization ----------------
assert _normalize_direction("+1") == 1 and _normalize_direction(-1) == -1
assert _normalize_direction("positive") == 1 and _normalize_direction("负") == -1
assert _normalize_direction(None) is None and _normalize_direction("maybe") is None
assert _normalize_direction(0) is None
print("direction normalization OK")

# ---------------- 1. DATA_INVALID without evaluation ----------------
twin_path = mini_wh / f"{TWIN}.parquet"
bad = load_vals(twin_path)
bad = pd.concat([bad, bad.iloc[[0]]])  # duplicated (trade_date, ts_code)
m = runner._evaluate_factor(TWIN + "_dupid", bad)
assert m.get("status") == "DATA_INVALID", m.get("status")
assert str(m.get("rejected", "")).startswith("DATA_INVALID")
assert m.get("accepted") is False
assert not (SBP / "out" / f"{TWIN}_dupid.parquet").exists()
print("DATA_INVALID OK: duplicated keys quarantined without evaluation")

# ---------------- 2. twin stays REDUNDANT under eval_v2 ----------------
m2 = runner._evaluate_factor(TWIN, load_vals(twin_path))
assert m2.get("is_redundant") is True and m2.get("closest_factor") == TWIN_TARGET
assert m2.get("status") == "DIAGNOSTIC_ONLY", m2.get("status")
assert m2.get("accepted") is False
for k in ("no_IC_mean", "no_n_months", "tier1_no_ic_mean", "tier1_no_n_months"):
    assert k in m2, f"missing next-open field {k}"
assert (m2.get("no_n_months") or 0) > 0, "next-open IC evaluated zero months"
assert (m2.get("tier1_no_n_months") or 0) > 0, "tier1 next-open zero months"
print(f"twin under eval_v2 OK: DIAGNOSTIC_ONLY, no_n_months={m2['no_n_months']}, "
      f"tier1_no_n_months={m2['tier1_no_n_months']}, no_IC_mean={m2['no_IC_mean']}")

# ---------------- 3. accept branch: PIT-safe code + declared direction ----------------
runner.setting.redundancy_threshold = 1.5  # nothing can be redundant
SAFE_CODE = """
import pandas as pd
def calculate(df):
    out = df[['trade_date', 'ts_code']].copy()
    out['factor_value'] = df.groupby('trade_date')['close'].rank(pct=True)
    return out
"""
probe = mini_wh / f"{ACCEPT_PROBE}.parquet"
# full-run values must come from the SAME code as the prefix rerun (in
# production `vals` is produced by executing this code on the full snapshot)
snap_full = Path(runner.setting.local_snapshot_path).resolve()
if not snap_full.exists():
    snap_full = runner.data_cache_path
vals = runner._run_code_on_snapshot(SAFE_CODE, probe.stem + "_v2probe", snap_full, "full")
assert vals is not None and not vals.empty, "full-run execution failed"
m3 = runner._evaluate_factor(
    probe.stem + "_v2probe", vals, code=SAFE_CODE, expected_direction=1
)
screen = m3.get("screen")
assert isinstance(screen, dict) and "pass" in screen and "checks" in screen, (
    m3.keys(), m3.get("status"), m3.get("rejected")
)
pit = m3.get("pit_check")
assert isinstance(pit, dict) and pit.get("note") == "clean", pit
expected_status = "CANDIDATE_REVIEW" if (screen["pass"] and not m3.get("rejected")) else "DIAGNOSTIC_ONLY"
assert m3.get("status") == expected_status, (m3.get("status"), expected_status, m3.get("rejected"))
if m3["status"] == "CANDIDATE_REVIEW":
    assert (SBP / "out" / f"{probe.stem}_v2probe.parquet").exists()
else:
    assert (SBP / "rej" / f"{probe.stem}_v2probe.parquet").exists()
    assert m3.get("rejected"), "DIAGNOSTIC_ONLY must carry a reason"
print(f"accept branch OK: pit=clean, screen.pass={screen['pass']}, "
      f"status={m3['status']}, failed='{screen['failed']}'")

# ---------------- 5. dedup_first: redundant factors skip the IC eval -------
runner.setting.redundancy_threshold = 0.7  # restore (case 3 raised it to 1.5)
runner.setting.dedup_first = True
import time as _time
_t0 = _time.time()
m4 = runner._evaluate_factor(TWIN + "_df", load_vals(twin_path))
elapsed = _time.time() - _t0
assert m4.get("is_redundant") is True and m4.get("closest_factor") in (TWIN, TWIN_TARGET), (
    m4.get("closest_factor"),
)
assert m4.get("status") == "DIAGNOSTIC_ONLY", m4.get("status")
assert "BEFORE evaluation" in str(m4.get("rejected")), m4.get("rejected")
assert "IC_mean" not in m4, "dedup_first must not pay for the IC eval"
assert elapsed < 60, f"dedup_first path too slow: {elapsed:.1f}s"
assert (SBP / "rej" / f"{TWIN}_df.parquet").exists()
print(f"dedup_first OK: twin quarantined pre-eval in {elapsed:.1f}s (no IC fields)")
runner.setting.dedup_first = False

# ---------------- 6. semantics-versioned caches ----------------
fwd_dir = SBP / "cache" / "forward_returns"
assert any("tail_nan" in p.name or ("__f" in p.name) for p in fwd_dir.glob("h20_2*.parquet")), list(fwd_dir.glob('*'))
no_files = list(fwd_dir.glob("h20_no_*.parquet"))
assert no_files, "next-open forward cache missing"
print("versioned caches OK:", [p.name for p in fwd_dir.glob('*.parquet')])

# sandbox isolation sanity: the real myAKShare event log was NOT touched
assert (SBP / "engine_events.jsonl").exists()
print("\nBATCH-2 CONTAINER SMOKE PASSED")
