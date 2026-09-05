# -*- coding: utf-8 -*-
"""End-to-end smoke test for the 2026-09-05 P0 fixes (D1/D2/D3).

Runs INSIDE the dev container (docker compose run rdagent python
rdagent/scenarios/cb_factor/_smoke_test.py). All outputs go to sandbox dirs
under git_ignore_folder; the real warehouse must stay untouched (asserted).

Case 1 (reject branch): re-evaluate the known 0.9998 twin
`call_zone_upvolume_overhang` against the warehouse -> must be flagged
REDUNDANT with conversion_supply_absorb, quarantined to the rejected dir,
never written to the warehouse, and carry the tier1 residual-IC metrics.
Case 2 (accept branch): raise the threshold to an impossible value and
re-evaluate a normal factor -> must land in the trial output dir.
"""

import json
import os

# sandbox overrides MUST be set before importing the scenario settings
os.environ["CB_FACTOR_FACTOR_OUTPUT_PATH"] = "/app/RD-Agent/git_ignore_folder/smoke_out"
os.environ["CB_FACTOR_REJECTED_OUTPUT_PATH"] = "/app/RD-Agent/git_ignore_folder/smoke_rej"
os.environ["CB_FACTOR_EVAL_SCRATCH_PATH"] = "/app/RD-Agent/git_ignore_folder/smoke_scratch"

from pathlib import Path

import pandas as pd

from rdagent.scenarios.cb_factor.runner import CBFactorRunner

REPORT_KEYS = [
    "factor", "IC_mean", "ICIR", "n_months",
    "tier1_ic_mean", "tier1_ic_t", "tier1_icir", "tier1_n_months",
    "tier1_retention", "tier1_absorbed",
    "max_abs_corr", "closest_factor", "is_redundant", "rejected", "output_path",
]


def load_vals(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "trade_date" not in df.columns:
        df = df.reset_index()
    return df.melt(
        id_vars="trade_date", var_name="ts_code", value_name="factor_value"
    ).dropna(subset=["factor_value"])


def warehouse_signature(path: Path) -> tuple:
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


runner = CBFactorRunner(None)
print("output_dir :", runner.output_dir)
print("factor_dir :", runner.factor_dir)
print("threshold  :", runner.setting.redundancy_threshold)

# ---------------- case 1: known twin must be rejected and quarantined -------
twin_path = runner.factor_dir / "call_zone_upvolume_overhang.parquet"
sig_before = warehouse_signature(twin_path)

m1 = runner._evaluate_factor("call_zone_upvolume_overhang", load_vals(twin_path))
print("\n== case 1 (twin, expect REDUNDANT) ==")
print(json.dumps({k: m1.get(k) for k in REPORT_KEYS}, ensure_ascii=False, default=str, indent=1))

assert m1.get("is_redundant") is True, "twin was not flagged redundant"
assert m1.get("closest_factor") == "conversion_supply_absorb", m1.get("closest_factor")
assert "smoke_rej" in str(m1.get("output_path")), m1.get("output_path")
assert (Path(m1["output_path"])).exists(), "quarantined parquet missing"
assert warehouse_signature(twin_path) == sig_before, "warehouse file was touched!"
assert m1.get("tier1_ic_mean") is not None, "tier1 metrics missing"
print("case 1 OK: quarantined, warehouse untouched, tier1 present")

# ---------------- case 2: impossible threshold -> accept branch -------------
runner.setting.redundancy_threshold = 1.5  # pydantic attr; nothing can exceed
probe_path = runner.factor_dir / "cb_eq_val_interact_res20d.parquet"
sig2_before = warehouse_signature(probe_path)

m2 = runner._evaluate_factor("cb_eq_val_interact_res20d", load_vals(probe_path))
print("\n== case 2 (threshold=1.5, expect ACCEPT) ==")
print(json.dumps({k: m2.get(k) for k in REPORT_KEYS}, ensure_ascii=False, default=str, indent=1))

assert m2.get("is_redundant") is False, m2.get("closest_factor")
assert m2.get("rejected") is None
assert "smoke_out" in str(m2.get("output_path")), m2.get("output_path")
assert Path(m2["output_path"]).exists()
assert warehouse_signature(probe_path) == sig2_before, "warehouse file was touched!"
print("case 2 OK: accepted into trial output, warehouse untouched")

print("\nSMOKE PASSED")
