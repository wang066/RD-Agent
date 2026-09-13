# -*- coding: utf-8 -*-
"""Offline acceptance for the 2026-09-12 optimization batches (batch-4 gate).

Runs INSIDE a memory-capped isolated container. Reads the REAL warehouse
read-only (as the dedup reference set, minus the sampled candidates) and
writes ONLY to a sandbox (output/rejected/scratch/cache).

What it measures, on a FIXED sample of real warehouse factors:
- config A = legacy order (evaluate, then dedup);
- config B = optimized (cache_strict + dedup_single_pass + dedup_first +
  heavy_slots=2; eval_v2 OFF so IC semantics are identical and verdicts are
  comparable);
and asserts the two configs agree EXACTLY on every dedup verdict
(is_redundant / closest_factor / max_abs_corr) and on all IC metrics for the
factors that reach evaluation - i.e. the optimization moves cost, not口径.

Also reports: eval-subprocess invocations saved, wall time saved, and the
REAL eval RSS peak distribution from heavy_metrics.jsonl (calibration input
for CB_FACTOR_EVAL_RSS_LIMIT_GB).

Usage (host):
  docker run --rm --memory 6g --memory-swap 6g -v ...:/app/myAKShare \
    -w /app/RD-Agent rdagent:dev python rdagent/scenarios/cb_factor/_acceptance_batch4.py
"""

import os

SB = "/app/RD-Agent/git_ignore_folder/batch4_acceptance"
os.environ["CB_FACTOR_FACTOR_OUTPUT_PATH"] = f"{SB}/out"
os.environ["CB_FACTOR_REJECTED_OUTPUT_PATH"] = f"{SB}/rej"
os.environ["CB_FACTOR_EVAL_SCRATCH_PATH"] = f"{SB}/scratch"
os.environ["CB_FACTOR_SHARED_CACHE_ROOT"] = f"{SB}/cache"
os.environ["CB_FACTOR_WORKSPACE_ROOT"] = f"{SB}/workspaces"
os.environ["CB_FACTOR_ENGINE_REGISTRY_PATH"] = f"{SB}/engine_registry.json"
os.environ["CB_FACTOR_EVAL_RSS_LIMIT_GB"] = "0"  # measure, do not kill

import json
import sys
import time
from pathlib import Path

import pandas as pd

REAL_WH = Path("/app/myAKShare/data_storage/warehouse/factors/convertible_bond")
SBP = Path(SB)
SBP.mkdir(parents=True, exist_ok=True)

from rdagent.scenarios.cb_factor.runner import CBFactorRunner

# ---- fixed sample: deterministic mix mirroring the real loop population ----
# The mining loop's candidates are (per batch6-9 evidence) mostly near-clones
# of existing factors (same-axis twins 0.93-0.9998) plus a minority of
# genuinely different constructions. Comparing warehouse factors against the
# warehouse would make every candidate a 1.0 self-match, so build the sample
# deterministically: 7 near-clones (rank + tiny noise) + sign-flip + 2
# independent probes.
import numpy as np

BAD = {"research_universe_clean", "research_universe_shadow_20260822_winner",
       "research_universe_shadow_20260822_winner_s28"}  # non-factor artifacts
# (2026-09-13: these three, plus long-format rating/maturity.parquet, were
# relocated OUT of the factor warehouse by the host — see myAKShare
# data_storage/exploration/warehouse_relocated_non_factor_20260913/ and
# warehouse/cb_misc_sources/. The exclusions above are kept for history and
# are no-ops against the now-clean warehouse.)
files = sorted(p for p in REAL_WH.glob("*.parquet"))
usable = [p for p in files if p.stem not in BAD]
rng = np.random.default_rng(20260912)
step = max(1, len(usable) // 10)
sources = [usable[i * step] for i in range(10)]
print(f"reference set: {len(usable)} factors (excl. {len(BAD)} non-factor artifacts)")


def load_vals(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "trade_date" not in df.columns:
        df = df.reset_index()
    return df.melt(
        id_vars="trade_date", var_name="ts_code", value_name="factor_value"
    ).dropna(subset=["factor_value"])


def _pct_rank(m: pd.DataFrame) -> pd.DataFrame:
    return m.rank(axis=1, pct=True)


def make_sample() -> dict[str, pd.DataFrame]:
    """name -> long frame (trade_date, ts_code, factor_value)."""
    out: dict[str, pd.DataFrame] = {}
    mats = {}
    for i, p in enumerate(sources[:7]):
        m = load_vals(p).pivot(index="trade_date", columns="ts_code", values="factor_value")
        mats[i] = m
        r = _pct_rank(m)
        noise = pd.DataFrame(
            rng.normal(0, 0.002, size=r.shape), index=r.index, columns=r.columns
        )
        out[f"acc_nearclone_{i}"] = (r + noise).stack().rename("factor_value").reset_index()
    m0 = mats[0]
    out["acc_signflip"] = (-m0).stack().rename("factor_value").reset_index()
    for k in range(2):  # independent per-date permutations -> non-redundant
        perm = m0.copy()
        for d in perm.index:
            perm.loc[d] = rng.permutation(perm.loc[d].to_numpy())
        out[f"acc_probe_{k}"] = perm.stack().rename("factor_value").reset_index()
    return {k: v.dropna(subset=["factor_value"]) for k, v in out.items()}


SAMPLE = make_sample()
print(f"fixed sample ({len(SAMPLE)}): near-clones=7, sign-flip=1, probes=2")


METRICS = ["IC_mean", "ICIR", "n_months", "tier1_ic_mean", "tier1_n_months",
           "tier1_retention", "max_abs_corr", "closest_factor", "is_redundant"]
# dedup verdicts must match ALWAYS (this is the口径 that must not move);
# IC metrics are compared only when both configs evaluated the factor
VERDICT_KEYS = ["is_redundant", "closest_factor", "max_abs_corr"]


def run_config(tag: str, configure) -> dict:
    from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as _s

    # per-config landing dirs (2026-09-13): with a shared out dir, config A's
    # landed factors entered config B's dedup reference set and every
    # non-redundant factor came back twin-redundant with its own __legacy
    # sibling (12 spurious parity mismatches on the first gated run)
    _s.factor_output_path = f"{SB}/out_{tag}"
    _s.rejected_output_path = f"{SB}/rej_{tag}"
    runner = CBFactorRunner(None)
    configure(runner)
    eval_calls = {"n": 0}
    orig = runner._run_heavy

    def counted(args, **kw):
        if kw.get("kind") == "eval":
            eval_calls["n"] += 1
        return orig(args, **kw)

    runner._run_heavy = counted  # type: ignore[assignment]
    runner._engine_event_log_path = lambda: SBP / f"events_{tag}.jsonl"  # type: ignore[assignment]
    out = {}
    t0 = time.time()
    for name, vals in SAMPLE.items():
        try:
            m = runner._evaluate_factor(f"{name}__{tag}", vals)
        except Exception as e:  # noqa: BLE001
            m = {"error": f"{type(e).__name__}: {e}"}
        out[name] = {k: m.get(k) for k in METRICS} | {
            "_eval_ran": "IC_mean" in m,
            "_rejected_head": str(m.get("rejected") or "")[:70],
            "_error": m.get("error"),
        }
    wall = time.time() - t0
    print(f"[{tag}] wall={wall:.1f}s eval_invocations={eval_calls['n']}")
    return {"wall_s": round(wall, 1), "eval_calls": eval_calls["n"], "factors": out}


def cfg_legacy(r: CBFactorRunner) -> None:
    pass  # all batch-1..4 switches default OFF


def cfg_optimized(r: CBFactorRunner) -> None:
    r.setting.cache_strict = True
    r.setting.cache_algo_version = 2
    r.setting.cache_lru_bytes = 256.0
    r.setting.dedup_single_pass = True
    r.setting.dedup_first = True
    r.setting.heavy_slots = 2
    r.setting.heavy_slot_ttl_s = 600.0


print("\n" + "=" * 60)
A = run_config("legacy", cfg_legacy)
B = run_config("opt", cfg_optimized)

# ---- parity: verdicts always, IC metrics where both evaluated ----
mismatch = []
skipped_by_b = []
for name, a in A["factors"].items():
    b = B["factors"][name]
    for k in VERDICT_KEYS:
        va, vb = a.get(k), b.get(k)
        if isinstance(va, float) and isinstance(vb, float):
            if abs(va - vb) > 1e-9:
                mismatch.append((name, k, va, vb))
        elif va != vb:
            mismatch.append((name, k, va, vb))
    if a["_eval_ran"] and not b["_eval_ran"]:
        skipped_by_b.append(name)  # EXPECTED when redundant (the optimization)
        if a.get("is_redundant") is not True:
            mismatch.append((name, "_eval_ran", "B skipped eval on a non-redundant factor"))
    elif a["_eval_ran"] and b["_eval_ran"]:
        for k in ("IC_mean", "ICIR", "n_months", "tier1_ic_mean",
                  "tier1_n_months", "tier1_retention"):
            va, vb = a.get(k), b.get(k)
            if isinstance(va, float) and isinstance(vb, float):
                if abs(va - vb) > 1e-9:
                    mismatch.append((name, k, va, vb))
            elif va != vb:
                mismatch.append((name, k, va, vb))
print("\n" + "=" * 60)
# per-factor exceptions are GATE failures (2026-09-13: they used to be
# swallowed and the script still exited 0, so a broken config could "pass")
errors = {
    name: {"a": a.get("_error"), "b": B["factors"][name].get("_error")}
    for name, a in A["factors"].items()
    if a.get("_error") or B["factors"][name].get("_error")
}
if errors:
    print(f"FACTOR ERRORS ({len(errors)}):")
    for n, e in list(errors.items())[:12]:
        print("  ", n, e)
if mismatch:
    print(f"PARITY FAILED ({len(mismatch)} mismatches):")
    for m in mismatch[:12]:
        print("  ", m)
else:
    print("PARITY OK: dedup verdicts identical; IC metrics identical wherever "
          "both configs evaluated")

n_red = sum(1 for a in A["factors"].values() if a["is_redundant"] is True)
saved = A["eval_calls"] - B["eval_calls"]
pct = (A["wall_s"] - B["wall_s"]) / A["wall_s"] * 100 if A["wall_s"] else 0.0
print(f"redundant in sample: {n_red}/{len(SAMPLE)}; eval calls A={A['eval_calls']} "
      f"B={B['eval_calls']} (saved {saved}); wall {A['wall_s']}s -> {B['wall_s']}s "
      f"({pct:+.1f}%)")
print(f"eval skipped by B (expected redundant-only): {skipped_by_b}")

# ---- real eval RSS distribution (calibration for the RSS kill line) ----
hml = SBP / "cache" / "heavy_metrics.jsonl"
rss = []
if hml.exists():
    for line in hml.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("kind") == "eval" and rec.get("peak_rss_gb"):
            rss.append(rec["peak_rss_gb"])
if rss:
    rss_sorted = sorted(rss)
    print(f"eval peak RSS GB: n={len(rss)} min={rss_sorted[0]:.2f} "
          f"median={rss_sorted[len(rss_sorted)//2]:.2f} max={rss_sorted[-1]:.2f}")

report = {
    "sample": list(SAMPLE),
    "reference_factors": len(usable),
    "excluded_non_factor_artifacts": sorted(BAD),
    "config_a_legacy": {"wall_s": A["wall_s"], "eval_calls": A["eval_calls"]},
    "config_b_optimized": {"wall_s": B["wall_s"], "eval_calls": B["eval_calls"]},
    "redundant_in_sample": n_red,
    "wall_reduction_pct": round(pct, 1),
    "eval_calls_saved": saved,
    "parity_mismatches": mismatch,
    "factor_errors": errors,
    "eval_peak_rss_gb": rss,
    "eval_skipped_by_optimized": skipped_by_b,
    "config_a_factors": A["factors"],
    "config_b_factors": B["factors"],
}
(SBP / "acceptance_report.json").write_text(
    json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8"
)
print(f"\nreport -> {SBP / 'acceptance_report.json'}", flush=True)

# the sandbox lives in the container layer (--rm drops it): mirror the
# evidence into the persistent myAKShare mount for the acceptance record
try:
    dest = Path("/app/myAKShare/data_storage/exploration/acceptance_batch4")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "acceptance_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8"
    )
    if hml.exists():
        (dest / "heavy_metrics.jsonl").write_text(hml.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"evidence mirrored -> {dest}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"WARN: could not mirror evidence: {e}", flush=True)

ok = not mismatch and not errors
print("PARITY:", "PASS" if not mismatch else "FAIL", flush=True)
print("ERRORS:", "PASS" if not errors else "FAIL", flush=True)
# the acceptance gate is only green when parity holds AND every sampled
# factor completed in BOTH configs; otherwise exit non-zero (2026-09-13)
sys.exit(0 if ok else 1)
