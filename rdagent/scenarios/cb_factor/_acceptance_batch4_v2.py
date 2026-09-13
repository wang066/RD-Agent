# -*- coding: utf-8 -*-
"""Low-footprint offline acceptance measurement (batch-4 gate, v2).

The full A/B run (20 evals against the 731-factor reference set) was killed
by VM memory pressure while four workers were mid-round (2026-09-12 23:1x,
EXIT=137; see the acceptance report). This version measures the SAME
quantities by DECOMPOSITION, with a ~2 GB peak:

  phase 1  dedup cost: time the redundancy check for each of 10 fixed
           candidates against the real 731-factor reference set (no eval;
           memory = slices only). Also yields the redundant share and the
           verdicts that dedup_first acts on.
  phase 2  eval cost: run the IC-eval subprocess for exactly 2 candidates
           (the non-redundant probes) with heavy_slots=2, recording wall time
           AND the real peak RSS from heavy_metrics.jsonl (the calibration
           input for CB_FACTOR_EVAL_RSS_LIMIT_GB).

Derived (per the real order in _evaluate_factor; a DECOMPOSITION estimate,
not an end-to-end A/B):
  legacy per candidate   = T_eval + T_dedup
  optimized per candidate= T_dedup  [+ T_eval only if non-redundant]
                                    [+ T_dedup for the accept_guard recheck,
                                     only if accept_guard is enabled here]
  => eval invocations saved = n_redundant, wall saved = n_redundant * T_eval

Run (host):
  docker run --rm --memory 2g --memory-swap 2g -v ...:/app/myAKShare \
    -w /app/RD-Agent rdagent:dev python -u rdagent/scenarios/cb_factor/_acceptance_batch4_v2.py
"""

import os

SB = "/app/RD-Agent/git_ignore_folder/batch4_accept_v2"
os.environ["CB_FACTOR_FACTOR_OUTPUT_PATH"] = f"{SB}/out"
os.environ["CB_FACTOR_REJECTED_OUTPUT_PATH"] = f"{SB}/rej"
os.environ["CB_FACTOR_EVAL_SCRATCH_PATH"] = f"{SB}/scratch"
os.environ["CB_FACTOR_SHARED_CACHE_ROOT"] = f"{SB}/cache"
os.environ["CB_FACTOR_WORKSPACE_ROOT"] = f"{SB}/workspaces"
os.environ["CB_FACTOR_ENGINE_REGISTRY_PATH"] = f"{SB}/engine_registry.json"
os.environ["CB_FACTOR_EVAL_RSS_LIMIT_GB"] = "0"  # measure, never kill

import json
import statistics as stats
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REAL_WH = Path("/app/myAKShare/data_storage/warehouse/factors/convertible_bond")
SBP = Path(SB)
SBP.mkdir(parents=True, exist_ok=True)

from rdagent.scenarios.cb_factor.runner import CBFactorRunner

BAD = {"research_universe_clean", "research_universe_shadow_20260822_winner",
       "research_universe_shadow_20260822_winner_s28"}
# (2026-09-13: these three, plus long-format rating/maturity.parquet, were
# relocated OUT of the factor warehouse by the host — the exclusions above
# are kept for history and are no-ops against the now-clean warehouse.)
usable = sorted(p for p in REAL_WH.glob("*.parquet") if p.stem not in BAD)
rng = np.random.default_rng(20260912)
step = max(1, len(usable) // 10)
sources = [usable[i * step] for i in range(10)]
print(f"reference set: {len(usable)} factors (excl. {len(BAD)} non-factor artifacts)", flush=True)


def load_vals(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "trade_date" not in df.columns:
        df = df.reset_index()
    return df.melt(id_vars="trade_date", var_name="ts_code",
                   value_name="factor_value").dropna(subset=["factor_value"])


def _pct_rank(m: pd.DataFrame) -> pd.DataFrame:
    return m.rank(axis=1, pct=True)


mats = {}
sample: dict[str, pd.DataFrame] = {}
for i, p in enumerate(sources[:7]):
    m = load_vals(p).pivot(index="trade_date", columns="ts_code", values="factor_value")
    mats[i] = m
    r = _pct_rank(m)
    noise = pd.DataFrame(rng.normal(0, 0.002, size=r.shape), index=r.index, columns=r.columns)
    sample[f"acc_nearclone_{i}"] = (r + noise).stack().rename("factor_value").reset_index()
m0 = mats[0]
sample["acc_signflip"] = (-m0).stack().rename("factor_value").reset_index()
for k in range(2):
    perm = m0.copy()
    for d in perm.index:
        perm.loc[d] = rng.permutation(perm.loc[d].to_numpy())
    sample[f"acc_probe_{k}"] = perm.stack().rename("factor_value").reset_index()
sample = {k: v.dropna(subset=["factor_value"]) for k, v in sample.items()}
print(f"fixed sample ({len(sample)}): 7 near-clones + 1 sign-flip + 2 probes", flush=True)

runner = CBFactorRunner(None)
runner.setting.cache_strict = True
runner.setting.cache_algo_version = 2
runner.setting.cache_lru_bytes = 64.0        # keep the parent's footprint small
runner.setting.dedup_single_pass = True
runner.setting.heavy_slots = 2
runner._engine_event_log_path = lambda: SBP / "events.jsonl"  # type: ignore[assignment]

# ---------------- phase 0: build the strict cache COLD ----------------------
# 2026-09-13: the legacy->strict key MIGRATION was REMOVED from _shared_cache
# (it stamped unverified legacy content with the current strict key, which
# strict validation then passed forever, and builds stayed 0 hiding the
# substitution). The strict cache must be built by the builder itself; a cold
# build is memory-bounded (one slice at a time + periodic arrow release).
print("\n--- phase 0: cold-build the strict slice cache from the warehouse ---", flush=True)
from rdagent.scenarios.cb_factor._shared_cache import MonthEndSliceStore

refs = {p.stem: p for p in sorted(REAL_WH.glob("*.parquet")) if p.stem not in BAD}
store = MonthEndSliceStore(os.environ["CB_FACTOR_SHARED_CACHE_ROOT"],
                           lru_bytes=64.0, strict=True, algo_version=2)
t0 = time.time()
built = store.prebuild(refs)
build_s = time.time() - t0
v2_files = len(list((SBP / "cache" / "monthend").glob("*__m*_s*_v2.parquet")))
print(f"  built={built}/{len(refs)} in {build_s:.1f}s; "
      f"v2 slices on disk={v2_files}", flush=True)
if built == 0 and v2_files == 0:
    print("FATAL: strict cache build produced nothing", flush=True)
    sys.exit(1)

# ---------------- phase 1: dedup cost + verdicts (no eval) ----------------
print("\n--- phase 1: redundancy check vs 731 refs (no eval) ---", flush=True)
dedup_s: dict[str, float] = {}
verdicts: dict[str, dict] = {}
for name, vals in sample.items():
    matrix = vals.pivot(index="trade_date", columns="ts_code", values="factor_value").sort_index()
    t0 = time.time()
    res = runner._redundancy_check(f"{name}_v2", matrix)
    dt = time.time() - t0
    dedup_s[name] = dt
    verdicts[name] = {k: res.get(k) for k in ("is_redundant", "closest_factor", "max_abs_corr")}
    print(f"  {name:20s} {dt:6.1f}s redundant={res.get('is_redundant')} "
          f"closest={res.get('closest_factor')} |corr|={res.get('max_abs_corr')}", flush=True)

n_red = sum(1 for v in verdicts.values() if v["is_redundant"])
t_dedup = stats.median(dedup_s.values())
print(f"  redundant: {n_red}/{len(sample)}; median dedup {t_dedup:.1f}s", flush=True)

# ---------------- phase 2: real eval cost + RSS (2 candidates only) --------
probes = [n for n, v in verdicts.items() if not v["is_redundant"]][:2]
if not probes:
    print("FATAL: no non-redundant probes in the sample; eval cost unmeasurable", flush=True)
    sys.exit(1)
print(f"\n--- phase 2: real IC eval for {probes} ---", flush=True)
eval_s: list[float] = []
for name in probes:
    t0 = time.time()
    m = runner._evaluate_factor(f"{name}_v2e", sample[name])
    dt = time.time() - t0
    eval_s.append(dt)
    print(f"  {name:20s} {dt:6.1f}s status={m.get('status')} "
          f"IC_mean={m.get('IC_mean')} n_months={m.get('n_months')}", flush=True)

t_eval = stats.median(eval_s)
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

# ---------------- derived (NOT a measured end-to-end A/B) ----------------
# legacy: every candidate pays eval + dedup; optimized: redundant ones skip
# the eval. The accept_guard re-check term is included ONLY when this
# script's config actually enables accept_guard (2026-09-13: the formula
# used to always include it while the config left it off, mis-stating the
# deployment's expected wall time).
accept_guard_on = bool(getattr(runner.setting, "accept_guard", False))
guard_term = (len(sample) - n_red) * t_dedup if accept_guard_on else 0.0
legacy_total = len(sample) * (t_eval + t_dedup)
opt_total = len(sample) * t_dedup + (len(sample) - n_red) * t_eval + guard_term
saving_pct = (legacy_total - opt_total) / legacy_total * 100 if legacy_total else 0.0
print("\n" + "=" * 62, flush=True)
print(f"median eval {t_eval:.1f}s, median dedup {t_dedup:.1f}s, redundant {n_red}/{len(sample)}", flush=True)
print(f"eval invocations: legacy {len(sample)} -> optimized {len(sample)-n_red} "
      f"(saved {n_red})", flush=True)
print(f"DERIVED per-10-candidate wall (accept_guard={'ON' if accept_guard_on else 'OFF'}; "
      f"decomposition estimate, not an end-to-end A/B): "
      f"legacy ~{legacy_total:.0f}s -> optimized ~{opt_total:.0f}s ({saving_pct:+.1f}%)", flush=True)
if rss:
    rs = sorted(rss)
    print(f"eval peak RSS GB: n={len(rs)} min={rs[0]:.2f} median={rs[len(rs)//2]:.2f} max={rs[-1]:.2f}", flush=True)

report = {
    "mode": "decomposition_v4_cold_strict_build",
    "cache_build": {"built": built, "refs": len(refs), "seconds": round(build_s, 1),
                    "v2_slices_on_disk": v2_files},
    "why_decomposition": "full A/B (20 evals @6g) was OOM-killed under live worker load; "
              "same quantities measured with a ~2GB peak",
    "derived_not_measured": True,
    "accept_guard_term_included": accept_guard_on,
    "reference_factors": len(usable),
    "excluded_non_factor_artifacts": sorted(BAD),
    "sample": list(sample),
    "redundant_in_sample": n_red,
    "verdicts": verdicts,
    "dedup_seconds": dedup_s,
    "eval_seconds": eval_s,
    "median_dedup_s": round(t_dedup, 1),
    "median_eval_s": round(t_eval, 1),
    "legacy_wall_s_10cand": round(legacy_total, 1),
    "optimized_wall_s_10cand": round(opt_total, 1),
    "wall_saving_pct": round(saving_pct, 1),
    "eval_invocations_saved": n_red,
    "eval_peak_rss_gb": rss,
}
try:
    dest = Path("/app/myAKShare/data_storage/exploration/acceptance_batch4")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "acceptance_report_v2.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    if hml.exists():
        (dest / "heavy_metrics_v2.jsonl").write_text(hml.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"evidence mirrored -> {dest}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"WARN mirror failed: {e}", flush=True)
    sys.exit(1)  # missing evidence = failed acceptance (2026-09-13)
print("V2 ACCEPTANCE: PASS (decomposition measurement complete)", flush=True)
sys.exit(0)
