"""Smoke test for catalog_recent_first (交接④ minimal step): recency-first
selection of the 60 rows each over-cap theme bucket shows.

Host-only, no LLM/docker. Sandbox: 65 premium-themed names (over the
60-per-section cap) with staggered mtimes + 10 unthemed names. Checks:

phase A (default, catalog_recent_first OFF - live behavior unchanged):
  A1  over-cap theme lists the alphabetically first 60 (legacy selection);
  A2  catalog_coverage.jsonl records selection="alphabetical".

phase B (catalog_recent_first ON, scen_v2 OFF - orthogonal flags):
  B1  a freshly landed factor (latest mtime, alphabetically LAST) is shown;
  B2  the oldest factor (alphabetically first) yields its slot;
  B3  shown rows stay alphabetically ordered (stability between builds);
  B4  no "- showing k of N" disclosure (that remains gated by scen_v2);
  B5  coverage record selection="recent_first", shown still capped at 60;
  B6  all-mtime-equal sandbox degrades to alphabetical selection;
  B7  same-count mtime swap (touch a non-newest file) invalidates the
      per-factor signature where the legacy (len, max_mtime) would not.

phase C (catalog_recent_first + scen_v2 both ON):
  C1  disclosure header present and coverage line states the oldest-omitted
      rule; the fresh factor appears in the disclosed catalog.

Run:  python rdagent/scenarios/cb_factor/_smoke_test_catalog_recent.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

SANDBOX = Path(tempfile.mkdtemp(prefix="cb_catalog_recent_smoke_"))
WAREHOUSE = SANDBOX / "warehouse"
CACHE_ROOT = SANDBOX / "cache"
WAREHOUSE.mkdir(parents=True)
CACHE_ROOT.mkdir()

N_THEME, N_OTHER = 65, 10
DAY = 86400.0
BASE = time.time() - 90 * DAY


def touch(path: Path, landed_days_ago: float) -> None:
    """Set mtime so the factor landed ``landed_days_ago`` days before now."""
    path.touch()
    ts = time.time() - landed_days_ago * DAY
    os.utime(path, (ts, ts))


for i in range(N_THEME):
    # premium_smoke_00 landed 90d ago ... premium_smoke_64 landed today.
    # The FRESH factor is alphabetically LAST (worst case under legacy).
    touch(WAREHOUSE / f"premium_smoke_{i:02d}.parquet", 90 - i * (90 / N_THEME))
for i in range(N_OTHER):
    touch(WAREHOUSE / f"zz_other_smoke_{i:02d}.parquet", 50)

os.environ.update(
    {
        "CB_FACTOR_FACTOR_WAREHOUSE_PATH": str(WAREHOUSE),
        "CB_FACTOR_MYAKSHARE_PATH": str(SANDBOX),  # no builders dir -> no descriptions
        "CB_FACTOR_SHARED_CACHE_ROOT": str(CACHE_ROOT),
        "CB_FACTOR_LOCAL_SNAPSHOT_PATH": str(SANDBOX / "no_snapshot.parquet"),
        "CB_FACTOR_SCEN_V2": "0",
        "CB_FACTOR_CATALOG_RECENT_FIRST": "0",
    }
)

from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING  # noqa: E402
from rdagent.scenarios.cb_factor.scen import CBFactorScenario  # noqa: E402

FAILURES: list[str] = []


def check(cond: bool, label: str) -> None:
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    if not cond:
        FAILURES.append(label)


def coverage_rec() -> dict:
    lines = (CACHE_ROOT / "catalog_coverage.jsonl").read_text(encoding="utf-8").strip().splitlines()
    return json.loads(lines[-1])


def theme_rows(catalog: str) -> list[str]:
    block = catalog.split("## DoubleLow / Premium / Valuation", 1)[1].split("\n## ", 1)[0]
    return [ln[2:] for ln in block.splitlines() if ln.startswith("- ")]


FRESH = f"premium_smoke_{N_THEME - 1:02d}"   # newest mtime, alphabetically last
OLDEST = "premium_smoke_00"                   # oldest mtime, alphabetically first

print("phase A: catalog_recent_first OFF (legacy selection)")
cat_a = CBFactorScenario().existing_factors
rows_a = theme_rows(cat_a)
check(len(rows_a) == 60, "A1 over-cap theme lists exactly 60 rows")
check(OLDEST in rows_a and FRESH not in rows_a, "A1b alphabetical-first selection (oldest in, fresh out)")
check(coverage_rec()["selection"] == "alphabetical", "A2 coverage records selection=alphabetical")

print("phase B: catalog_recent_first ON (scen_v2 still OFF)")
CB_FACTOR_SETTING.catalog_recent_first = True
cat_b = CBFactorScenario().existing_factors
rows_b = theme_rows(cat_b)
check(FRESH in rows_b, "B1 freshly landed factor (alphabetically last) is shown")
check(OLDEST not in rows_b, "B2 oldest factor yields its slot")
check(rows_b == sorted(rows_b), "B3 shown rows stay alphabetically ordered")
check("- showing" not in cat_b, "B4 no disclosure header without scen_v2 (flags orthogonal)")
rec_b = coverage_rec()
check(rec_b["selection"] == "recent_first", "B5a coverage records selection=recent_first")
check(
    rec_b["sections"]["DoubleLow / Premium / Valuation"]["shown"] == 60,
    "B5b per-section shown stays capped at 60",
)
check(len(rows_b) == 60, "B5c bounded size preserved")

# B6: all mtimes equal -> degrade to alphabetical
same = time.time()
for p in WAREHOUSE.glob("premium_smoke_*.parquet"):
    os.utime(p, (same, same))
cat_b6 = CBFactorScenario().existing_factors
rows_b6 = theme_rows(cat_b6)
check(OLDEST in rows_b6 and FRESH not in rows_b6, "B6 equal-mtime tie-break degrades to alphabetical")

# B7: same-count mtime swap on a NON-newest file must invalidate the cache.
# Re-stagger (index 0 oldest -> 64 newest): recency keeps #05..#64, so the
# omitted are #00..#04; bump one of THOSE to now and expect it to appear.
for i in range(N_THEME):
    ts = BASE + i * DAY
    os.utime(WAREHOUSE / f"premium_smoke_{i:02d}.parquet", (ts, ts))
swap = WAREHOUSE / "premium_smoke_02.parquet"
scen_pre = CBFactorScenario()
map_pre = scen_pre.existing_factors
check("premium_smoke_02" not in theme_rows(map_pre), "B7a setup: old factor initially omitted")
now = time.time()
os.utime(swap, (now, now))
map_post = scen_pre.existing_factors  # same scenario object -> consults cache sig
check("premium_smoke_02" in theme_rows(map_post), "B7 same-count non-newest swap rebuilds the map")

print("phase C: catalog_recent_first + scen_v2 both ON")
CB_FACTOR_SETTING.scen_v2 = True
full_c = CBFactorScenario().get_scenario_all_desc(None)
check("## DoubleLow / Premium / Valuation - showing 60 of 65" in full_c, "C1a disclosure header present")
check("OLDEST in each section" in full_c, "C1b coverage line states the oldest-omitted rule")
check(f"- {FRESH}\n" in full_c or f"- {FRESH} " in full_c, "C1c fresh factor present in the catalog")
check(coverage_rec()["selection"] == "recent_first" and coverage_rec()["scen_v2"], "C1d coverage flags both recorded")

print()
if FAILURES:
    print(f"SMOKE FAILED: {len(FAILURES)} check(s) failed")
    for f in FAILURES:
        print(f"  - {f}")
    sys.exit(1)
print("SMOKE PASSED: catalog_recent_first off/on legacy parity + recency selection verified")
print(f"sandbox: {SANDBOX}")
