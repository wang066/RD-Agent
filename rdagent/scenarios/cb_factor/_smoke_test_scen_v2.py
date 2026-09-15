"""Smoke test for batch-5 (scen_v2): catalog truncation disclosure + feature-view stage isolation.

Host-only, no LLM/docker needed. Builds a sandbox warehouse (65 premium-themed
names to exceed the 60-per-section cap + 10 unthemed names -> Other), then checks:

phase A (scen_v2 OFF, default - live behavior must stay byte-identical):
  A1  filtered_tag is ignored: "feature" tag renders the full legacy view;
  A2  no disclosure: no "- showing k of N" headers, over-cap theme lists exactly
      60 rows with the legacy "(65)" header;
  A3  catalog_coverage.jsonl is appended on rebuild even with the flag off
      (observability is not gated).

phase B (scen_v2 ON):
  B1  feature view drops the idea-level blocks (factor catalog / historical
      digest / report context), keeps the data contract (interface, output
      format, simulator, dead axes, diversity gates) plus the one-line
      inventory summary, and has no "- <name>" catalog rows;
  B2  hypothesis/spec views (no tag / "factors") still carry the full catalog;
  B3  catalog headers disclose "- showing 60 of 65" for the over-cap theme and
      the coverage header line reports 70 of 75 warehouse factors;
  B4  feature view is strictly smaller than the full view.

Run:  python rdagent/scenarios/cb_factor/_smoke_test_scen_v2.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

SANDBOX = Path(tempfile.mkdtemp(prefix="cb_scen_v2_smoke_"))
WAREHOUSE = SANDBOX / "warehouse"
CACHE_ROOT = SANDBOX / "cache"
WAREHOUSE.mkdir(parents=True)
CACHE_ROOT.mkdir()

N_THEME, N_OTHER = 65, 10
for i in range(N_THEME):
    (WAREHOUSE / f"premium_smoke_{i:02d}.parquet").touch()
for i in range(N_OTHER):
    (WAREHOUSE / f"zz_other_smoke_{i:02d}.parquet").touch()

os.environ.update(
    {
        "CB_FACTOR_FACTOR_WAREHOUSE_PATH": str(WAREHOUSE),
        "CB_FACTOR_MYAKSHARE_PATH": str(SANDBOX),  # no builders dir -> no descriptions
        "CB_FACTOR_SHARED_CACHE_ROOT": str(CACHE_ROOT),
        "CB_FACTOR_LOCAL_SNAPSHOT_PATH": str(SANDBOX / "no_snapshot.parquet"),
        "CB_FACTOR_SCEN_V2": "0",
    }
)

from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING  # noqa: E402
from rdagent.scenarios.cb_factor.scen import CBFactorScenario  # noqa: E402

FAILURES: list[str] = []


def check(cond: bool, label: str) -> None:
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    if not cond:
        FAILURES.append(label)


scen = CBFactorScenario()

print("phase A: scen_v2 OFF (legacy behavior)")
full_a = scen.get_scenario_all_desc(None)
feat_a = scen.get_scenario_all_desc(None, filtered_tag="feature")
check(full_a == feat_a, "A1 filtered_tag ignored -> feature renders the full view")
check("Existing factor map" in feat_a, "A1b full view contains the factor catalog")
check("- showing" not in feat_a, "A2 no disclosure headers")
check("## DoubleLow / Premium / Valuation (65)" in feat_a, "A2b legacy theme header '(65)'")
theme_block = feat_a.split("## DoubleLow / Premium / Valuation (65)", 1)[1].split("\n## ", 1)[0]
check(sum(1 for ln in theme_block.splitlines() if ln.startswith("- ")) == 60, "A2c over-cap theme lists exactly 60 rows")
cov_file = CACHE_ROOT / "catalog_coverage.jsonl"
check(cov_file.is_file(), "A3 catalog_coverage.jsonl written (flag off)")
if cov_file.is_file():
    rec = json.loads(cov_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    check(rec["warehouse_total"] == 75 and rec["warehouse_shown"] == 70 and rec["warehouse_omitted"] == 5,
          f"A3b coverage record totals {rec['warehouse_total']}/{rec['warehouse_shown']}/{rec['warehouse_omitted']}")
    check(rec["sections"]["DoubleLow / Premium / Valuation"] == {"declared": 65, "shown": 60},
          "A3c per-section stats (65 declared / 60 shown)")

print("phase B: scen_v2 ON")
CB_FACTOR_SETTING.scen_v2 = True
scen2 = CBFactorScenario()
full_b = scen2.get_scenario_all_desc(None)
hyp_b = scen2.get_scenario_all_desc(None, filtered_tag="factors")
feat_b = scen2.get_scenario_all_desc(None, filtered_tag="feature")
check("Existing factor map" not in feat_b, "B1 feature view drops the catalog")
check("Historical performance digest" not in feat_b, "B1b feature view drops the IC digest")
check("External source report context" not in feat_b, "B1c feature view drops report context")
for marker in (
    "The interface you should follow",
    "The output of your code should be in the format",
    "The evaluator that will judge your factor",
    "DEAD economic axes",
    "Construction diversity gates",
    "Real data profile",
):
    check(marker in feat_b, f"B1d feature view keeps '{marker}'")
check(f"{N_THEME + N_OTHER} warehouse factors and 0 trial candidates" in feat_b, "B1e one-line inventory summary")
check("- premium_smoke_" not in feat_b, "B1f no factor-name rows in feature view")
check("implementation/evaluation task" in feat_b, "B1g task framing line")
check("Existing factor map" in hyp_b and "Existing factor map" in full_b, "B2 hypothesis/spec views keep the catalog")
check("## DoubleLow / Premium / Valuation - showing 60 of 65" in full_b, "B3 over-cap theme discloses 'showing 60 of 65'")
check("Coverage: showing 70 of 75 warehouse factors" in full_b, "B3b header coverage line 'showing 70 of 75'")
check(len(feat_b) < len(full_b), f"B4 feature view smaller ({len(feat_b)} < {len(full_b)} chars)")

print()
if FAILURES:
    print(f"SMOKE FAILED: {len(FAILURES)} check(s) failed")
    for f in FAILURES:
        print(f"  - {f}")
    sys.exit(1)
print("SMOKE PASSED: scen_v2 flags-off legacy behavior + flags-on isolation/disclosure all verified")
print(f"sandbox: {SANDBOX}")
