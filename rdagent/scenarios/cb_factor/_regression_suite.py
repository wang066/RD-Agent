# -*- coding: utf-8 -*-
"""Unified regression suite for the 2026-09-12 optimization batches (batch-4).

One command, fixed order, exit code = number of failures.

Host tier (default, no docker):
    python rdagent/scenarios/cb_factor/_regression_suite.py
Container tier (add --with-container; runs each smoke in an isolated
docker container capped at 4g so the live workers' VM is protected):
    python rdagent/scenarios/cb_factor/_regression_suite.py --with-container

Coverage map (against the plan's regression checklist):
- normal factor accept path ........ batch1 container case 2 (parity) /
                                    batch2 container case 3 (screen branch)
- all-NaN / constant / inf / duplicate keys / out-of-window dates /
  empty output ..................... batch2 host unit (8 rejection reasons)
- inf/fractional trade_date, numeric ts_code, extra columns /
  fingerprint collision / lease owner-token race / watchdog reap /
  final-request prompt budget ...... review-fixes host unit (2026-09-13)
- pseudo-wide sparse sections ...... batch2 container probe (P5 gate)
- future leakage ................... batch2 host static scan + batch2
                                    container PIT (mismatch path observed)
- mirror clone (twin) .............. batch1 + batch2 container (0.9998 twin)
- differing missing positions ...... dedup _corr_profile mask (parity runs)
- style absorption ................. batch2 container screen-fail case
- cache source rewrite ............. batch1 host (strict invalidation)
- concurrent landing ............... batch1 stress (6 processes)
- lease stale recovery / heartbeat  batch1 host + stress
- h20 old-vs-new semantics ......... myAKShare test_forward_returns_calendar
- open==0 un-evaluable ............. myAKShare test_forward_returns_calendar
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

HOST_STEPS = [
    ("compile", [sys.executable, "-m", "py_compile"] + [
        str(HERE / f) for f in (
            "runner.py", "proposal.py", "scen.py", "conf.py",
            "coder.py", "experiment.py", "loop.py", "seeded_loop.py",
            "engine_check.py", "_smoke_test.py",
            "_shared_cache.py", "_heavy_slots.py", "_output_contract.py",
            "_prompt_budget.py", "_prompt_cost_audit.py",
            "_acceptance_batch4.py", "_acceptance_batch4_v2.py",
            "_smoke_test_review_fixes.py", "_smoke_test_scen_v2.py",
        )
    ]),
    ("batch1-unit", [sys.executable, str(HERE / "_smoke_test_batch1.py")]),
    ("batch2-unit", [sys.executable, str(HERE / "_smoke_test_batch2.py")]),
    ("batch3-unit", [sys.executable, str(HERE / "_smoke_test_batch3.py")]),
    ("review-fixes-unit", [sys.executable, str(HERE / "_smoke_test_review_fixes.py")]),
    ("batch5-unit", [sys.executable, str(HERE / "_smoke_test_scen_v2.py")]),
    ("batch1-stress", [sys.executable, str(HERE / "_stress_test_batch1.py")]),
]

# myAKShare owns ic_analyzer (forward-return semantics v4); run its pinned
# fixture tests too when the sibling checkout is present
_MYAK_IC_TEST = (
    HERE.parents[2].parent / "myAKShare" / "research_layer/factor_evaluation"
    / "test_forward_returns_calendar.py"
)

CONTAINER_STEPS = [
    ("batch1-container", HERE / "_smoke_test_batch1_container.py"),
    ("batch2-container", HERE / "_smoke_test_batch2_container.py"),
    ("batch3-container", HERE / "_smoke_test_batch3_container.py"),
]

# isolated, memory-capped container: never share the live workers' volumes
_DOCKER_CMD = [
    "docker", "run", "--rm", "--memory", "4g", "--memory-swap", "4g",
    "-v", "{repo_src}:/app/RD-Agent-src",
    "-v", "{myakshare}:/app/myAKShare",
    "--env-file", "{repo}/.env",
    "-w", "/app/RD-Agent", "rdagent:dev", "timeout", "900",
]


def run_step(name: str, cmd: list[str]) -> bool:
    print(f"\n=== {name} ===", flush=True)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        print(f"[FAIL] {name}: timeout")
        return False
    tail = (r.stdout or "").strip().splitlines()[-4:]
    for line in tail:
        print("   ", line)
    if r.returncode != 0:
        print(f"[FAIL] {name}: exit={r.returncode}")
        print((r.stderr or "")[-800:])
        return False
    print(f"[PASS] {name}")
    return True


def main() -> int:
    repo = HERE.parents[2]
    failures = 0
    for name, cmd in HOST_STEPS:
        failures += 0 if run_step(name, cmd) else 1

    if _MYAK_IC_TEST.exists():
        failures += 0 if run_step("ic-semantics-host", [sys.executable, str(_MYAK_IC_TEST)]) else 1
    else:
        print("\n(ic-semantics-host skipped: myAKShare sibling checkout not found)")

    if "--with-container" in sys.argv:
        docker_cmd = [
            c.format(repo=str(repo).replace("\\", "/"), repo_src=str(repo).replace("\\", "/"),
                     myakshare=str(repo.parent / "myAKShare").replace("\\", "/"))
            for c in _DOCKER_CMD
        ]
        for name, script in CONTAINER_STEPS:
            # the container runs Linux: python comes from PATH and the script
            # path is relative to the container-local /app/RD-Agent rsync
            inner = "/app/RD-Agent/" + script.relative_to(repo).as_posix()
            cmd = docker_cmd + ["python", inner]
            failures += 0 if run_step(name, cmd) else 1
    else:
        print("\n(container tier skipped; add --with-container to include it)")

    print(f"\n{'=' * 50}\nREGRESSION SUITE: {'PASSED' if failures == 0 else f'{failures} FAILURE(S)'}")
    return failures


if __name__ == "__main__":
    sys.exit(main())
