# -*- coding: utf-8 -*-
"""Resume smoke for cb_factor loop cross-run trace continuation (2026-09-15).

Fake-LLM + fully sandboxed (cwd is chdir'd into git_ignore_folder/debug_resume
BEFORE importing rdagent, so the log trace root and resume discovery both
anchor to the sandbox). Zero real LLM quota, zero real volume/warehouse
writes, watchdog disabled. Run INSIDE a worker container:

    python /app/RD-Agent/rdagent/scenarios/cb_factor/_smoke_test_resume.py all

Phases (normally orchestrated by ``all`` as isolated subprocesses, because
each CLI process owns one import-time trace dir):
  fresh <n>            fresh session of n loops; prints "RUN_DIR <dir>"
  resume_latest <n>    main(resume="latest", loop_n=n)
  resume_path <p> <n>  main(path=<pickle>, loop_n=n)  (mid-loop resume case)
  corrupt              plant a corrupt newest pickle; resume must fall back
                       to a fresh session and complete (exit 0)
  legacy_pickle <p>    legacy-session migration: copy pickle <p>, strip the
                       combo-digest scenario fields, re-pickle OUTSIDE log/,
                       reload with CBFactorRDLoop.load(checkout=False);
                       fields must be backfilled and the scenario prompt
                       build must work (2026-09-16 old-pickle regression)
  all                  run every phase and assert on disk state
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

RD_ROOT = "/app/RD-Agent"
SB = f"{RD_ROOT}/git_ignore_folder/debug_resume"

_ENV = {
    "CB_FACTOR_FACTOR_OUTPUT_PATH": f"{SB}/out",
    "CB_FACTOR_REJECTED_OUTPUT_PATH": f"{SB}/rej",
    "CB_FACTOR_EVAL_SCRATCH_PATH": f"{SB}/scratch",
    "CB_FACTOR_SHARED_CACHE_ROOT": f"{SB}/cache",
    "CB_FACTOR_WORKSPACE_ROOT": f"{SB}/workspaces",
    "CB_FACTOR_ENGINE_REGISTRY_PATH": f"{SB}/engine_registry.json",
    "CB_FACTOR_CACHE_STRICT": "1",
    "CB_FACTOR_DEDUP_SINGLE_PASS": "1",
    "CB_FACTOR_HEAVY_SLOTS": "2",
    "CB_FACTOR_EVAL_V2": "1",
    "CB_FACTOR_FORWARD_TAIL_FILL": "nan",
    "CB_FACTOR_USE_TRIAL_OUTPUT": "1",
    "CB_FACTOR_PROMPT_V2": "1",
    "CB_FACTOR_MAX_FACTORS_PER_ROUND": "1",
    "CB_FACTOR_DEDUP_FIRST": "1",
    "CB_FACTOR_ACCEPT_GUARD": "1",
    "CB_FACTOR_DEDUP_MIN_EFF_MONTHS": "12",
    "CB_FACTOR_HYPOTHESIS_INPUT_TOKENS": "24000",
    "CB_FACTOR_SPEC_INPUT_TOKENS": "24000",
    "CB_FACTOR_STALL_WATCHDOG": "0",
}

os.environ.update(_ENV)
if len(sys.argv) > 1 and sys.argv[1] == "all":
    shutil.rmtree(SB, ignore_errors=True)  # reproducible sandbox per smoke run
Path(SB).mkdir(parents=True, exist_ok=True)
os.chdir(SB)
sys.path.insert(0, RD_ROOT)
Path("log").mkdir(parents=True, exist_ok=True)

CANNED = (
    '{"hypothesis": "issuer OCF coverage burden separates fundamental '
    'redemption pressure", "reason": "credit axis", "concise_reason": "c", '
    '"concise_observation": "o", "concise_justification": "j", '
    '"concise_knowledge": "k", "debug_stall_factor": {"description": "d", '
    '"formulation": "f", "variables": {}, "expected_direction": "+1"}, '
    '"Observations": "o", "Feedback for Hypothesis": "f", '
    '"New Hypothesis": "n", "Reasoning": "r", "Replace Best Result": "no", '
    '"final_decision": false, "final_feedback": "not good"}'
)

from rdagent.oai.llm_utils import APIBackend as _get_backend

_BE_CLS = type(_get_backend())


def _fake(self, *a, **kw):
    print(f"[FAKE-LLM] call #{getattr(_fake, 'n', 0) + 1}", flush=True)
    _fake.n = getattr(_fake, "n", 0) + 1
    return CANNED


def _fake_emb(self, *a, **kw):
    return [[0.0] * 8]


_BE_CLS.build_messages_and_create_chat_completion = _fake
_BE_CLS.create_embedding = _fake_emb


def _load_readonly(run_dir: str | Path):
    """Load the newest pickle of a run dir WITHOUT checkout/truncate/writes."""
    from rdagent.scenarios.cb_factor.loop import CBFactorRDLoop

    return CBFactorRDLoop.load(run_dir, checkout=False)


def phase_fresh(n: int) -> None:
    import asyncio

    from rdagent.scenarios.cb_factor.loop import CB_PROP_SETTING, CBFactorRDLoop

    loop = CBFactorRDLoop(CB_PROP_SETTING())
    asyncio.run(loop.run(loop_n=n))
    print(f"RUN_DIR {loop.session_folder.parent}", flush=True)


def phase_resume_latest(n: int) -> None:
    from rdagent.scenarios.cb_factor import loop as loop_mod

    loop_mod.main(resume="latest", loop_n=n)


def phase_resume_path(p: str, n: int) -> None:
    from rdagent.scenarios.cb_factor import loop as loop_mod

    loop_mod.main(path=p, loop_n=n)


def phase_corrupt() -> None:
    import os
    import time

    from rdagent.log.conf import LOG_SETTINGS
    from rdagent.scenarios.cb_factor import _resume
    from rdagent.scenarios.cb_factor import loop as loop_mod

    plant_dir = Path("log") / "9999_corrupt_plant"
    target = plant_dir / "__session__" / "0" / "0_direct_exp_gen"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"not a pickle at all")
    # backdate every other session pickle so the plant provably wins discovery
    old = time.time() - 10_000_000
    for p in Path("log").glob("*/__session__/*/*_*"):
        if p != target:
            os.utime(p, (old, old))
    assert _resume.find_latest_session() == target, "plant must be the discovered target"
    loop_mod.main(resume="latest", loop_n=1)  # must fall back, not raise
    assert target.exists(), "corrupt plant file must not be deleted"
    # the fallback runs in THIS process's import-time trace dir (created at
    # import, so a "new dir appeared" check would be vacuous)
    fresh_dir = Path(LOG_SETTINGS.trace_path)
    assert fresh_dir != plant_dir
    assert (fresh_dir / "__session__" / "0" / "4_record").exists(), (
        f"fallback session must complete loop 0 under {fresh_dir}"
    )
    print(f"CORRUPT FALLBACK OK -> fresh session {fresh_dir}", flush=True)


def phase_legacy_pickle(p: str) -> None:
    """A session pickled by pre-combo-digest code lacks three CBFactorScenario
    fields; unpickling must backfill them instead of crashing later in
    get_scenario_all_desc/combo_digest (worker crash-restart loop). The object
    is copied out of a real session pickle, stripped, re-pickled OUTSIDE log/
    (resume discovery must never see the mutant; the source pickle file itself
    is never modified) and reloaded end to end."""
    import pickle

    from rdagent.scenarios.cb_factor.loop import CBFactorRDLoop

    src = Path(p)
    assert src.is_file(), f"source pickle missing: {src}"
    orig = _load_readonly(src)
    orig_loops = set(orig.loop_trace)
    orig_hist = _hist_sig(orig.trace.hist)
    assert orig_loops, "source session must have recorded loops"

    scen = orig.trace.scen
    fields = ("_combo_digest_cache", "_combo_digest_sig", "_combo_digest_instruction")
    present = [a for a in fields if hasattr(scen, a)]
    assert len(present) == 3, f"expected 3 combo-digest fields on the scenario, found {present}"
    for a in fields:
        delattr(scen, a)

    mutant = Path("legacy_migrate") / "legacy_session.pickle"
    mutant.parent.mkdir(exist_ok=True)
    with mutant.open("wb") as f:
        pickle.dump(orig, f)

    loop = CBFactorRDLoop.load(str(mutant), checkout=False)
    migrated = loop.trace.scen
    assert set(loop.loop_trace) == orig_loops, f"loop numbering lost: {set(loop.loop_trace)}"
    assert _hist_sig(loop.trace.hist) == orig_hist, "trace.hist changed across migration"
    assert migrated._combo_digest_cache is None, "_combo_digest_cache must backfill to None"
    assert migrated._combo_digest_sig is None, "_combo_digest_sig must backfill to None"
    assert isinstance(migrated._combo_digest_instruction, str) and migrated._combo_digest_instruction, (
        "_combo_digest_instruction must be backfilled from prompts.yaml"
    )
    # the real prompt-build path must not raise AttributeError on legacy state
    desc = migrated.get_scenario_all_desc()
    assert migrated._combo_digest_instruction in desc
    assert "Combo digest" in desc
    print(
        f"LEGACY PICKLE MIGRATION OK -> loops={sorted(orig_loops)} hist={len(orig_hist)} "
        f"instruction_chars={len(migrated._combo_digest_instruction)}",
        flush=True,
    )


def _sh(*args: str) -> str:
    r = subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        raise SystemExit(f"SMOKE PHASE FAILED: {args} (rc={r.returncode})")
    return r.stdout


def _hist_sig(entries) -> list:
    """Address-free projection of trace.hist entries (default reprs embed
    object ids, which differ across processes by construction)."""
    out = []
    for exp, fb in entries:
        out.append(
            (
                " ".join(str(getattr(exp, "hypothesis", "")).split())[:200],
                str(getattr(fb, "hypothesis_evaluation", "") or getattr(fb, "observations", ""))[:200],
                getattr(fb, "final_decision", None),
            )
        )
    return out


def phase_all() -> None:
    # --- A: fresh session, 3 loops ------------------------------------
    out = _sh("fresh", "3")
    run_dir = [ln for ln in out.splitlines() if ln.startswith("RUN_DIR")][0].split()[1]
    a = _load_readonly(run_dir)
    n_steps = len(a.steps)
    assert len(a.trace.hist) == 3, f"hist={len(a.trace.hist)}"
    assert set(a.loop_trace) == {0, 1, 2}, set(a.loop_trace)
    assert a.step_idx[2] == n_steps, a.step_idx
    hist_a = _hist_sig(a.trace.hist)
    print(f"A fresh: run_dir={run_dir} loops=3 hist=3 latest={a.loop_trace[2][-1].step_idx}", flush=True)

    # --- B: resume latest, 2 MORE loops -------------------------------
    _sh("resume_latest", "2")
    b = _load_readonly(run_dir)  # same run dir: checkout=True reuses it
    assert len(b.trace.hist) == 5, f"hist={len(b.trace.hist)}"
    assert _hist_sig(b.trace.hist[:3]) == hist_a, "old trace.hist entries changed"
    assert set(b.loop_trace) == {0, 1, 2, 3, 4}, set(b.loop_trace)
    assert set(b.loop_prev_out) == {3, 4}, f"prune failed: {set(b.loop_prev_out)}"
    assert b.step_idx[4] == n_steps
    print("B resume_latest: numbering continued at 3-4, hist 3->5, prune kept only new loops", flush=True)

    # --- C: mid-loop resume from loop 2's first-step pickle -----------
    mid = Path(run_dir) / "__session__" / "2" / "0_direct_exp_gen"
    assert mid.exists()
    _sh("resume_path", str(mid), "2")
    c = _load_readonly(run_dir)
    assert set(c.loop_trace) == {0, 1, 2, 3, 4}, set(c.loop_trace)
    assert len(c.trace.hist) == 5, len(c.trace.hist)
    assert c.step_idx[2] == n_steps, "in-flight loop 2 must complete"
    assert set(c.loop_prev_out) == {2, 3, 4}, f"in-flight prune: {set(c.loop_prev_out)}"
    print("C resume_path(mid-loop): loop 2 completed, 2 new loops, in-flight kept", flush=True)

    # --- D: corrupt newest pickle -> fresh fallback --------------------
    _sh("corrupt")
    print("D corrupt fallback OK", flush=True)

    # --- E: legacy (pre-combo-digest) pickle migration ------------------
    newest = sorted(
        (Path(run_dir) / "__session__").glob("*/*_*"),
        key=lambda f: (int(f.parent.name), int(f.name.split("_")[0])),
    )[-1]
    _sh("legacy_pickle", str(newest))
    print("E legacy pickle migration OK", flush=True)

    print("ALL RESUME SMOKE ASSERTIONS PASSED (fresh/resume_latest/mid-loop/corrupt/legacy_pickle)", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "fresh":
        phase_fresh(int(sys.argv[2]))
    elif mode == "resume_latest":
        phase_resume_latest(int(sys.argv[2]))
    elif mode == "resume_path":
        phase_resume_path(sys.argv[2], int(sys.argv[3]))
    elif mode == "corrupt":
        phase_corrupt()
    elif mode == "legacy_pickle":
        phase_legacy_pickle(sys.argv[2])
    elif mode == "all":
        phase_all()
    else:
        raise SystemExit(f"unknown mode {mode}")
