# -*- coding: utf-8 -*-
"""In-container smoke for the 2026-09-12 batch-3 prompt/feedback loop.

No real LLM calls: APIBackend is monkeypatched for the feedback test. Checks:
1. trace trimming keeps only the last N full rounds (older = one line);
2. the hypothesis prepare_context budget path runs and records
   prompt_metrics.jsonl;
3. max_factors_per_round=1 keeps exactly one task with the declared direction;
4. scenario caches (semantic map) invalidate when the warehouse changes;
5. the feedback 'Replace Best Result' decision is computed by code and
   overrides the model's answer when no factor qualifies.
"""

import os

SB = "/app/RD-Agent/git_ignore_folder/batch3_smoke"
os.environ["CB_FACTOR_FACTOR_WAREHOUSE_PATH"] = f"{SB}/warehouse"
os.environ["CB_FACTOR_FACTOR_OUTPUT_PATH"] = f"{SB}/out"
os.environ["CB_FACTOR_REJECTED_OUTPUT_PATH"] = f"{SB}/rej"
os.environ["CB_FACTOR_SHARED_CACHE_ROOT"] = f"{SB}/cache"
os.environ["CB_FACTOR_PROMPT_V2"] = "1"
os.environ["CB_FACTOR_MAX_FACTORS_PER_ROUND"] = "1"

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

SBP = Path(SB)
(SBP / "warehouse").mkdir(parents=True, exist_ok=True)

from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING
from rdagent.scenarios.cb_factor.proposal import (
    CBFactorHypothesis2Experiment,
    CBFactorHypothesisGen,
    _trimmed_history,
)
from rdagent.scenarios.cb_factor.scen import CBFactorScenario


def mk_trace(n: int) -> SimpleNamespace:
    hist = []
    for i in range(n):
        exp = SimpleNamespace(
            hypothesis=f"hyp {i}: axis {i % 3} with some explanation text",
            sub_tasks=[],
            result=pd.DataFrame([{"factor": f"f{i}", "IC_mean": 0.01 * i, "tier1_retention": 0.2}]),
        )
        fb = SimpleNamespace(
            observations=f"observation {i}",
            hypothesis_evaluation=f"eval {i}",
            new_hypothesis=f"new hyp {i}",
            decision=False,
        )
        hist.append((exp, fb))
    return SimpleNamespace(hist=hist)


trace = mk_trace(8)

# ---------------- 1. trimmed history ----------------
text = _trimmed_history(trace, 2, 18)
assert "Older trials condensed" in text, "condensed header missing"
assert text.count("# Trial ") == 2, f"expected exactly 2 full rounds, got {text.count('# Trial ')}"
assert "hyp 5" in text, "older hypothesis one-liners missing"
assert "hyp 6" in text and "hyp 7" in text, "kept rounds must render full detail"
print("trimmed history OK: 8 rounds -> 2 full + 6 one-liners")

# ---------------- 2. budgeted hypothesis gen + metrics ----------------
# (2026-09-13: budgeting moved from prepare_context into gen(), where the
# real system prompt exists and is measured — the metrics line now comes
# from gen(); prepare_context still returns the raw trimmed history)
gen = CBFactorHypothesisGen(CBFactorScenario())
ctx, flag = gen.prepare_context(trace)
assert flag is True
assert "Older trials condensed" in ctx["hypothesis_and_feedback"]

import rdagent.scenarios.cb_factor.proposal as proposal_mod


class _FakeHypBackend:
    def build_messages_and_create_chat_completion(self, *a, **kw):
        return json.dumps(
            {"hypothesis": "budgeted hyp", "reason": "r", "concise_reason": "c"}
        )


proposal_mod.APIBackend = _FakeHypBackend
hyp = gen.gen(trace)
assert hyp.hypothesis == "budgeted hyp"
metrics = (SBP / "cache" / "prompt_metrics.jsonl").read_text().strip().splitlines()
hyp_lines = [json.loads(l) for l in metrics if json.loads(l)["stage"] == "hypothesis"]
assert hyp_lines, metrics
assert hyp_lines[-1]["tokens_in"] <= hyp_lines[-1]["budget"], hyp_lines[-1]
print(f"budgeted gen() OK + prompt_metrics.jsonl written "
      f"(tokens_in={hyp_lines[-1]['tokens_in']} <= {hyp_lines[-1]['budget']})")

# The real backend validates JSON before convert_response; S0 is an object.
from pydantic import TypeAdapter
from unittest.mock import patch
from rdagent.core.exception import FactorEmptyError

payload = {
    "hypothesis": "S0 probe", "reason": "r",
    "s0": {"counterparty": "holder", "mechanism": "forced selling",
           "predictions": ["p1", "p2"], "fields_asof": "announcement T+1"},
}


class _TypedHypBackend:
    calls = 0

    def build_messages_and_create_chat_completion(self, *a, **kw):
        self.__class__.calls += 1
        response = json.dumps(payload)
        TypeAdapter(kw["json_target_type"]).validate_json(response)
        return response


with patch.object(CB_FACTOR_SETTING, "queue", "defensive_xse"), \
     patch.object(CB_FACTOR_SETTING, "freegen_enabled", True), \
     patch.object(proposal_mod, "APIBackend", _TypedHypBackend):
    accepted = gen.gen(trace)
    assert "counterparty=holder" in accepted.reason
    # Exercise the corrective call's response type too, without network IO.
    with patch.object(gen, "convert_response", side_effect=[ValueError("retry probe"), accepted]):
        assert gen.gen(trace) is accepted
    assert _TypedHypBackend.calls == 3
    del payload["s0"]["fields_asof"]
    try:
        gen.gen(trace)
    except FactorEmptyError:
        pass
    else:
        raise AssertionError("incomplete S0 must still fail")
print("nested S0 primary/retry parsing and incomplete-S0 rejection OK")

# ---------------- 3. one factor per round + direction ----------------
h2e = CBFactorHypothesis2Experiment()
resp = json.dumps(
    {
        "alpha_one": {"description": "d1", "formulation": "f1", "expected_direction": "+1"},
        "beta_two": {"description": "d2", "formulation": "f2", "expected_direction": "-1"},
    }
)
exp = h2e.convert_response(resp, SimpleNamespace(hypothesis="h"), trace)
assert len(exp.sub_tasks) == 1, [t.factor_name for t in exp.sub_tasks]
assert exp.sub_tasks[0].factor_name == "alpha_one"
assert exp.sub_tasks[0].expected_direction == 1
print("one-factor-per-round OK: kept alpha_one (+1 declared), dropped beta_two")

# ---------------- 4. semantic map invalidates on warehouse change ----------------
sc = CBFactorScenario()
wh = SBP / "warehouse"
pd.DataFrame({"trade_date": [20180131], "A": [1.0]}).to_parquet(wh / "factor_a.parquet")
m1 = sc.existing_factors
assert "factor_a" in m1
pd.DataFrame({"trade_date": [20180131], "A": [1.0]}).to_parquet(wh / "factor_b.parquet")
m2 = sc.existing_factors
assert m2 is not m1 and "factor_b" in m2 and "factor_a" in m2
print("semantic-map cache invalidation OK: new landing visible next call")

# ---------------- 5. code-side replace-best decision ----------------
from rdagent.scenarios.cb_factor import runner as runner_mod


class _FakeBackend:
    def __init__(self):
        self.calls = 0

    def build_messages_and_create_chat_completion(self, *a, **kw):
        self.calls += 1
        return json.dumps(
            {
                "Observations": "model says great",
                "Feedback for Hypothesis": "fh",
                "New Hypothesis": "nh",
                "Reasoning": "r",
                "Replace Best Result": "yes",
            }
        )


runner_mod.APIBackend = _FakeBackend
fb_gen = runner_mod.CBFactorExperiment2Feedback(None)

def _run_feedback(result_df):
    exp_obj = SimpleNamespace(sub_tasks=[], hypothesis="h", result=result_df)
    trace_obj = SimpleNamespace(
        hist=[], get_sota_hypothesis_and_experiment=lambda: None
    )
    return fb_gen.generate_feedback(exp_obj, trace_obj)

weak = pd.DataFrame([{"factor": "x", "accepted": True, "tier1_retention": 0.1}])
fb1 = _run_feedback(weak)
assert fb1.decision is False, "model 'yes' must be overridden when nothing qualifies"
assert "System override" in fb1.observations

strong = pd.DataFrame([{"factor": "y", "accepted": True, "tier1_retention": 0.5}])
fb2 = _run_feedback(strong)
assert fb2.decision is True, "qualifying factor must set replace-best"

not_accepted = pd.DataFrame([{"factor": "z", "accepted": False, "tier1_retention": 0.9}])
fb3 = _run_feedback(not_accepted)
assert fb3.decision is False, "non-accepted factor must never replace best"
print("replace-best decision override OK: weak=no, qualifying=yes, unaccepted=no")

print("\nBATCH-3 CONTAINER SMOKE PASSED")
