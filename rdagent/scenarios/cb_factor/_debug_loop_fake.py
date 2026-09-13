# -*- coding: utf-8 -*-
"""Full-loop fake-LLM repro for the 2026-09-13 rollout stall (zero tokens).

Runs CBFactorRDLoop for 3 loops with every LLM call faked by one canned
JSON that satisfies the hypothesis/spec/feedback parsers (coding gets
non-code and fails -> skip_loop_error path, same as live Loop 0).
"""

import os

SB = "/app/RD-Agent/git_ignore_folder/debug_loop"
for k, v in {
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
}.items():
    os.environ[k] = v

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

from rdagent.scenarios.cb_factor.loop import CB_PROP_SETTING, CBFactorRDLoop

loop = CBFactorRDLoop(CB_PROP_SETTING())
import asyncio

asyncio.run(loop.run(loop_n=3))
print("REPRO LOOP FINISHED", flush=True)
