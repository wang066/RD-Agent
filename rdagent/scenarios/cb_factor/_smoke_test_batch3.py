# -*- coding: utf-8 -*-
"""Host-side unit smoke for _prompt_budget (batch-3), no rdagent install
needed: rdagent.log is stubbed and the tokenizer falls back to chars/3."""

import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

# --- stub rdagent.log so the module loads standalone ---
_rd = types.ModuleType("rdagent")
_log = types.ModuleType("rdagent.log")


class _Logger:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        print("[warn]", *a)


_log.rdagent_logger = _Logger()
_rd.log = _log
sys.modules.setdefault("rdagent", _rd)
sys.modules.setdefault("rdagent.log", _log)

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_pb", HERE / "_prompt_budget.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)


class _Setting:
    def __init__(self, root):
        self.shared_cache_root = str(root)


def test_trim() -> None:
    text = "x" * 3000
    trimmed, cut = pb.trim_to_tokens(text, 100)  # ~300 chars budget
    assert len(trimmed) < len(text) and cut > 0 and trimmed.endswith("[trimmed]")
    t2, c2 = pb.trim_to_tokens("short", 100)
    assert t2 == "short" and c2 == 0
    print("trim_to_tokens OK")


def test_budget() -> None:
    b = pb.PromptBudget("unit", 10_000)
    out = b.assemble(
        required=[("spec", "must stay: " + "R" * 300)],
        optional=[("hist", "H" * 60_000), ("last", "L" * 6_000)],
    )
    assert "must stay" in out
    assert b.tokens_in <= 10_000, b.tokens_in
    assert b.sha and len(b.sha) == 12
    assert any(c.startswith("hist:") for c in b.cuts), b.cuts
    print(f"assemble-with-trim OK: tokens_in={b.tokens_in}, cuts={b.cuts}")

    b2 = pb.PromptBudget("unit2", 10_000)
    out2 = b2.assemble(required=[("small", "ok")], optional=[("tiny", "t" * 30)])
    assert not b2.cuts and b2.tokens_in < 100
    assert "ok" in out2 and "t" in out2
    print("assemble-under-budget OK: no cuts")

    # required alone over budget -> refuse to send
    b3 = pb.PromptBudget("unit3", 50)
    try:
        b3.assemble(required=[("huge", "Q" * 10_000)], optional=[])
        raise AssertionError("over-budget required parts must raise")
    except RuntimeError as e:
        assert "refusing" in str(e)
    print("over-budget refusal OK")


def test_record() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        b = pb.PromptBudget("unit-rec", 1000)
        b.assemble(required=[("a", "aaa")], optional=[("b", "b" * 9_000)])
        b.record(_Setting(root), extra={"round": 7}, retry=0)
        lines = (root / "prompt_metrics.jsonl").read_text().strip().splitlines()
        rec = json.loads(lines[-1])
        assert rec["stage"] == "unit-rec" and rec["round"] == 7 and rec["cuts"]
        # no shared root -> no-op, no exception
        b.record(types.SimpleNamespace())
    print("record/metrics OK")


if __name__ == "__main__":
    test_trim()
    test_budget()
    test_record()
    print("\nBATCH-3 HOST UNIT SMOKE PASSED")
