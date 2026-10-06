"""Offline: frozen run seed path must reach proposal and evaluator alike."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile

spec = importlib.util.spec_from_file_location("queue_eval", Path(__file__).with_name("_queue_eval.py"))
qe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qe)
assert json.loads(qe._flatten({"omissions": {20: {"MISSING_EXIT": 1}}})["omissions.20"])["MISSING_EXIT"] == 1
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / "seeds.json"
    p.write_text(json.dumps({"seeds": [{"factor_name": "probe", "status": "registered", "eval_config": {"kind": "terms", "flag": "notice", "direction": "-"}}]}))
    prior = os.environ.get("CB_FACTOR_QUEUE_SEEDS_PATH")
    os.environ["CB_FACTOR_QUEUE_SEEDS_PATH"] = str(p)
    try:
        assert qe.load_seeds()[0]["factor_name"] == "probe"
        assert qe.eval_config_for("probe")["flag"] == "notice"
        assert qe.eval_config_for("unknown") is None
    finally:
        if prior is None:
            os.environ.pop("CB_FACTOR_QUEUE_SEEDS_PATH", None)
        else:
            os.environ["CB_FACTOR_QUEUE_SEEDS_PATH"] = prior
print("seed path smoke OK")
