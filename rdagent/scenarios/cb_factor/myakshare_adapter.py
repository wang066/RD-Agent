"""Run one allowlisted, published CB factor through myAKShare's daily scout."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

PROPOSAL_KEYS = {"probe_id", "factor", "hypothesis", "kill_criterion"}
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ScoutProtocolError(RuntimeError):
    """Scout execution or feedback failed the adapter contract."""


def _queue(proposal, allowed_factors, run_id, start, end):
    if not isinstance(proposal, dict) or proposal.keys() != PROPOSAL_KEYS:
        raise ValueError("expected only probe_id, factor, hypothesis and kill_criterion")
    if any(not isinstance(v, str) or not v.strip() or len(v) > 2000 for v in proposal.values()):
        raise ValueError("proposal values must be nonblank strings of at most 2000 characters")
    if not all(IDENTIFIER.fullmatch(v) for v in (run_id, proposal["probe_id"], proposal["factor"])):
        raise ValueError("invalid run, probe or factor identifier")
    if proposal["factor"] not in allowed_factors:
        raise ValueError("factor is outside the trusted published-factor list")
    for day in (start, end):
        if type(day) is not int or not 10_000_000 <= day <= 20260831:
            raise ValueError("expected YYYYMMDD within the visible research window")
        datetime.strptime(str(day), "%Y%m%d")
    if start >= end:
        raise ValueError("window start must precede end")
    return {
        "scout_id": run_id,
        "defaults": {
            "asset": "convertible_bond", "mode": "daily_short", "source_policy": "jsl_first",
            "data_backend": "clickhouse", "max_asof_date": end,
            "window": dict(start=start, end=end, open_load_start=start, open_load_end=end),
        },
        "probes": [{**proposal, "candidates": [proposal["factor"]]}],
    }


def _invalid_number(value):
    raise ValueError(f"invalid JSON number {value}")


def _digest(stdout, queue, output):
    try:
        response = json.loads(stdout, parse_constant=_invalid_number)
        probe = queue["probes"][0]
        record, = response["results"]
        if response["scout_id"] != queue["scout_id"] or any(record[k] != probe[k] for k in PROPOSAL_KEYS):
            raise ValueError("run or probe identity mismatch")
        decision, reason = record["decision"], record["reason"]
        if decision not in {"KEEP", "KILL"} or any(not isinstance(v, str) for v in (reason, record["status"])):
            raise ValueError("invalid decision or status")
        evidence = record.get("daily_short")
        if decision == "KEEP" or reason == "DAILY_SHORT_NO_OBSERVATIONS":
            path = (output / "probes" / probe["probe_id"] / "daily_short.json").resolve()
            if not path.is_relative_to(output) or Path(record["evidence_path"]).resolve() != path:
                raise ValueError("unexpected evidence path")
            identity = tuple(evidence[k] for k in ("track", "execution_mode", "pit_status"))
            expected_identity = ("cb_daily_short_horizon", "next_open", "PIT_PENDING")
            if record["asset"] != "convertible_bond" or identity != expected_identity:
                raise ValueError("unexpected diagnostic identity")
            cost, metrics = evidence["cost_bps"], evidence["metrics"]
            if type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0:
                raise ValueError("invalid diagnostic cost")
            if metrics.keys() != {"H1", "H2", "H3", "H5"}:
                raise ValueError("invalid diagnostic horizons")
            counts = [row["observations"] for row in metrics.values()]
            if any(type(v) is not int or v < 0 for v in counts):
                raise ValueError("invalid observation count")
            expected = ("KEEP", "DAILY_SHORT_DIAGNOSTIC") if any(counts) else (
                "KILL", "DAILY_SHORT_NO_OBSERVATIONS"
            )
            saved = json.loads(path.read_text(encoding="utf-8"), parse_constant=_invalid_number)
            if (decision, reason) != expected or saved != evidence:
                raise ValueError("decision or evidence mismatch")
        elif evidence is not None:
            raise ValueError("unexpected evidence on rejected probe")
        fields = ("probe_id", "factor", "status", "decision", "reason", "config_hash", "blocked_by_registry",
                  "daily_short", "evidence_path")
        return {"scout_id": queue["scout_id"], **{k: record[k] for k in fields if k in record}}
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
        raise ScoutProtocolError("invalid myAKShare scout response or evidence") from error


def submit(proposal, *, allowed_factors, myakshare_root, registry_db, run_dir, start, end,
           python=sys.executable, timeout=120):
    """Use trusted paths/allowlist. The child writes to the existing registry supplied by the caller."""
    root = Path(myakshare_root).resolve(strict=True)
    db = Path(registry_db).resolve(strict=True)
    if not (root / "research_layer/factor_lab/scout.py").is_file() or not db.is_file() or not db.stat().st_size:
        raise ValueError("expected a myAKShare checkout and existing registry")
    folder = Path(run_dir).absolute()
    run_id = "rd-" + uuid4().hex
    queue = _queue(proposal, allowed_factors, run_id, start, end)
    folder.mkdir()
    config = folder / "proposal.json"
    config.write_text(json.dumps(queue, ensure_ascii=False), encoding="utf-8")
    # Registry run identity includes the output directory's basename.
    output = folder.resolve() / run_id
    try:
        result = subprocess.run(
            [str(Path(python).absolute()), "-m", "research_layer.factor_lab.scout", "--queue", str(config.resolve()),
             "--output-dir", str(output), "--registry-db", str(db), "--workers", "1"],
            cwd=root, shell=False, capture_output=True, encoding="utf-8", timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as error:
        raise ScoutProtocolError("myAKShare scout could not complete") from error
    if result.returncode:
        raise ScoutProtocolError(f"myAKShare scout exited with status {result.returncode}")
    return _digest(result.stdout, queue, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("--myakshare-root", required=True, type=Path)
    parser.add_argument("--registry-db", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--allow-factor", required=True, action="append")
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--end", required=True, type=int)
    parser.add_argument("--python", default=sys.executable, type=Path)
    args = vars(parser.parse_args(argv))
    try:
        proposal = json.loads(args.pop("proposal").read_text(encoding="utf-8-sig"))
        digest = submit(proposal, allowed_factors=args.pop("allow_factor"), **args)
    except (ValueError, OSError, ScoutProtocolError) as error:
        parser.exit(1, str(error) + chr(10))
    print(json.dumps(digest, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
