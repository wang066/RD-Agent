"""Pre-registered queue evaluation host (defensive / terms queues).

Loaded by the runner's eval subprocess via importlib from an absolute path
(the f-string only injects ~8 lines; the 2026-09-20 f-string triple-brace
history forbids growing it). All real logic lives here and in the myAKShare
evaluators (research_layer/factor_evaluation/{defensive_eval,terms_eval}.py).

Framework: myAKShare docs/strategy_research/rdagent_queue_framework_20260920.md
Seed table: data/queue_seeds_20260920.json (S0 four-element gate embedded).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_SEEDS_PATH = _HERE / "data" / "queue_seeds_20260920.json"


def load_seeds() -> list[dict]:
    with open(os.environ.get("CB_FACTOR_QUEUE_SEEDS_PATH") or _SEEDS_PATH, encoding="utf-8") as f:
        return json.load(f)["seeds"]


def eval_config_for(factor_name: str) -> dict | None:
    for s in load_seeds():
        if s["factor_name"] == factor_name and s.get("status") == "registered":
            return s["eval_config"]
    return None


def frozen_event_spec(hypothesis: str, queue: str) -> dict | None:
    """Registered binary event tasks have a deterministic spec; the LLM only codes it."""
    if queue not in ("terms", "defensive_xse"):
        return None
    match = re.search(r"\[QUEUE_SEED:([A-Z]+-\d+)\]", str(hypothesis))
    if not match:
        return None
    seed = next((s for s in load_seeds() if s["seed_id"] == match[1]
                 and s.get("status") == "registered" and s.get("queue") == queue), None)
    if seed is None or not seed["eval_config"].get("output_contract"):
        return None
    cfg = seed["eval_config"]
    if queue == "defensive_xse" and cfg.get("output_contract") == "profit_cash_filter_v1":
        return {
            "factor_name": seed["factor_name"], "expected_direction": "+",
            "description": seed["construction"] + " Output exactly 0.0/1.0 for EVERY input bond-day. The evaluator samples month ends; do not resample, shift, forward-fill, rank or negate this daily state. Select only the four declared columns before copying. Missing/nonfinite financial values mean keep=1.",
            "formulation": "0 iff BOTH stk_eps and stk_ocfps are finite AND stk_eps > 0 AND stk_ocfps < 0; otherwise 1. Exactly one row for every input (trade_date, ts_code).",
            "variables": {k: k for k in ["trade_date", "ts_code", "stk_eps", "stk_ocfps"]},
        }
    if queue != "terms":
        raise ValueError("unsupported frozen filter contract")
    if cfg["output_contract"] != "event_indicator_v1":
        raise ValueError("unsupported event output contract")
    if cfg["flag"] == "notice":
        fields = ["fr_notice_open"]
        formula = "1 iff fr_notice_open == 1 and previous observed fr_notice_open == 0 within the SAME ts_code sorted by trade_date; no previous row means 0. Otherwise 0."
    elif cfg["flag"] == "revise" and cfg.get("first_count") == 1:
        fields = ["revise_days_since", "revise_count"]
        formula = "1 iff revise_days_since == 0 AND revise_count == 1, otherwise 0. Do not substitute the first event observed in the sample for count == 1."
    else:
        raise ValueError("no frozen binary specification for this event seed")
    return {
        "factor_name": seed["factor_name"],
        "description": seed["construction"] + " FROZEN event_indicator_v1: return exactly 0.0/1.0 for EVERY input bond-day. No holding-window occupancy, premium weighting, clipping, ranks or sign multiplication. The expected_direction concerns subsequent returns, not the indicator value. Select ONLY the listed columns BEFORE copy/sort/groupby. h5/20/60 are evaluator horizons, never factor parameters.",
        "formulation": formula,
        "variables": {k: k for k in ["trade_date", "ts_code"] + fields},
        "expected_direction": cfg["direction"],
    }


def check_event_contract(myakshare_path: str, factor_name: str, matrix: pd.DataFrame) -> dict | None:
    cfg = eval_config_for(factor_name)
    if not cfg or not cfg.get("output_contract"):
        return None
    _, te = _import_evaluators(myakshare_path, terms_only=True)
    return te.validate_event_indicator(_snapshot(myakshare_path), matrix, cfg)


_SNAP: pd.DataFrame | None = None
_POOL_CACHE: dict | None = None


def _pool_panel(myakshare_path: str, de) -> dict:
    """Full-pool month-end panel, built once per subprocess and shared by
    every defensive factor evaluation (build_monthly_pool is ~10s on the
    685k-row snapshot)."""
    global _POOL_CACHE
    if _POOL_CACHE is None:
        _POOL_CACHE = de.build_monthly_pool(_snapshot(myakshare_path))
    return _POOL_CACHE


def _snapshot(myakshare_path: str) -> pd.DataFrame:
    """Column-pruned schema-v2 snapshot, loaded once per subprocess."""
    global _SNAP
    if _SNAP is None:
        p = Path(os.environ.get("CB_FACTOR_DATA_SNAPSHOT_PATH") or
                 (Path(myakshare_path) / "data_storage/exploration/rdagent_cb_snapshot_v2_1.parquet"))
        columns = None
        if os.environ.get("CB_FACTOR_QUEUE") == "terms":
            columns = ["ts_code", "trade_date", "open", "close", "year_left", "conv_value",
                       "coupon_sched", "ytm_rt", "maturity_redeem_price", "fr_notice_open",
                       "fr_days_since_nocall", "put_days_since", "revise_days_since",
                       "revise_count", "no_revise_days_since"]
        elif os.environ.get("CB_FACTOR_QUEUE") == "defensive_xse" and any(
            s.get("eval_config", {}).get("snapshot_only") for s in load_seeds()
        ):
            columns = ["ts_code", "trade_date", "open", "close", "stk_eps", "stk_ocfps"]
        _SNAP = pd.read_parquet(p, columns=columns)
        if "coupon_sched" in _SNAP:
            _SNAP["coupon_sched"] = _SNAP["coupon_sched"].fillna("")
    return _SNAP


def _import_evaluators(myakshare_path: str, *, terms_only: bool = False):
    import sys

    p = str(Path(myakshare_path) / "research_layer" / "factor_evaluation")
    if p not in sys.path:
        sys.path.insert(0, p)
    if myakshare_path not in sys.path:
        sys.path.insert(0, myakshare_path)
    import terms_eval as te
    de = None
    if not terms_only:
        import defensive_eval as de

    return de, te


def _month_end_dates(df: pd.DataFrame) -> np.ndarray:
    m = df["trade_date"] // 100
    return df.groupby(m)["trade_date"].max().sort_values().to_numpy()


def evaluate_defensive(myakshare_path: str, matrix: pd.DataFrame) -> dict:
    """matrix: trade_date-indexed hold{0,1} panel (r1 canonical口径).

    Decision at month-end t_s applies to the month (t_s, t_e]: entry =
    first-next-trading-day open after t_s, exit likewise after t_e - the
    SAME pairing as defensive_eval.build_monthly_panel (r0's close-to-close
    sub-basket与 next-open peer 的口径分裂已修,评审第1条).
    Sub-basket = hold(t_s)>0.5 names ∩ month rets; empty = cash month.
    peer = full-pool always-on (same canonical panel); the panel's per-bond
    rets matrix feeds the price-bucket stratified random peer (disclosure).
    """
    de, _ = _import_evaluators(myakshare_path)
    snap = _snapshot(myakshare_path)
    panel = _pool_panel(myakshare_path, de)
    sig = panel["_sig_dates"]
    rets = panel["_rets"]
    hold = matrix.sort_index()
    hold_me = hold.loc[hold.index.isin(set(sig))]

    gross, gate, sets = [], [], []
    for i, d in enumerate(sig):
        r = rets.iloc[i].dropna()
        if d in hold_me.index:
            h = hold_me.loc[d]
            names = set(h.index[h.fillna(0) > 0.5])
            sub = r.index[r.index.isin(names)]
        else:
            sub = pd.Index([])
        if len(sub):
            gross.append(float(r[sub].mean()))
            gate.append(True)
            sets.append(frozenset(sub))
        else:
            gross.append(0.0)  # cash month
            gate.append(False)
            sets.append(frozenset())
    sizes = np.array([len(s) for s in sets], dtype=float)
    overlaps = np.array(
        [len(sets[k] & sets[k + 1]) for k in range(len(sets) - 1)], dtype=float
    ) if len(sets) > 1 else np.array([], dtype=float)

    sub_panel = {
        "dates": sig, "gross": np.asarray(gross, dtype=float),
        "sizes": sizes, "overlaps": overlaps, "years": panel["years"],
        "panel": "next_open_canonical_subbasket",
        "_close_me": panel["_close_me"], "_sig_dates": sig, "_rets": rets,
    }
    # peer = FULL POOL always-on on the same canonical pairing (the sub-panel's
    # implicit peer would be the sub-basket itself - wrong by construction)
    peer_net, _ = de.gated_net(np.ones(len(panel["gross"]), dtype=bool),
                               panel["gross"], panel["sizes"], panel["overlaps"],
                               de.SIDE_MAIN)
    peer_ann = de.ann_from_net(peer_net, panel["years"])
    rep = de.evaluate_defensive_gate(sub_panel, np.asarray(gate, dtype=bool),
                                     rets_matrix=rets,
                                     peer_net=peer_net, peer_ann=peer_ann)
    rep["queue"] = "defensive"
    return _flatten(rep)


def _filtered_flag_events(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """兼容旧调用入口；嵌套筛选由宿主共享选择器解释。"""
    _, te = _import_evaluators("", terms_only=True)
    return te.extract_seed_events(df, cfg)


def _state_entry_events_impl(te, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """兼容旧 smoke 调用；联合条件先筛选，再取每券首次。"""
    return te.state_entry_events(df, cfg)


def _flatten(rep: dict) -> dict:
    """Nested evaluator report -> flat metrics dict for the runner's metrics
    DataFrame (columns must be scalars)."""
    out: dict = {"queue": rep.get("queue")}
    for k, v in rep.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                out[f"{k}.{k2}"] = json.dumps(v2, ensure_ascii=False, default=str) if isinstance(v2, (dict, list, tuple)) else v2
        elif isinstance(v, (list, tuple)):
            out[k] = json.dumps(v, ensure_ascii=False, default=str)
        else:
            out[k] = v
    return out


def evaluate_defensive_xse(myakshare_path: str, matrix: pd.DataFrame) -> dict:
    """Cross-sectional defensive filter (r2): always-invested month-end bond
    selection (DEF-6/DEF-7 form). Verdict gates come from xse_eval (X-G
    series: stratified random peer as the randomization test - off/placebo
    semantics are void for a never-cash filter)."""
    import sys as _sys
    from pathlib import Path as _P

    p = str(_P(myakshare_path) / "research_layer" / "factor_evaluation")
    if p not in _sys.path:
        _sys.path.insert(0, p)
    import xse_eval as xe

    panel = _pool_panel(myakshare_path, _import_evaluators(myakshare_path)[0])
    hold = matrix.sort_index()
    rep = xe.evaluate_xse_filter(panel, hold)
    rep["queue"] = "defensive_xse"
    return _flatten(rep)


def evaluate(queue: str, myakshare_path: str, factor_name: str,
             matrix: pd.DataFrame) -> dict:
    cfg = eval_config_for(factor_name)
    if cfg is None:
        return {"queue": queue, "queue_error": f"no registered seed for {factor_name}"}
    if cfg.get("snapshot_only"):
        if queue != "defensive_xse" or cfg.get("output_contract") != "profit_cash_filter_v1":
            raise ValueError("snapshot_only requires an audited defensive_xse contract")
        snap = _snapshot(myakshare_path)
        if (snap.empty or cfg["end_date"] > 20260831
                or snap.trade_date.min() < cfg["start_date"] or snap.trade_date.max() > cfg["end_date"]):
            raise ValueError("snapshot outside frozen research window")
        _, te = _import_evaluators(myakshare_path, terms_only=True)
        bad = (np.isfinite(snap.stk_eps) & np.isfinite(snap.stk_ocfps)
               & snap.stk_eps.gt(0) & snap.stk_ocfps.lt(0))
        contract = te.validate_binary_indicator(snap, matrix, snap.loc[~bad])
        common = {"queue": queue, "snapshot_only": True, "accepted": False,
                  "promoted_diag": False, "generic_ic": "NOT_RUN", "warehouse_dedup": "NOT_RUN",
                  "asof_status": "SNAPSHOT_FIELDWISE_PIT_REPORT_PERIOD_UNVERIFIED",
                  "matrix_contract": contract}
        if contract["status"] != "PASS":
            return _flatten({**common, "status": "DATA_INVALID", "queue_error": "SPEC_MISMATCH"})
        # 冻结的最近邻DEF-10，使用同一历史快照；不扫描当前全仓参考矩阵。
        ref = snap.assign(value=(~snap.stk_ocfps.le(0)).astype(float)).pivot(
            index="trade_date", columns="ts_code", values="value")
        dates = _month_end_dates(snap)
        correlations = matrix.reindex(dates).corrwith(ref.reindex(dates), axis=1, method="spearman").dropna()
        similarity = float(correlations.abs().median()) if len(correlations) else float("nan")
        common["def10_dedup"] = {"median_abs_corr": similarity, "months": len(correlations), "threshold": .7}
        if len(correlations) < 24:
            return _flatten({**common, "status": "DIAGNOSTIC_ONLY", "queue_error": "DEDUP_INSUFFICIENT_MONTHS"})
        if similarity >= .7:
            return _flatten({**common, "status": "DIAGNOSTIC_ONLY", "queue_error": "REDUNDANT_DEF10"})
        return _flatten({**evaluate_defensive_xse(myakshare_path, matrix), **common, "status": "DIAGNOSTIC_ONLY"})
    if queue == "defensive":
        return evaluate_defensive(myakshare_path, matrix)
    if queue == "defensive_xse":
        return evaluate_defensive_xse(myakshare_path, matrix)
    if queue == "terms":
        de, te = _import_evaluators(myakshare_path, terms_only=True)
        snap = _snapshot(myakshare_path)
        contract = te.validate_event_indicator(snap, matrix, cfg) if cfg.get("output_contract") else None
        if contract and contract["status"] != "PASS":
            return _flatten({"queue": "terms", "queue_error": "SPEC_MISMATCH: event indicator differs from frozen seed",
                             "event_contract": contract, "promoted_diag": False})
        events, violations = te.extract_seed_events(snap, cfg)
        rep = te.evaluate_terms_event(
            snap, None, cfg["direction"], stratify_pred=cfg.get("stratify"),
            events_override=events, asof_violations_override=violations,
            premium_order=cfg.get("premium_order"))
        rep["queue"] = "terms"
        if contract:
            rep["event_contract"] = contract
        return _flatten(rep)
    return {"queue": queue, "queue_error": f"unknown queue {queue}"}
