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
    if queue != "terms":
        return None
    match = re.search(r"\[QUEUE_SEED:([A-Z]+-\d+)\]", str(hypothesis))
    if not match:
        return None
    seed = next((s for s in load_seeds() if s["seed_id"] == match[1]
                 and s.get("status") == "registered" and s.get("queue") == queue), None)
    if seed is None or not seed["eval_config"].get("output_contract"):
        return None
    cfg = seed["eval_config"]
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
        _SNAP = pd.read_parquet(p, columns=columns)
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
    """Flag events (days_since==0) narrowed by row-level conditions
    (TERM-2: conv_value_lt / year_left_lt evaluated on the event row)."""
    _, te = _import_evaluators("")
    col = te.FLAG_COLS[cfg["flag"]]
    events, violations = te.extract_events(df, col)
    idx = df.set_index(["ts_code", "trade_date"])
    keep = []
    for _, ev in events.iterrows():
        key = (ev["ts_code"], ev["trade_date"])
        if key not in idx.index:
            continue
        row = idx.loc[key]
        ok = True
        if "conv_value_lt" in cfg and not (
            np.isfinite(row.get("conv_value", np.nan)) and row["conv_value"] < cfg["conv_value_lt"]
        ):
            ok = False
        if ok and "year_left_lt" in cfg and not (
            np.isfinite(row.get("year_left", np.nan)) and row["year_left"] < cfg["year_left_lt"]
        ):
            ok = False
        if ok:
            keep.append(ev)
    return pd.DataFrame(keep), violations


def _state_entry_events_impl(te, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """First crossing of a state condition, per bond (TERM-3).
    cfg: {year_left_lt: 1.5, pbp_pctile_min: 0.7}. pbp (pure-bond premium) is
    computed only on the candidate event dates' cross-sections (a few hundred
    dates x ~500 bonds); events carry a pbp_band stratify column."""
    cand = df[df["year_left"] < cfg["year_left_lt"]].sort_values("trade_date")
    if len(cand) == 0:
        return pd.DataFrame(columns=["ts_code", "trade_date", "pbp_band"])
    first = cand.groupby("ts_code", as_index=False).first()[["ts_code", "trade_date"]]
    ev_dates = set(first["trade_date"].astype(int))
    day_rows = df[df["trade_date"].isin(ev_dates)].copy()
    day_rows["pbp"] = te.pure_bond_premium(day_rows)
    day_rows["pbp_pctile"] = day_rows.groupby("trade_date")["pbp"].rank(pct=True)
    med = day_rows.groupby("trade_date")["pbp"].transform("median")
    day_rows["pbp_band"] = np.where(day_rows["pbp"] >= med, "high", "low")
    idx = day_rows.set_index(["ts_code", "trade_date"])
    rows = []
    for _, r in first.iterrows():
        key = (r["ts_code"], int(r["trade_date"]))
        if key not in idx.index:
            continue
        row = idx.loc[key]
        p = row.get("pbp_pctile")
        if not np.isfinite(p):
            continue
        if p >= cfg.get("pbp_pctile_min", 0.0):
            rows.append({"ts_code": r["ts_code"], "trade_date": key[1],
                         "pbp_band": row.get("pbp_band")})
    return pd.DataFrame(rows)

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
        if contract or cfg.get("premium_order") or cfg.get("first_count") is not None or cfg.get("flag") == "notice":
            events, violations = te.extract_seed_events(snap, cfg)
            rep = te.evaluate_terms_event(
                snap, None, cfg["direction"], events_override=events,
                asof_violations_override=violations, premium_order=cfg.get("premium_order"))
        elif "state_entry" in cfg:
            events = _state_entry_events_impl(te, snap, cfg["state_entry"])
            rep = te.evaluate_terms_event(
                snap, None, cfg["direction"], stratify_pred=cfg.get("stratify"),
                events_override=events)
        else:
            if cfg.get("events_filter"):
                events, violations = _filtered_flag_events(snap, cfg)
                rep = te.evaluate_terms_event(
                    snap, cfg["flag"], cfg["direction"], stratify_pred=cfg.get("stratify"),
                    events_override=events, asof_violations_override=violations)
            else:
                rep = te.evaluate_terms_event(
                    snap, cfg["flag"], cfg["direction"], stratify_pred=cfg.get("stratify"))
        rep["queue"] = "terms"
        if contract:
            rep["event_contract"] = contract
        return _flatten(rep)
    return {"queue": queue, "queue_error": f"unknown queue {queue}"}
