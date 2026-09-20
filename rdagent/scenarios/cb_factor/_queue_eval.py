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
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_SEEDS_PATH = _HERE / "data" / "queue_seeds_20260920.json"


def load_seeds() -> list[dict]:
    with open(_SEEDS_PATH, encoding="utf-8") as f:
        return json.load(f)["seeds"]


def eval_config_for(factor_name: str) -> dict | None:
    for s in load_seeds():
        if s["factor_name"] == factor_name and s.get("status") == "registered":
            return s["eval_config"]
    return None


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
        p = Path(myakshare_path) / "data_storage/exploration/rdagent_cb_snapshot_v2.parquet"
        _SNAP = pd.read_parquet(p)
        _SNAP["coupon_sched"] = _SNAP["coupon_sched"].fillna("")
    return _SNAP


def _import_evaluators(myakshare_path: str):
    import sys

    p = str(Path(myakshare_path) / "research_layer" / "factor_evaluation")
    if p not in sys.path:
        sys.path.insert(0, p)
    if myakshare_path not in sys.path:
        sys.path.insert(0, myakshare_path)
    import defensive_eval as de
    import terms_eval as te

    return de, te


def _month_end_dates(df: pd.DataFrame) -> np.ndarray:
    m = df["trade_date"] // 100
    return df.groupby(m)["trade_date"].max().sort_values().to_numpy()


def evaluate_defensive(myakshare_path: str, matrix: pd.DataFrame) -> dict:
    """matrix: trade_date-indexed hold{0,1} panel. Month-end sampling:
    decision at month-end t applies to month t->t+1 (gate[i]=h[i-1], first
    month dropped). Sub-basket = hold==1 names; empty sub-basket = cash month.
    peer = full-pool equal-weight always-on (same gplearn cost口径).
    """
    de, _ = _import_evaluators(myakshare_path)
    snap = _snapshot(myakshare_path)
    me = _month_end_dates(snap)
    hold_me = matrix.loc[matrix.index.isin(me)]
    hold_me = hold_me.sort_index()
    me_dates = [d for d in hold_me.index if d in set(me)]
    hold_me = hold_me.loc[me_dates]

    px = snap[["trade_date", "ts_code", "close"]].dropna()
    px_me = px[px["trade_date"].isin(set(me_dates))]
    piv_close = px_me.pivot(index="trade_date", columns="ts_code", values="close").sort_index()
    close_me = {int(d): piv_close.loc[d].dropna() for d in piv_close.index}

    gross, gate, sets = [], [], []
    for prev, cur in zip(me_dates[:-1], me_dates[1:]):
        sp, sc = close_me[int(prev)], close_me[int(cur)]
        h_prev = hold_me.loc[prev]
        hold_names = set(h_prev.index[h_prev.fillna(0) > 0.5])
        common = sp.index.intersection(sc.index)
        if len(common) == 0:
            continue
        if hold_names:
            sel = common.intersection(pd.Index(list(hold_names)))
            if len(sel) == 0:
                gross.append(0.0)
                gate.append(False)
                sets.append(frozenset())
            else:
                gross.append(float((sc[sel] / sp[sel] - 1.0).mean()))
                gate.append(True)
                sets.append(frozenset(sel))
        else:
            gross.append(0.0)  # cash month: zero gross, gate=False
            gate.append(False)
            sets.append(frozenset())
    sizes = np.array([len(s) for s in sets], dtype=float)
    overlaps = np.array([len(sets[k] & sets[k + 1]) for k in range(len(sets) - 1)], dtype=float)
    years = (pd.Timestamp(str(me_dates[-1])) - pd.Timestamp(str(me_dates[1]))).days / 365.25

    # peer = full pool always-on, aligned to the SAME month ends
    pool = _pool_panel(myakshare_path, de)
    pg = pool["gross"]
    pg = pg[1:]  # align: drop first month like the gate series
    n = min(len(gross), len(pg))
    peer_net, _ = de.gated_net(np.ones(n, dtype=bool), pg[-n:], pool["sizes"][-n:],
                               pool["overlaps"][-(n - 1):] if n > 1 else pool["overlaps"][-1:],
                               de.SIDE_MAIN)
    peer_ann = de.ann_from_net(peer_net, years)

    panel = {
        "dates": me_dates[1:][-n:], "gross": np.asarray(gross[-n:]),
        "sizes": sizes[-n:], "overlaps": overlaps[-(n - 1):] if n > 1 else overlaps[-1:],
        "years": years,
    }
    rep = de.evaluate_defensive_gate(
        panel, np.asarray(gate[-n:], dtype=bool), peer_net=peer_net, peer_ann=peer_ann)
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
                out[f"{k}.{k2}"] = v2
        elif isinstance(v, (list, tuple)):
            out[k] = json.dumps(v, ensure_ascii=False, default=str)
        else:
            out[k] = v
    return out


def evaluate(queue: str, myakshare_path: str, factor_name: str,
             matrix: pd.DataFrame) -> dict:
    cfg = eval_config_for(factor_name)
    if cfg is None:
        return {"queue": queue, "queue_error": f"no registered seed for {factor_name}"}
    if queue == "defensive":
        return evaluate_defensive(myakshare_path, matrix)
    if queue == "terms":
        de, te = _import_evaluators(myakshare_path)
        snap = _snapshot(myakshare_path)
        if "state_entry" in cfg:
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
        return _flatten(rep)
    return {"queue": queue, "queue_error": f"unknown queue {queue}"}
