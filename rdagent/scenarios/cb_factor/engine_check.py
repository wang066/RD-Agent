"""P5 construction-diversity / dead-axis-rhythm / pseudo-wide-section checks.

Standalone, host-testable module for the 2026-09-11 fifth-round mining fixes.
Three independent gates share one philosophy: the generator must vary the
ECONOMICS, not the mold.

1. Engine diversity (two-dimensional):
   - L0 skeleton: AST with identifiers/strings/numbers normalized to
     placeholders; md5 over statement keys. Detects exact template reuse.
   - L1 blueprint: additionally collapses ATOMIC component calls
     (rolling/rank/zscore/... from a FIXED conf list) to a single ATOM node,
     so only the assembly pattern above the atoms is compared. This is the
     cap-counting unit ("drawing" vs "parts").
   - A same-blueprint sibling only consumes a cap slot when its monthly-IC
     RHYTHM also matches (|Spearman| >= rhythm_exemption_threshold): same
     construction with a genuinely different rhythm is a legitimate family
     application and is exempt.
2. Dead-axis statistic-family reskin: monthly-IC rhythm correlation against a
   frozen reference set of factors already REJECTed for dead-axis membership
   (two-sided: mirrors ride the same exposure). Single-layer conviction by
   design - the reference set carries the prior verdict, rhythm similarity
   transfers it.
3. Pseudo-wide sections: month-end cross-sections with <abs_nunique distinct
   values (or nunique/width < ratio) on >= month_frac of valid month-ends.
   Discrete-but-time-varying factors are exempt via the per-bond
   across-month evolution median (cohort step functions sit at ~1).

All thresholds live in conf.py (env prefix CB_FACTOR_) and are frozen by the
batch8 offline replay before deployment; none of them reads data beyond the
loop's own IS evaluation window (20180101-20260201).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULT_ATOM_COMPONENTS = (
    "rolling,ewm,shift,diff,pct_change,rank,quantile,clip,winsorize,zscore,"
    "z_scale,standardize,log,exp,sqrt,abs,sign,tanh,mean,std,var,median,sum,"
    "cumsum,ffill,bfill,fillna,dropna,reset_index,set_index"
)


# --------------------------------------------------------------------------
# AST structural keys
# --------------------------------------------------------------------------
def _func_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _parse(source: str) -> ast.Module:
    return ast.parse(source)


def _expr_key(node: ast.AST, atoms: set[str], collapse: bool) -> str:
    """Structural key of an expression subtree.

    Identifiers -> _V, string constants -> _S, other constants -> _C; function
    and method names are preserved (they carry structure); attribute access on
    data -> ._A. With collapse=True, any Call whose function name is in the
    atom set collapses to ATOM regardless of its internals.
    """
    if collapse and isinstance(node, ast.Call) and _func_name(node.func) in atoms:
        return "ATOM"
    if isinstance(node, ast.Call):
        fn = _func_name(node.func) or "?"
        args = [_expr_key(a, atoms, collapse) for a in node.args]
        kws = [f"{k.arg}={_expr_key(k.value, atoms, collapse)}" for k in node.keywords if k.arg]
        return f"{fn}({','.join(args + kws)})"
    if isinstance(node, ast.BinOp):
        return (
            f"({_expr_key(node.left, atoms, collapse)}{type(node.op).__name__}"
            f"{_expr_key(node.right, atoms, collapse)})"
        )
    if isinstance(node, ast.UnaryOp):
        return f"{type(node.op).__name__}({_expr_key(node.operand, atoms, collapse)})"
    if isinstance(node, ast.BoolOp):
        inner = f",{type(node.op).__name__}.".join(_expr_key(v, atoms, collapse) for v in node.values)
        return f"Bool({inner})"
    if isinstance(node, ast.Compare):
        parts = [_expr_key(node.left, atoms, collapse)]
        for op, cmp in zip(node.ops, node.comparators):
            parts.append(type(op).__name__)
            parts.append(_expr_key(cmp, atoms, collapse))
        return f"Cmp({','.join(parts)})"
    if isinstance(node, ast.IfExp):
        return (f"IfExp({_expr_key(node.test, atoms, collapse)};"
                f"{_expr_key(node.body, atoms, collapse)};"
                f"{_expr_key(node.orelse, atoms, collapse)})")
    if isinstance(node, ast.Name):
        return "_V"
    if isinstance(node, ast.Attribute):
        return f"{_expr_key(node.value, atoms, collapse)}._A"
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return "_S"
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return "_C"
        return f"K{type(node.value).__name__}"
    if isinstance(node, ast.Subscript):
        return f"{_expr_key(node.value, atoms, collapse)}[{_expr_key(node.slice, atoms, collapse)}]"
    if isinstance(node, ast.Slice):
        parts = [_expr_key(s, atoms, collapse) if s is not None else "" for s in (node.lower, node.upper, node.step)]
        return f"Slice({':'.join(parts)})"
    if isinstance(node, ast.Lambda):
        return f"Lambda({_expr_key(node.body, atoms, collapse)})"
    if isinstance(node, (ast.Tuple, ast.List)):
        inner = ",".join(_expr_key(e, atoms, collapse) for e in node.elts)
        return f"Seq[{inner}]"
    # generic fallback: node type + child expression keys
    children = []
    for _, value in ast.iter_fields(node):
        items = value if isinstance(value, list) else [value]
        for it in items:
            if isinstance(it, ast.expr):
                children.append(_expr_key(it, atoms, collapse))
            elif isinstance(it, ast.AST):
                children.append(type(it).__name__)
    return f"{type(node).__name__}({','.join(children)})"


def _stmt_key(node: ast.stmt, atoms: set[str], collapse: bool) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        body = ";".join(_stmt_key(s, atoms, collapse) for s in node.body)
        return f"def{len(node.args.args)}:{body}"
    if isinstance(node, ast.Assign):
        return "A:" + _expr_key(node.value, atoms, collapse)
    if isinstance(node, ast.AugAssign):
        return "A:" + f"{type(node.op).__name__}({_expr_key(node.target, atoms, collapse)},{_expr_key(node.value, atoms, collapse)})"
    if isinstance(node, ast.Return):
        return "R:" + (_expr_key(node.value, atoms, collapse) if node.value is not None else "None")
    if isinstance(node, ast.If):
        return (f"If({_expr_key(node.test, atoms, collapse)}):"
                + ";".join(_stmt_key(s, atoms, collapse) for s in node.body)
                + "else:" + ";".join(_stmt_key(s, atoms, collapse) for s in node.orelse))
    if isinstance(node, ast.For):
        return ("For:" + ";".join(_stmt_key(s, atoms, collapse) for s in node.body)
                + "|o:" + ";".join(_stmt_key(s, atoms, collapse) for s in node.orelse))
    if isinstance(node, ast.Expr):
        return "E:" + _expr_key(node.value, atoms, collapse)
    # comments/docstrings and anything else: structural type only
    return type(node).__name__


def skeleton_keys(source: str, atom_components: str = DEFAULT_ATOM_COMPONENTS) -> dict:
    """Return {l0_signature, l1_blueprint, complexity_score, n_statements}."""
    atoms = {a.strip() for a in atom_components.split(",") if a.strip()}
    tree = _parse(source)
    l0 = hashlib.md5(";".join(_stmt_key(s, atoms, False) for s in tree.body).encode()).hexdigest()[:16]
    l1 = hashlib.md5(";".join(_stmt_key(s, atoms, True) for s in tree.body).encode()).hexdigest()[:16]

    op_types = (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp)
    ops = 0
    consts = 0
    for n in ast.walk(tree):
        if isinstance(n, op_types):
            ops += 1
        elif isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            if abs(float(n.value)) not in (0.0, 1.0, 100.0):
                consts += 1
    return {
        "l0_signature": l0,
        "l1_blueprint": l1,
        "complexity_score": ops + consts,
        "n_statements": len(tree.body),
    }


# --------------------------------------------------------------------------
# Rule-based known-engine detectors (cap unit; calibrated once on the batch8
# audit grouping, then FROZEN - structural patterns only, no factor names).
# Multi-tag by design: one construction can sit in several molds.
# --------------------------------------------------------------------------
def _code_without_docstrings(source: str) -> str:
    tree = _parse(source)
    parts = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue  # module/function docstrings never carry structural signal
        parts.append(ast.unparse(stmt))
    return "\n".join(parts)


def detect_family(source: str) -> list[str]:
    """Structural mold tags. The LLM rewrites statement decomposition every
    time (temp variables inlined differently), so motifs are matched on the
    unparsed code, not on the AST hash."""
    code = _code_without_docstrings(source)
    tags: list[str] = []
    has_gate = re.search(r"(?:np\.)?(?:minimum|min)\s*\(", code) is not None
    has_z2z = re.search(r"\bz\w{0,12}\s*-\s*z\w{0,12}", code) is not None
    # robust or plain cross-sectional z-standardization of >= 2 legs
    z_std_count = len(re.findall(
        r"1\.4826|\bmad\b|-?\s*mean_[a-z]{1,3}\)?\s*/\s*std", code))
    # closed-form / library OLS with a residual leg
    has_ols = re.search(
        r"lstsq|pinv|np\.linalg|Sxy|Syy|Sxx|cov_[a-z]{1,3}\s*/\s*var_[a-z]{1,3}"
        r"|\bbeta\b\s*\*|-?\s*beta\s*\*", code) is not None
    has_resid_sub = re.search(r"-\s*beta\s*\*|\bresid\b", code) is not None
    # decile bucketing via any of the three real-world spellings
    has_bucket = re.search(
        r"floor\s*\(\s*10(?:\.0)?\s*\*|qcut|pd\.cut|\bdecile", code) is not None
    has_two_key_group = re.search(r"groupby\s*\(\s*\[", code) is not None
    has_rank = re.search(r"\.rank\s*\(", code) is not None
    # centered-interaction amplifier: (x-0.5)*(y-0.5) on ranks/z-scores
    has_centered_interact = re.search(
        r"\(\s*\w+\s*-\s*0\.5\s*\)\s*\*\s*\(\s*\w+\s*-\s*0\.5\s*\)", code) is not None

    if has_z2z or z_std_count >= 2:
        tags.append("z_gap")
    if has_gate and z_std_count >= 1:
        tags.append("min_gate_z")
    if (has_ols and has_resid_sub) or (has_ols and has_z2z is False and re.search(r"lstsq|Sxy|Syy", code)):
        tags.append("ols_resid")
    if has_bucket and has_two_key_group and has_rank:
        tags.append("decile_cohort")
    if has_centered_interact:
        tags.append("centered_interaction")
    return tags


# --------------------------------------------------------------------------
# Pseudo-wide section (cohort step function) gate
# --------------------------------------------------------------------------
def pseudo_wide_section(
    matrix: pd.DataFrame,
    min_bonds: int = 10,
    abs_nunique: int = 10,
    ratio: float = 0.1,
    month_frac: float = 0.5,
    min_evolution: float = 3.0,
    abs_frac: float = 0.65,
) -> dict:
    """Flag matrices whose month-end cross-sections carry (almost) no variation.

    The newbond_decay_60d fingerprint: single-month nunique 10-18 on 380-402
    bond sections (degenerate_frac 0.702). A discrete-but-time-varying factor
    (state/event constructions, e.g. downrev_intent_state at 0.485) is exempt
    via the per-bond across-month nunique median - UNLESS the degeneration is
    so absolute (>= abs_frac of all valid month-ends) that no exemption
    applies. Calibration gap on batch8: 0.485 vs 0.702, next candidate 0.371.
    """
    if matrix.empty:
        return {"flag": False, "reason": "empty"}
    idx = pd.Series(matrix.index.values)
    month_ends = set(idx.groupby(idx // 100).max().tolist())
    me = matrix.loc[[d for d in matrix.index if d in month_ends]]
    valid = degenerate = 0
    for _, row in me.iterrows():
        r = row.dropna()
        if len(r) < min_bonds:
            continue
        valid += 1
        nu = int(r.nunique())
        if nu < abs_nunique or nu / len(r) < ratio:
            degenerate += 1
    if valid == 0:
        return {"flag": False, "reason": "no_valid_months", "valid_months": 0}
    frac = degenerate / valid
    covered = me.count(axis=0) >= 12
    evolution = float(me.nunique(axis=0)[covered].median()) if bool(covered.any()) else 0.0
    flag = ((frac >= month_frac) and (evolution < min_evolution)) or (frac >= abs_frac)
    return {
        "flag": bool(flag),
        "degenerate_frac": round(frac, 3),
        "valid_months": valid,
        "bond_evolution": evolution,
    }


# --------------------------------------------------------------------------
# Monthly-IC rhythm correlation (shared by engine cap 2D rule and dead-axis)
# --------------------------------------------------------------------------
def rhythm_corr(a: list, b: list, min_months: int = 24) -> tuple[float | None, int]:
    """Spearman over common month-ends; series = [[date, ic], ...]."""
    da = {int(d): v for d, v in a if v is not None and np.isfinite(v)}
    db = {int(d): v for d, v in b if v is not None and np.isfinite(v)}
    common = sorted(set(da) & set(db))
    if len(common) < min_months:
        return None, len(common)
    rho, _ = spearmanr([da[d] for d in common], [db[d] for d in common])
    if not np.isfinite(rho):
        return None, len(common)
    return float(rho), len(common)


def load_dead_axis_refs(path: str | Path) -> dict[str, list]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def dead_axis_hit(
    ic_series: list, refs: dict[str, list], threshold: float, min_months: int = 24
) -> dict:
    """Two-sided: a mirror of a dead factor rides the same exposure."""
    best_name, best_rho, best_n = None, 0.0, 0
    for name, series in refs.items():
        rho, n = rhythm_corr(ic_series, series, min_months)
        if rho is not None and abs(rho) > abs(best_rho):
            best_name, best_rho, best_n = name, rho, n
    hit = bool(best_name is not None and abs(best_rho) >= threshold)
    return {"hit": hit, "closest_ref": best_name, "ic_rhythm_corr": round(best_rho, 4), "n_months": best_n}


# --------------------------------------------------------------------------
# Worker-local engine registry (cap window + 2D rhythm exemption)
# --------------------------------------------------------------------------
class EngineRegistry:
    """Persistent per-worker registry of accepted factor blueprints.

    The three mining workers do NOT share the gitignore volume (verified
    2026-09-11), so the registry is worker-local by design: cap semantics are
    "per worker per window", with the per-worker cap set so that the aggregate
    across three workers matches the intended batch cap. Accepted events are
    additionally appended to a shared JSONL log for host-side audit.
    """

    def __init__(self, path: str | Path, window_hours: float = 24.0, max_entries: int = 400):
        self.path = Path(path)
        self.window_hours = window_hours
        self.max_entries = max_entries
        self.entries: list[dict] = []
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self.entries = json.loads(self.path.read_text(encoding="utf-8")).get("entries", [])
            except Exception:  # noqa: BLE001 - corrupt registry -> start clean
                self.entries = []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"entries": self.entries}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def _prune(self, now: float) -> None:
        keep_ms = self.window_hours * 3 * 3600
        self.entries = [e for e in self.entries if now - e["ts"] <= keep_ms]
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

    def cap_state(
        self,
        candidate_ic: list,
        cap: int,
        rhythm_threshold: float,
        min_months: int = 24,
    ) -> dict:
        """Rhythm cap (v3, calibration-driven): count window-accepted factors
        whose monthly-IC rhythm matches the candidate, regardless of
        construction. Evidence (batch8 replay): re-rolls sit at |corr|>=0.79
        (z_gap roe<->leverage 0.796, chase<->upvol -0.821) while legitimate
        same-mold family applications sit <=0.41 and random cross pairs
        median 0.109 / p90 0.381; threshold 0.5 sits inside the gap.
        Construction fingerprints (L0/L1/tags) are recorded in the registry
        for host-side audit but do NOT gate - AST detection proved unstable
        against statement re-decomposition (9/14 recall, 12.5% false merge).
        """
        now = time.time()
        self._prune(now)
        window = [e for e in self.entries if now - e["ts"] <= self.window_hours * 3600]
        counting, closest = 0, {"name": None, "rhythm_corr": 0.0}
        for e in window:
            rho, _ = rhythm_corr(candidate_ic, e.get("ic_series") or [], min_months)
            if rho is not None and abs(rho) >= rhythm_threshold:
                counting += 1
                if abs(rho) > abs(closest["rhythm_corr"]):
                    closest = {"name": e["name"], "rhythm_corr": round(rho, 3)}
        return {"count": counting, "window_entries": len(window), "closest": closest,
                "capped": bool(counting >= cap)}

    def add(self, name: str, l0_signature: str, l1_blueprint: str, family: list[str] | None,
            ic_series: list) -> None:
        self.entries.append({
            "name": name, "ts": time.time(), "l0_signature": l0_signature,
            "l1_blueprint": l1_blueprint, "family": family, "ic_series": ic_series,
        })
        self._prune(time.time())
        self.save()


def append_event(log_path: str | Path, payload: dict) -> None:
    """Append-only shared event log (single line, O_APPEND). Best-effort."""
    try:
        import socket

        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        row = {"worker": socket.gethostname()[:24], **payload}
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except Exception:  # noqa: BLE001 - observability must never kill the loop
        pass
