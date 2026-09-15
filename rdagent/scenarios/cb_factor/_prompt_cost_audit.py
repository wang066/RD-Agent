"""Offline prompt/token cost audit for the cb_factor mining loop (2026-09-15).

Measures what the semantic factor catalog (and the other idea-level scenario
blocks) actually cost per LLM stage, without touching the live pipeline:

1. ``collect``  - streams a read-only collector program into a running worker
   container via ``docker exec -i <c> python -``. The collector walks the
   newest (or given) run directory under /app/RD-Agent/log, summarizes every
   ``token_cost`` / ``debug_llm`` / ``debug_tpl`` pickle to one JSON line and
   prints them on stdout. Nothing inside the container is written. It also
   renders the CURRENT semantic map from the real warehouse (same code path
   the loop uses) so catalog coverage (shown vs declared per theme) and exact
   tokenizer counts come from the authoritative implementation.
2. ``analyze``  - host-side aggregation of the collected JSONL files plus the
   shared ``prompt_metrics.jsonl`` and the warehouse parquet mtimes: per-stage
   token totals, per-template block composition (catalog / performance digest
   / report context), catalog coverage, budget-headroom trend and an estimate
   of what stage isolation would save per round.

Usage (host, from the RD-Agent repo root):

    python rdagent/scenarios/cb_factor/_prompt_cost_audit.py collect \
        --container cb-mine-2 --out-dir <audit_dir> [--run 2026-09-14_22-43-59-241949]
    python rdagent/scenarios/cb_factor/_prompt_cost_audit.py analyze \
        --audit-dir <audit_dir> --report-dir <report_dir> \
        --prompt-metrics <myAKShare>/data_storage/cache/rdagent_cb/prompt_metrics.jsonl \
        --warehouse <myAKShare>/data_storage/warehouse/factors/convertible_bond

Stdlib only on the host side; the collector uses the container's python env.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

# ---------------------------------------------------------------------------
# Collector program (executed inside the container via `docker exec -i ... python -`)
# ---------------------------------------------------------------------------

COLLECTOR_SRC = r'''
import glob, hashlib, json, os, pickle, re, sys

RUN = os.environ.get("AUDIT_RUN") or sorted(os.listdir("/app/RD-Agent/log"))[-1]
BASE = "/app/RD-Agent/log/" + RUN
print(json.dumps({"kind": "meta", "run": RUN, "base": BASE}), flush=True)

def md5(s):
    return hashlib.md5(s.encode("utf-8", "ignore")).hexdigest()[:16]

# --- 1. debug_tpl: map rendered-text hash -> template uri -------------------
tpl_by_hash = {}
for p in glob.glob(BASE + "/Loop_*/**/debug_tpl/*/*.pkl", recursive=True):
    try:
        d = pickle.load(open(p, "rb"))
        r = str(d.get("rendered") or "")
        if r:
            tpl_by_hash[md5(r)] = d.get("uri")
    except Exception:
        pass

# --- 2. debug_llm: full request/response texts -------------------------------
M_CATALOG = "Existing factor map with economic logic"
M_PERF = "Historical performance digest"
M_REPORT = "External source report context"
M_TAIL = "Translate report claims"

def block(text, start, end):
    i = text.find(start)
    if i < 0:
        return 0
    j = text.find(end, i)
    return (len(text) - i) if j < 0 else (j - i)

for p in sorted(glob.glob(BASE + "/Loop_*/**/debug_llm/*/*.pkl", recursive=True)):
    rel = os.path.relpath(p, BASE)
    parts = rel.split(os.sep)
    loop = parts[0]
    step = parts[1] if len(parts) > 2 else ""
    try:
        d = pickle.load(open(p, "rb"))
    except Exception as e:
        print(json.dumps({"kind": "call", "loop": loop, "step": step, "error": str(e)}), flush=True)
        continue
    sys_text = str(d.get("system") or "")
    usr_text = str(d.get("user") or "")
    rec = {
        "kind": "call", "loop": loop, "step": step,
        "uri": tpl_by_hash.get(md5(sys_text)),
        "start": str(d.get("start")), "end": str(d.get("end")),
        "system_chars": len(sys_text), "user_chars": len(usr_text),
        "resp_chars": len(str(d.get("resp") or "")),
        "b_catalog": block(sys_text, M_CATALOG, "\n" + M_PERF),
        "b_perf": block(sys_text, M_PERF, "\n" + M_REPORT),
        "b_report": block(sys_text, M_REPORT, "\n" + M_TAIL),
        "has_scenario": "Background of the scenario:" in sys_text,
    }
    print(json.dumps(rec), flush=True)

# --- 3. token_cost: real billed tokens per call ------------------------------
for p in sorted(glob.glob(BASE + "/Loop_*/**/token_cost/*/*.pkl", recursive=True)):
    rel = os.path.relpath(p, BASE)
    parts = rel.split(os.sep)
    loop = parts[0]
    step = parts[1] if len(parts) > 2 else ""
    try:
        d = pickle.load(open(p, "rb"))
    except Exception as e:
        print(json.dumps({"kind": "tokens", "loop": loop, "step": step, "error": str(e)}), flush=True)
        continue
    print(json.dumps({
        "kind": "tokens", "loop": loop, "step": step,
        "ts": os.path.basename(p).rsplit(".", 1)[0],
        "model": d.get("model"),
        "prompt_tokens": d.get("prompt_tokens"),
        "completion_tokens": d.get("completion_tokens"),
    }), flush=True)

# --- 4. catalog coverage + tokenizer cross-check from the live code path -----
try:
    sys.path.insert(0, "/app/RD-Agent")
    from rdagent.scenarios.cb_factor.scen import CBFactorScenario
    sc = CBFactorScenario()
    cat = sc.existing_factors
    lines = cat.split("\n")
    total_m = re.match(r"(\d+) factors already exist", lines[0]) if lines else None
    sections, cur = [], None
    for ln in lines:
        if ln.startswith("## "):
            m = re.match(r"## (.+?) \((\d+)\)", ln)
            cur = {"section": m.group(1) if m else ln[3:], "declared": int(m.group(2)) if m else -1, "shown": 0, "with_desc": 0}
            sections.append(cur)
        elif ln.startswith("- ") and cur is not None:
            cur["shown"] += 1
            if " -- " in ln:
                cur["with_desc"] += 1
    print(json.dumps({
        "kind": "coverage", "warehouse_total": int(total_m.group(1)) if total_m else -1,
        "catalog_chars": len(cat), "sections": sections,
    }), flush=True)
    try:
        from rdagent.scenarios.cb_factor._prompt_budget import count_tokens
        full = sc.get_scenario_all_desc()
        print(json.dumps({
            "kind": "tokenize_check",
            "catalog_tokens": count_tokens(cat),
            "full_desc_tokens": count_tokens(full),
            "full_desc_chars": len(full),
        }), flush=True)
    except Exception as e:
        print(json.dumps({"kind": "tokenize_check", "error": str(e)}), flush=True)
except Exception as e:
    print(json.dumps({"kind": "coverage", "error": str(e)}), flush=True)
'''


def cmd_collect(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = ["-e", f"AUDIT_RUN={args.run}"] if args.run else []
    cmd = ["docker", "exec", "-i", *env, args.container, "python", "-"]
    print(f"[collect] {args.container}: {'run=' + args.run if args.run else 'latest run'}", file=sys.stderr)
    proc = subprocess.run(cmd, input=COLLECTOR_SRC.encode("utf-8"), capture_output=True, timeout=1800)
    if proc.returncode != 0:
        print(proc.stderr.decode("utf-8", "ignore")[-4000:], file=sys.stderr)
        raise SystemExit(f"collector exited {proc.returncode} on {args.container}")
    lines = [ln for ln in proc.stdout.decode("utf-8", "ignore").splitlines() if ln.strip().startswith("{")]
    meta = json.loads(lines[0]) if lines and json.loads(lines[0]).get("kind") == "meta" else {}
    run = meta.get("run", args.run or "latest").replace(":", "-")
    out_file = out_dir / f"{args.container}_{run}_calls.jsonl"
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    kinds: dict[str, int] = defaultdict(int)
    for ln in lines:
        try:
            kinds[json.loads(ln).get("kind", "?")] += 1
        except json.JSONDecodeError:
            kinds["unparsable"] += 1
    print(f"[collect] {out_file.name}: {len(lines)} records {dict(kinds)}")
    if proc.stderr.strip():
        print("[collect] container stderr tail:", proc.stderr.decode("utf-8", "ignore")[-1000:], file=sys.stderr)


# ---------------------------------------------------------------------------
# Host-side analysis
# ---------------------------------------------------------------------------


def cmd_analyze(args: argparse.Namespace) -> None:
    audit_dir, report_dir = Path(args.audit_dir), Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(audit_dir.glob("*_calls.jsonl"))
    if not files:
        raise SystemExit(f"no *_calls.jsonl under {audit_dir}; run collect first")

    calls: list[dict] = []
    tokens: list[dict] = []
    coverages: list[dict] = []
    tok_checks: list[dict] = []
    for f in files:
        worker = f.name.split("_2026-")[0]  # container name prefix
        for ln in f.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            rec["worker"] = worker
            k = rec.get("kind")
            if k == "call":
                calls.append(rec)
            elif k == "tokens":
                tokens.append(rec)
            elif k == "coverage":
                coverages.append(rec)
            elif k == "tokenize_check":
                tok_checks.append(rec)

    # ---- chars-per-token calibration per (worker, step) --------------------
    tok_sum: dict[tuple, float] = defaultdict(float)
    tok_n: dict[tuple, int] = defaultdict(int)
    for t in tokens:
        pt = t.get("prompt_tokens")
        if isinstance(pt, (int, float)) and pt:
            key = (t["worker"], t["step"])
            tok_sum[key] += pt
            tok_n[key] += 1
    chars_sum: dict[tuple, float] = defaultdict(float)
    chars_n: dict[tuple, int] = defaultdict(int)
    for c in calls:
        key = (c["worker"], c["step"])
        chars_sum[key] += c.get("system_chars", 0) + c.get("user_chars", 0)
        chars_n[key] += 1
    # global ratio fallback (chars per billed prompt token)
    global_chars = sum(chars_sum.values())
    global_tok = sum(tok_sum.values())
    ratio_global = global_chars / global_tok if global_tok else 3.0

    def est_tokens(chars: float, key: tuple) -> float:
        """Convert chars to billed tokens.

        Per-(worker,step) calibration is only trusted inside the plausible CJK
        band (2.0-5.0 chars/token); token_cost rows can outnumber debug_llm
        rows (retries/embeddings) and produce impossible ratios."""
        if args.chars_per_token:
            return chars / args.chars_per_token
        if tok_sum.get(key) and chars_sum.get(key):
            r = chars_sum[key] / tok_sum[key]
            if 2.0 < r < 5.0:
                return chars / r
        denom = ratio_global if 2.0 < ratio_global < 5.0 else 3.0
        return chars / denom

    # ---- per-template composition ------------------------------------------
    by_uri: dict[tuple, dict] = {}
    for c in calls:
        uri = c.get("uri") or "(no-tpl-match)"
        key = (c["worker"], c["step"], uri)
        d = by_uri.setdefault(key, {"calls": 0, "sys": [], "usr": [], "cat": [], "perf": [], "rep": []})
        d["calls"] += 1
        d["sys"].append(c.get("system_chars", 0))
        d["usr"].append(c.get("user_chars", 0))
        d["cat"].append(c.get("b_catalog", 0))
        d["perf"].append(c.get("b_perf", 0))
        d["rep"].append(c.get("b_report", 0))
    with (report_dir / "callsite_cost.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["worker", "step", "template_uri", "calls", "mean_system_chars", "mean_user_chars",
                    "mean_catalog_chars", "mean_perf_chars", "mean_report_chars",
                    "est_catalog_tokens_per_call", "est_removable_tokens_per_call"])
        for key in sorted(by_uri, key=lambda k: (k[0], k[1], k[2])):
            d = by_uri[key]
            tkey = (key[0], key[1])
            removable = mean(d["cat"]) + mean(d["perf"]) + mean(d["rep"])
            w.writerow([key[0], key[1], key[2], d["calls"],
                        round(mean(d["sys"])), round(mean(d["usr"])),
                        round(mean(d["cat"])), round(mean(d["perf"])), round(mean(d["rep"])),
                        round(est_tokens(mean(d["cat"]), tkey)),
                        round(est_tokens(removable, tkey))])

    # ---- per-step rollup ----------------------------------------------------
    with (report_dir / "stage_cost.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["worker", "step", "llm_calls", "sum_prompt_tokens", "sum_completion_tokens",
                    "mean_system_chars", "mean_catalog_share_pct", "est_catalog_tokens_total"])
        steps = sorted({(t["worker"], t["step"]) for t in tokens} | {(c["worker"], c["step"]) for c in calls})
        for wk, st in steps:
            tk = [t for t in tokens if t["worker"] == wk and t["step"] == st]
            cl = [c for c in calls if c["worker"] == wk and c["step"] == st]
            pt = sum(t.get("prompt_tokens") or 0 for t in tk)
            ct = sum(t.get("completion_tokens") or 0 for t in tk)
            sysm = mean([c["system_chars"] for c in cl]) if cl else 0
            catm = mean([c["b_catalog"] for c in cl]) if cl else 0
            share = 100 * catm / sysm if sysm else 0
            cat_tok = est_tokens(sum(c["b_catalog"] for c in cl), (wk, st))
            w.writerow([wk, st, len(cl) or len(tk), pt, ct, round(sysm), round(share, 1), round(cat_tok)])

    # ---- coverage ------------------------------------------------------------
    for cov in coverages:
        if "error" in cov:
            continue
        name = f"coverage_{cov['worker']}.json"
        (report_dir / name).write_text(json.dumps(cov, ensure_ascii=False, indent=2), encoding="utf-8")
        shown = sum(s["shown"] for s in cov.get("sections", []))
        declared = sum(max(s["declared"], s["shown"]) for s in cov.get("sections", []))
        print(f"[coverage] {cov['worker']}: warehouse_total={cov.get('warehouse_total')} "
              f"shown~{shown} of declared~{declared} sections={len(cov.get('sections', []))}")

    # ---- tokenizer cross-check ------------------------------------------------
    for tc in tok_checks:
        print(f"[tokenize_check] {tc.get('worker','?')}: {tc}")

    # ---- prompt_metrics summary + trend ----------------------------------------
    pm_rows = []
    if args.prompt_metrics and Path(args.prompt_metrics).is_file():
        for ln in Path(args.prompt_metrics).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    pm_rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
    if pm_rows:
        by_stage: dict[str, list[int]] = defaultdict(list)
        for r in pm_rows:
            if isinstance(r.get("tokens_in"), (int, float)):
                by_stage[r.get("stage", "?")].append(r["tokens_in"])
        with (report_dir / "prompt_metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["stage", "n", "min", "p25", "median", "p75", "p90", "max"])
            for st, v in sorted(by_stage.items()):
                v2 = sorted(v)
                q = lambda p: v2[min(len(v2) - 1, int(len(v2) * p))]
                w.writerow([st, len(v2), v2[0], q(0.25), median(v2), q(0.75), q(0.9), v2[-1]])

    # ---- warehouse growth timeline ---------------------------------------------
    wh_files = []
    if args.warehouse and Path(args.warehouse).is_dir():
        wh_files = sorted(Path(args.warehouse).glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    if wh_files:
        rows = []
        cnt = 0
        for p in wh_files:
            cnt += 1
            rows.append((datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d"), cnt, p.stem))
        with (report_dir / "warehouse_growth.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["landed_utc", "cumulative_count", "factor"])
            w.writerows(rows)

    # ---- savings estimate --------------------------------------------------------
    savings: dict[str, object] = {"note": "stage isolation estimate: catalog+perf+report removed from "
                                          "coder/eval/repair system prompts (feature view)"}
    per_round: dict[str, dict] = {}
    for wk, st in sorted({(c["worker"], c["step"]) for c in calls}):
        cl = [c for c in calls if c["worker"] == wk and c["step"] == st]
        if not cl:
            continue
        loops = {c["loop"] for c in cl}
        removable_chars = sum(c["b_catalog"] + c["b_perf"] + c["b_report"] for c in cl)
        per_round[f"{wk}/{st}"] = {
            "calls": len(cl),
            "loops": len(loops),
            "calls_per_loop": round(len(cl) / max(1, len(loops)), 2),
            "removable_chars_total": removable_chars,
            "est_removable_tokens_total": round(est_tokens(removable_chars, (wk, st))),
            "est_removable_tokens_per_loop": round(est_tokens(removable_chars, (wk, st)) / max(1, len(loops))),
        }
    savings["per_run"] = per_round
    (report_dir / "savings_estimate.json").write_text(json.dumps(savings, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- headline --------------------------------------------------------------
    print("\n=== headline ===")
    for f in files:
        print(f"  source: {f.name}")
    print(f"  llm calls parsed: {len(calls)}; token_cost rows: {len(tokens)}; coverage renders: {len(coverages)}")
    if calls:
        scen = [c for c in calls if c.get("has_scenario")]
        print(f"  calls carrying scenario block: {len(scen)}/{len(calls)}")
        cat_only = [c for c in calls if c.get("b_catalog", 0) > 0]
        if cat_only:
            print(f"  calls carrying factor catalog: {len(cat_only)}; "
                  f"mean catalog chars {round(mean(c['b_catalog'] for c in cat_only))} "
                  f"(~{round(est_tokens(mean(c['b_catalog'] for c in cat_only), (cat_only[0]['worker'], cat_only[0]['step'])))} tok)")
    print(f"  global chars/prompt_token calibration: {ratio_global:.2f}")
    print(f"  report dir: {report_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="stream the collector into a worker container (read-only)")
    c.add_argument("--container", required=True)
    c.add_argument("--run", default=None, help="run dir name under /app/RD-Agent/log (default: latest)")
    c.add_argument("--out-dir", required=True)
    c.set_defaults(func=cmd_collect)
    a = sub.add_parser("analyze", help="aggregate collected JSONL into report CSVs")
    a.add_argument("--audit-dir", required=True)
    a.add_argument("--report-dir", required=True)
    a.add_argument("--prompt-metrics", default=None)
    a.add_argument("--warehouse", default=None)
    a.add_argument("--chars-per-token", type=float, default=None,
                   help="force chars-per-billed-token calibration (glm-5.3 CJK mix measured ~2.4)")
    a.set_defaults(func=cmd_analyze)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
