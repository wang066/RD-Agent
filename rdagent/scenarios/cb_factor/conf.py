from pathlib import Path

from pydantic_settings import SettingsConfigDict

from rdagent.components.workflow.conf import BasePropSetting
from rdagent.core.conf import RD_AGENT_SETTINGS


class CBFactorSettings(BasePropSetting):
    """Settings for the convertible-bond factor scenario (env prefix CB_FACTOR_)."""

    model_config = SettingsConfigDict(env_prefix="CB_FACTOR_")

    # myAKShare integration
    myakshare_path: str = "/app/myAKShare"
    data_snapshot_path: str = "/app/myAKShare/data_storage/exploration/rdagent_cb_snapshot.parquet"
    factor_warehouse_path: str = "/app/myAKShare/data_storage/warehouse/factors/convertible_bond"
    factor_output_path: str | None = None
    """Optional isolated directory for trial factors; the warehouse remains read-only for deduplication."""
    report_context_path: str | None = None
    """Optional untrusted research-report context injected into the scenario prompt."""

    report_context_max_chars: int = 16000
    """Maximum report-context characters included in an LLM prompt."""
    workspace_root: str = "git_ignore_folder/cb_factor_workspaces"
    # fast local caches (volume-backed) so hot rounds avoid 9p reads
    local_snapshot_path: str = "git_ignore_folder/cb_snapshot.parquet"
    monthend_cache_path: str = "git_ignore_folder/factor_monthend_cache.pkl"
    cbdaily_cache_path: str = "git_ignore_folder/cb_daily_cache.parquet"
    exposure_cache_path: str = "git_ignore_folder/exposure_monthend_cache.pkl"
    # shared cross-worker cache root (2026-09-12): per-factor month-end slices,
    # precomputed forward returns and the cb_daily panel all live here as small
    # parquets written atomically (no locks), so four workers reuse one copy and
    # per-process memory stays bounded (supersedes the three pickles above for
    # month-end/exposure/cb-daily purposes; those paths remain for rollback).
    shared_cache_root: str = "/app/myAKShare/data_storage/cache/rdagent_cb"

    # tier1 residual IC exposure set (2026-09-06: 3 -> 10 factors). These are
    # the ten style exposures that killed every strong-looking candidate in
    # the five-batch independent validation (the redemption-uncertainty axis
    # lost ~90% of its IC to exactly this set). Comma-separated warehouse
    # factor names; missing files are skipped and recorded in tier1_exposures.
    tier1_exposures: str = (
        "double_low,premium_rt,absolute_price,momentum_20d,cb_volatility_20d,"
        "turnover_ratio,remain_mkt_value,years_to_maturity,delta,stock_pe_ttm"
    )

    # experiment window
    start_date: str = "20180101"
    end_date: str = "20260201"
    holding_days: int = 20

    # value-level dedup: reject a new factor when its mean month-end
    # cross-sectional Spearman correlation with any reference factor
    # (warehouse + accepted trial output) exceeds this.
    # 2026-09-05: 0.9 -> 0.7 per three-batch validation evidence (same-axis
    # twins measured at 0.6-0.72, near-clones at 0.93-0.9998); rejection is
    # now ENFORCED in the runner (quarantine dir), not just recorded.
    redundancy_threshold: float = 0.7

    # per-date floors for the redundancy correlation; factors whose
    # cross-sections are too narrow for the primary floor are retried with
    # dedup_min_bonds_narrow instead of escaping dedup entirely (batch3
    # narrow-state factors with a 10-17 bond median never got compared).
    dedup_min_bonds: int = 30
    dedup_min_bonds_narrow: int = 8

    # quarantined (redundant) factor parquets; NEVER enters the warehouse.
    rejected_output_path: str = "git_ignore_folder/cb_factor_rejected"

    # per-factor scratch dir used for IC evaluation before the landing
    # decision (the warehouse only receives accepted factors).
    eval_scratch_path: str = "git_ignore_folder/eval_scratch"

    # execution limits (seconds)
    snapshot_build_timeout: int = 3600
    execution_timeout: int = 1200
    eval_timeout: int = 1800

    # memory cap (GB, RLIMIT_AS) for LLM-generated factor subprocesses at BOTH
    # execution points (components/coder/factor_coder/factor.py evaluator and
    # runner._execute_factor). The wrapper _rlimit_exec.py reads the same env
    # var directly - the duplicated default is intentional so the wrapper stays
    # import-light; 0 disables. Snapshot build and IC-eval subprocesses are
    # trusted code and deliberately uncapped (eval loads ~2 GB month-end caches).
    mem_limit_gb: float = 6.0

    # ------------------------------------------------------------------
    # P5 construction-diversity / dead-axis-rhythm / data-hygiene gates
    # (2026-09-11; evidence: batch8 four-track validation). Thresholds are
    # FROZEN by the batch8 offline replay (_p5_offline_replay.py on the host)
    # before deployment and must not be re-tuned against live results.
    # The three workers do NOT share the gitignore volume, so caps are
    # per-worker: engine_family_cap=1 x 3 workers ~= 3 per host-side batch.
    engine_family_cap: int = 1
    engine_cap_window_hours: float = 24.0
    """Rhythm cap (v3): max accepted factors whose monthly-IC rhythm matches
    the candidate, per worker per window. 3 workers ~= 3 per host batch."""
    atom_components: str = (
        "rolling,ewm,shift,diff,pct_change,rank,quantile,clip,winsorize,zscore,"
        "z_scale,standardize,log,exp,sqrt,abs,sign,tanh,mean,std,var,median,sum,"
        "cumsum,ffill,bfill,fillna,dropna,reset_index,set_index"
    )
    """Fixed component list collapsed to ATOM in the blueprint key (L1). Do not
    hand-tune per replay - changing this set changes cap semantics. Signatures
    and tags are recorded for audit; they do NOT gate (calibration: 9/14
    recall, 12.5% false merge - statement re-decomposition defeats AST keys)."""
    rhythm_exemption_threshold: float = 0.5
    """Rhythm-cap threshold: |Spearman| of monthly IC vs an accepted window
    sibling >= this counts as the same bet. Calibration gap (batch8 replay):
    re-rolls >=0.79 (z_gap 0.796, chase<->upvol -0.821), legitimate same-mold
    family applications <=0.41, random cross pairs median 0.109 / p90 0.381."""
    rhythm_min_months: int = 24
    complexity_max_score: float = 80.0
    """AST op nodes + non-trivial numeric constants. Frozen at the batch8
    clean-factor MAX (p90=51.5 would have rejected 6 clean shapes; the
    ceiling is prophylactic against operator-stacking, not discriminative)."""
    dead_axis_ic_threshold: float = 0.65
    """|Spearman| of monthly-IC rhythm vs the frozen dead-axis reference set."""
    dead_axis_ic_mode: str = "flag"
    """flag = soft mode (CAUTION feedback only) - the MANDATORY fallback: the
    batch8 calibration could not meet the enforce gate (LOO recall max 8/18
    at any threshold with clean FP <=10%). enforce = quarantine+veto."""
    engine_registry_path: str = "git_ignore_folder/engine_registry.json"
    """Worker-local registry (volume-backed); accepted events also go to the
    shared append-only log at <myakshare_path>/git_ignore_folder/engine_events.jsonl."""
    pseudo_wide_ratio: float = 0.1
    pseudo_wide_abs_nunique: int = 10
    pseudo_wide_month_frac: float = 0.5
    pseudo_wide_min_evolution: float = 3.0
    pseudo_wide_abs_frac: float = 0.65
    """Discrete-but-time-varying exemption: median per-bond across-month
    nunique >= this means the values evolve (not a cohort step function);
    degenerate_frac >= abs_frac is pseudo-wide regardless (newbond 0.702 vs
    intent_state 0.485 vs next candidate 0.371 on batch8)."""


CB_FACTOR_SETTING = CBFactorSettings()
