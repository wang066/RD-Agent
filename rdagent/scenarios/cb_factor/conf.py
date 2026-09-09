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


CB_FACTOR_SETTING = CBFactorSettings()
