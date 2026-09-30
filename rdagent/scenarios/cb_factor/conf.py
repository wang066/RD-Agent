from pathlib import Path

from pydantic_settings import SettingsConfigDict

from rdagent.components.workflow.conf import BasePropSetting
from rdagent.core.conf import RD_AGENT_SETTINGS


class CBFactorSettings(BasePropSetting):
    """Settings for the convertible-bond factor scenario (env prefix CB_FACTOR_)."""

    model_config = SettingsConfigDict(env_prefix="CB_FACTOR_")

    # myAKShare integration
    myakshare_path: str = "/app/myAKShare"
    # schema v2 (2026-09-20): base frame + AD mechanism fields (ytm_rt, revision
    # clause terms, coupon schedule) + PIT event timeline flags + dynamic rating
    # + chinabond credit_spread. Versioned filename so old v1 snapshots are
    # never silently reused; bump snapshot_schema_version together with it.
    data_snapshot_path: str = "/app/myAKShare/data_storage/exploration/rdagent_cb_snapshot_v2_1.parquet"
    snapshot_schema_version: int = 3
    factor_warehouse_path: str = "/app/myAKShare/data_storage/warehouse/factors/convertible_bond"
    factor_output_path: str | None = None
    """Optional isolated directory for trial factors; the warehouse remains read-only for deduplication."""
    report_context_path: str | None = None
    """Optional untrusted research-report context injected into the scenario prompt."""

    report_context_max_chars: int = 16000
    """Maximum report-context characters included in an LLM prompt."""
    combo_digest_enabled: bool = False
    """Optional read-only combo context; never affects runner decisions."""
    combo_digest_path: str | None = (
        "data_storage/exploration/factor_lab/cb_combo_v3/combo/combo_digest.json"
    )
    """Path to an immutable combo digest/summary under the myAKShare tree.

    Default points at the cb_combo_v3 (2026-09-27) frozen 2-member composite digest
    (return_skewness_60d + pure_bond_value, direction-aligned). Still opt-in:
    set CB_FACTOR_COMBO_DIGEST_ENABLED=true at loop start to inject it; the digest
    is advisory only and never gates factor evaluation."""
    combo_digest_max_chars: int = 12000
    """Maximum combo digest characters included in prompts."""

    # ---- pre-registered queue mode (2026-09-20, rdagent_queue_framework) ----
    queue: str = "legacy"
    """legacy = free LLM generation (12-batch historical mode). defensive | terms =
    pre-registered queue mode: hypotheses come from the frozen seed table
    (S0 mechanism gate built in), free generation is off unless freegen_enabled.
    Per-worker .env injection: CB_FACTOR_QUEUE=defensive."""
    freegen_enabled: bool = False
    """In queue mode, allow the LLM free-generation sideline (forced S0
    four-element gate in proposal.convert_response; misses are dropped and
    logged for the smoke G1 audit)."""
    queue_seeds_path: str = str(
        Path(__file__).resolve().parent / "data" / "queue_seeds_20260920.json"
    )
    workspace_root: str = "git_ignore_folder/cb_factor_workspaces"
    # fast local caches (volume-backed) so hot rounds avoid 9p reads
    local_snapshot_path: str = "git_ignore_folder/cb_snapshot_v2_1.parquet"
    monthend_cache_path: str = "git_ignore_folder/factor_monthend_cache.pkl"
    cbdaily_cache_path: str = "git_ignore_folder/cb_daily_cache.parquet"
    exposure_cache_path: str = "git_ignore_folder/exposure_monthend_cache.pkl"
    # shared cross-worker cache root (2026-09-12): per-factor month-end slices,
    # precomputed forward returns and the cb_daily panel all live here as small
    # parquets written atomically (no locks), so four workers reuse one copy and
    # per-process memory stays bounded (supersedes the three pickles above for
    # month-end/exposure/cb-daily purposes; those paths remain for rollback).
    shared_cache_root: str = "/app/myAKShare/data_storage/cache/rdagent_cb"

    # --- 2026-09-12 batch-1 (memory & cache scheduling); every knob below
    # defaults to OFF so the four live workers keep byte-identical behavior
    # until each flag is enabled per worker at rollout (runbook section 7).
    cache_strict: bool = False
    """Strict cache keys: slice filenames embed source (mtime_ns, size) plus
    cache_algo_version and readers VALIDATE them against the current source
    stat (legacy names only embedded mtime and were never compared, so a
    rewritten warehouse parquet kept serving its stale slice forever)."""
    cache_algo_version: int = 2
    """Bump when slice/forward-return semantics change (batch-2 h20 fix will
    bump this to force a one-time rebuild of every cached artifact)."""
    cache_lru_bytes: float = 0.0
    """MiB budget for the in-process slice LRU; 0 keeps the legacy 256-entry
    count-based LRU."""
    dedup_single_pass: bool = False
    """Drop the prebuild-everything-then-rescan pass (with 731 slices vs a
    256-entry LRU it double-read most of the warehouse); ensure() each ref
    inline in the comparison loop instead. Results are bit-identical."""
    heavy_slots: int = 0
    """Cross-worker heavy-task leases (snapshot build / factor execution / IC
    eval) as lock files under shared_cache_root/heavy_slots. 0 disables. 2 is
    the operating point: worst case 2x(1.2 main + 3.0 exec) + 2x1.2 idle
    ~= 10.8 GB < VM 15.6 GB, while single-container peaks stay 4.2 < 4.5 GB."""
    heavy_slot_ttl_s: float = 120.0
    heavy_slot_heartbeat_s: float = 20.0
    heavy_slot_wait_timeout_s: float = 3600.0
    heavy_slot_poll_s: float = 2.0
    eval_rss_limit_gb: float = 0.0
    """RSS kill line for the IC-eval subprocess (0 disables). Eval is trusted
    code and deliberately has no RLIMIT_AS; this watchdog turns a balloon
    into an engineering error instead of a cgroup OOM kill. Initial 2.5 GB =
    observed +1.6 GB transient + headroom; recalibrate from heavy_metrics
    before tightening."""
    eval_rss_poll_s: float = 2.0

    # --- 2026-09-12 batch-2 (evaluation correctness & candidate layering).
    # Master switch eval_v2 defaults OFF; the four live workers keep the
    # legacy close-to-close/accepted semantics until rollout (runbook 7).
    eval_v2: bool = False
    """Master switch: next-open candidate metrics, status machine
    (EXECUTION_FAILED/DATA_INVALID/DIAGNOSTIC_ONLY/CANDIDATE_REVIEW),
    deterministic output-contract validation, future-data checks, the
    candidate initial screen, and semantics-versioned caches."""
    forward_tail_fill: str = "last"
    """h20 tail semantics: 'last' = legacy fill with the final close (frozen
    for batch6-9 verdict comparability); 'nan' = incomplete holding periods
    are un-evaluable (candidate口径). 'nan' selects a separately-versioned
    forward-return cache so the two semantics never share a file."""
    use_trial_output: bool = False
    """Route accepted factors to trial_output_root; the warehouse becomes a
    curated, host-validated set the mining loop never writes directly."""
    trial_output_root: str = "/app/myAKShare/data_storage/warehouse/factors_convertible_bond_trial"
    dedup_min_eff_months: int = 0
    """Minimum months that must actually contribute to the dedup mean |corr|
    (0 = legacy: any non-empty corr list can decide). 12 at rollout."""
    accept_guard: bool = False
    """Cross-worker acceptance lock + incremental re-check against factors
    landed since this evaluation started, immediately before landing (twin
    co-acceptance across workers)."""
    accept_guard_wait_s: float = 600.0
    screen_min_months: int = 24
    """Candidate initial screen (mining-side only; the host validation-side
    survive gate stays 0.5): >=24 valid month-ends, median month-end width
    >=50 bonds, all ten exposures present, raw & tier1 residual IC same sign,
    tier1_retention >= 0.3, direction pre-declared and matching the
    next-open residual IC sign."""
    screen_min_bonds: int = 50
    screen_min_retention: float = 0.3
    screen_min_no_months: int = 24
    """Next-open (execution-口径) side of the screen: >=screen_min_no_months
    months with a valid next-open residual IC and tier1_no_retention >=
    screen_min_no_retention. Added 2026-09-13: close-to-close retention alone
    let candidates through whose next-open leg had almost no evaluable
    months (calendar-anchored v4 semantics make missing opens NaN instead of
    silently skipping, so the next-open month count is now a real gate)."""
    screen_min_no_retention: float = 0.3
    prefix_check_cutoff: int = 20240630
    """Future-data prefix recompute: rerun the factor code on the snapshot
    truncated at this date; values on earlier dates must be unchanged."""
    prefix_check_compare_days: int = 60

    # --- 2026-09-12 batch-3 (prompt & feedback loop); master switch
    # prompt_v2 default OFF, live workers keep the legacy prompts.
    prompt_v2: bool = False
    """Input budgets (tokens), trace trimming, one-factor-per-round,
    code-side replace-best decision, parse-retry-with-error and prompt
    observability (prompt_metrics.jsonl under the shared cache root)."""
    # 2026-09-13: raised 12000/16000 -> 24000/24000. The budget is a hard cap
    # on the FINAL request (system + user, see _prompt_budget.final_render);
    # the hypothesis/spec system prompts embed the full scenario description
    # including the ~729-factor semantic map (~14.5k tokens at rollout), so
    # the old 12k/16k caps were below the FIXED system size and every gen
    # refused to send (caught live at the 2026-09-13 rollout).
    hypothesis_input_tokens: int = 24000
    spec_input_tokens: int = 24000
    feedback_input_tokens: int = 8000
    trace_full_rounds: int = 2
    """Keep the last N rounds of full hypothesis+feedback; older rounds are
    condensed to one line each (family-summary lite)."""
    trace_condensed_rounds: int = 18
    max_factors_per_round: int = 0
    """0 = legacy (model-provided factor list); 1 = strictly one factor per
    round (rollout value)."""

    # --- 2026-09-15 batch-5 (semantic catalog: truncation disclosure +
    # stage isolation), master switch default OFF; live workers keep the
    # legacy full-catalog-everywhere prompts until rollout (runbook section 7).
    scen_v2: bool = False
    """Honor filtered_tag in get_scenario_all_desc: the "feature" view used by
    coding/repair/eval prompts keeps the data contract (fields, profile,
    interface, output format, simulator, dead axes, diversity gates) plus a
    one-line inventory summary, and drops the idea-level blocks (semantic
    factor catalog, performance digest, report context). hypothesis/spec
    keep the full view. Also discloses per-section "showing k of N" catalog
    truncation (the [:60] caps themselves are unchanged) and switches the
    trial cache signature to a name hash. catalog_coverage.jsonl
    observability under shared_cache_root is NOT gated by this flag."""

    # --- 2026-09-15 交接④ minimal step (recency-first catalog selection),
    # default OFF; independent flag, independent rollback. Changes WHICH 60
    # rows each over-cap theme bucket shows: most-recently-landed (parquet
    # mtime desc) instead of alphabetical-first. Hidden-neighbor audit
    # (64 rejections, 3 workers): 39% of redundancy vetoes had their closest
    # neighbor silently dropped by the alphabetical [:60] (stock_ocfps hit
    # 7x, cb_t0_session_excess_20d 4x); counterfactual replay shows the
    # recency rule surfaces 14 of those 25 hidden neighbors (incl. all 7
    # stock_ocfps hits) at the cost of hiding 5 single-hit alphabetical
    # names - net visible 34/59 -> 43/59. Report:
    # myAKShare data_storage/output/research/rdagent_scen_v2_canary_audit_20260915.
    catalog_recent_first: bool = False
    """When a theme bucket exceeds the 60-per-section cap, keep the 60 most
    recently landed factors (mtime desc, name asc tie-break) instead of the
    alphabetically first 60, and disclose the selection rule in the section
    header. Freshly landed factors are the likeliest re-proposal targets;
    alphabetical order is arbitrary w.r.t. that risk. A host-side bulk
    operation that touches every parquet collapses mtimes to a tie and
    degrades gracefully back to alphabetical (tie-break)."""

    # --- 2026-09-12 batch-4 (speed: cheap gates first), default OFF
    dedup_first: bool = False
    """Run the redundancy check BEFORE the IC-eval subprocess: a redundant
    factor (~85% of historical rejections) is quarantined without paying for
    the eval. Statistical口径 unchanged (same _corr_profile, same refs)."""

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
