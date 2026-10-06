"""Runner for convertible-bond factor experiments on myAKShare data.

The runner executes the generated factor code inside a subprocess with a prepared
data snapshot, saves the factor matrix in the myAKShare warehouse format
(trade_date x ts_code parquet), and evaluates it with myAKShare's IC analyzer.
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from rdagent.core.experiment import Experiment
from rdagent.core.proposal import Experiment2Feedback, HypothesisFeedback, Trace
from rdagent.log import rdagent_logger as logger
from rdagent.oai.llm_utils import APIBackend
from rdagent.scenarios.cb_factor import _heavy_slots as _hs
from rdagent.scenarios.cb_factor._output_contract import (
    static_future_scan,
    validate_factor_frame,
)
from rdagent.scenarios.cb_factor._shared_cache import (
    CACHE_ALGO_VERSION,
    FORWARD_SEMANTICS_VERSION,
    MonthEndSliceStore,
    cbdaily_cache_path,
    forward_returns_path,
    source_dir_fingerprint,
    versioned_cache_path,
)
from rdagent.utils.agent.tpl import T

CB_PROP_SETTING = None  # set lazily to avoid import cycle

# Memory-capped launcher shared with the CoSTEER evaluator's execution point
# (RLIMIT_AS via CB_FACTOR_MEM_LIMIT_GB, default 6 GB); resolved without
# importing the factor_coder package to keep this module's import graph flat.
_RLIMIT_EXEC_PY = Path(__file__).resolve().parents[2] / "components" / "coder" / "factor_coder" / "_rlimit_exec.py"


class CBFactorRunner:
    """Executes factor tasks and produces evaluation results."""

    def __init__(self, scen: Any) -> None:
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING

        self.setting = CB_FACTOR_SETTING
        if bool(getattr(self.setting, "eval_v2", False)):
            # 2026-09-13: code-level binding (previously only an ops-README
            # invariant). eval_v2 stamps CANDIDATE_REVIEW status; those files
            # must never land in the curated factor warehouse, where they
            # would become dedup reference factors. Allowed: use_trial_output
            # (trial root) or an explicitly overridden factor_output_path
            # (sandbox/acceptance). Forbidden: the default no-override,
            # no-trial-flag config whose effective output IS the warehouse.
            _eff_out = Path(
                getattr(self.setting, "factor_output_path", None)
                or self.setting.factor_warehouse_path
            ).resolve()
            _wh = Path(self.setting.factor_warehouse_path).resolve()
            if not bool(getattr(self.setting, "use_trial_output", False)) and _eff_out == _wh:
                raise ValueError(
                    "eval_v2=True would write CANDIDATE_REVIEW factors into the "
                    f"curated factor warehouse ({_wh}). Set use_trial_output=1 "
                    "(trial root) or point factor_output_path at a sandbox; or "
                    "turn eval_v2 off."
                )
        self.data_cache_path = Path(self.setting.data_snapshot_path)
        self.factor_dir = Path(self.setting.factor_warehouse_path)
        if getattr(self.setting, "use_trial_output", False):
            # batch-2: the mining loop never writes the curated warehouse;
            # accepted factors land in the trial root for host-side review.
            self.output_dir = Path(self.setting.trial_output_root)
        else:
            self.output_dir = Path(self.setting.factor_output_path or self.setting.factor_warehouse_path)
        self.factor_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # P5 gate caches (2026-09-11): worker-local engine registry and the
        # frozen dead-axis IC-rhythm reference set.
        self._engine_registry_obj = None
        self._dead_axis_refs_cache = None

    # ---------------------------------------------------------------- data
    def _snapshot_meta_path(self, snap: Path) -> Path:
        return snap.with_name(snap.stem + ".meta.json")

    def _snapshot_fingerprint(self) -> dict:
        """Proxy identity of the snapshot inputs: a per-file hash of the
        cb_daily source dir (see source_dir_fingerprint). Full fingerprinting
        of every joined source (stock daily, fina, cb_basic) is out of scope;
        a cb_daily refresh is the dominant real invalidation."""
        fp = source_dir_fingerprint(
            Path(self.setting.myakshare_path)
            / "data_storage"
            / "sources"
            / "tushare"
            / "bond"
            / "daily"
        )
        return {
            "start_date": self.setting.start_date,
            "end_date": self.setting.end_date,
            "schema": int(getattr(self.setting, "snapshot_schema_version", 1)),
            "cb_daily_fp": str(fp),
        }

    def _snapshot_meta_ok(self, snap: Path) -> bool:
        if not bool(getattr(self.setting, "cache_strict", False)):
            return True  # legacy: existence check only (unchanged behavior)
        try:
            meta = json.loads(self._snapshot_meta_path(snap).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return meta == self._snapshot_fingerprint()

    def _ensure_data_snapshot(self) -> Path:
        """Build (once) a compact parquet snapshot of the factor base frame.

        The snapshot is prepared with myAKShare's own loader on the host, so the
        generated factor code only needs pandas to read one file. A copy is kept
        on the fast local volume: the myAKShare mount is a 9p bind mount whose
        per-read latency dominates every factor.py execution.

        Strict mode (2026-09-12 batch-1): the input fingerprint is kept in a
        sidecar meta json and validated on reuse, so refreshed sources force
        one rebuild instead of serving a stale frame forever.
        """
        import shutil

        # resolve() against the parent cwd: this path is also embedded into
        # subprocess scripts whose cwd differs (factor execution runs in the
        # task workspace), so a relative value would silently point elsewhere.
        local_snap = Path(self.setting.local_snapshot_path).resolve()
        local_snap.parent.mkdir(parents=True, exist_ok=True)
        if local_snap.exists() and self._snapshot_meta_ok(local_snap):
            return local_snap

        snap = self.data_cache_path
        if not (snap.exists() and self._snapshot_meta_ok(snap)):
            snap = self._build_snapshot()
        logger.info("Copying snapshot to fast local volume...")
        shutil.copy(snap, local_snap)
        self._snapshot_meta_path(local_snap).write_text(
            json.dumps(self._snapshot_fingerprint()), encoding="utf-8"
        )
        return local_snap

    def _build_snapshot(self) -> Path:
        snap = self.data_cache_path
        snap.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Building CB data snapshot at {snap} (first run only)...")
        build_script = f"""
import sys
import pandas as pd
sys.path.insert(0, r'{self.setting.myakshare_path}')
from data_layer.warehouse.factors.base import CBFactorBuilder

# Full field list: CB view + stock daily + stock daily basic (valuation)
# + mechanism fields (schema v2, 2026-09-20): AD panel (ytm_rt, revision
# clause terms, coupon schedule, AD vol), PIT event flags, dynamic rating,
# chinabond credit_spread - see the merge block in load_cb_factor_base_frame.
# Field notes: volume/turnover_rate are pulled under their registered view
# names (vol/turnover_rt) and renamed; issue_size/rating come from cb_basic
# (rating = issue_rating, known at issuance, PIT-safe); pre_close is derived.
# conv_value / year_left are computed below (the view columns are empty
# placeholders). fund_share is NOT available and must not be used.
CB_FIELDS = ['close', 'open', 'high', 'low', 'pct_chg', 'vol', 'amount',
             'turnover_rt', 'premium_rt', 'remain_size']
STOCK_EXTRA = ['pct_chg', 'vol', 'amount', 'high', 'low', 'open']

class _BaseFrameLoader(CBFactorBuilder):
    def get_factor_name(self):
        return 'rdagent_base_frame'
    def calculate(self, df):
        return df
    def load_cb_factor_base_frame(self):
        df_cb = self.load_cb_daily(columns=CB_FIELDS)
        # registered view names -> snapshot/prompt field names
        df_cb = df_cb.rename(columns={{'vol': 'volume', 'turnover_rt': 'turnover_rate'}})
        df_basic = self.load_cb_basic()
        stock_codes = df_basic['stk_code'].dropna().unique().tolist()
        df_stock = self.load_stock_daily(stock_codes, extra_columns=STOCK_EXTRA)
        try:
            df_stock_basic = self.load_stock_daily_basic(
                stock_codes, columns=['ts_code', 'trade_date', 'pe_ttm', 'pb', 'circ_mv', 'total_mv'])
        except Exception:
            df_stock_basic = None
        df_price_chg = self.load_cb_price_chg()
        df_effective = self.build_effective_conv_price(df_cb, df_basic, df_price_chg)
        del df_price_chg
        trading_dates = sorted(int(d) for d in df_cb['trade_date'].unique())

        # PIT fundamentals (2026-09-06 P3): quarterly financial indicators
        # expanded to trading days with a STRICT announcement-date T+1 lag via
        # myAKShare's shared mapping helpers. NEVER substitute
        # cb_fundamental_wide here: its rows carry ann_date LATER than
        # trade_date for 100% of sampled rows (look-ahead join, documented in
        # myAKShare research notes) - it must not feed PIT signals.
        # roe uses roe_yearly (annualized) to avoid Q1/FY mixed cross-sections.
        FUND_COLS = ['eps', 'bps', 'ocfps', 'roe_yearly', 'debt_to_assets',
                     'netprofit_yoy', 'current_ratio']
        fina_by_metric = {{}}
        try:
            from data_layer.warehouse.factors.stock_factor_mapping import (
                expand_announced_stock_factor_t1, map_stock_factor_to_cb)
            df_fina = self.load_fina_indicator(
                stock_codes,
                columns=['ts_code', 'ann_date', 'end_date'] + FUND_COLS)
            for m in FUND_COLS:
                if m not in df_fina.columns:
                    continue
                events = df_fina[['stk_code', 'ann_date', 'end_date', m]].dropna(
                    subset=['ann_date', m]).rename(columns={{m: 'factor_value'}})
                daily = expand_announced_stock_factor_t1(events, trading_dates)
                fina_by_metric['stk_' + m] = map_stock_factor_to_cb(
                    daily, df_basic, df_cb)
            del df_fina
        except Exception as e:  # noqa: BLE001 - fundamentals are additive
            print('WARN: PIT fundamentals unavailable:', str(e)[:200])

        df = df_cb.merge(
            df_basic[['ts_code', 'stk_code', 'conv_price', 'maturity_date',
                      'issue_size', 'issue_rating']],
            on='ts_code', how='left')
        # issue_rating (at issuance) is PIT-safe; newest_rating would leak today's rating.
        df = df.rename(columns={{'issue_rating': 'rating'}})
        # a few cb_basic rows carry issue_size=0, which cannot be a real issuance size
        df['issue_size'] = df['issue_size'].where(df['issue_size'] > 0)
        del df_basic
        df = df.merge(df_effective, on=['ts_code', 'trade_date'], how='left')
        del df_effective
        df = df.merge(df_stock.rename(columns={{'close': 'stk_close', 'pct_chg': 'stk_pct_chg',
                                               'vol': 'stk_vol', 'amount': 'stk_amount',
                                               'high': 'stk_high', 'low': 'stk_low', 'open': 'stk_open'}}),
                      on=['stk_code', 'trade_date'], how='left')
        del df_stock
        # conv_value / year_left are EMPTY placeholder columns in the access view;
        # compute them like myAKShare's own factor builders do.
        df['conv_value'] = (df['stk_close'] / df['effective_conv_price'] * 100).where(
            df['effective_conv_price'] > 0
        )
        _mat = pd.to_datetime(df['maturity_date'].astype(str), format='%Y%m%d', errors='coerce')
        _td = pd.to_datetime(df['trade_date'].astype(str), format='%Y%m%d', errors='coerce')
        df['year_left'] = ((_mat - _td).dt.days / 365.25).where((_mat - _td).dt.days > 0)
        df = df.drop(columns=['maturity_date'])
        if df_stock_basic is not None:
            df = df.merge(df_stock_basic.rename(columns={{'pe_ttm': 'stk_pe_ttm', 'pb': 'stk_pb',
                                                         'circ_mv': 'stk_circ_mv', 'total_mv': 'stk_total_mv'}}),
                          on=['stk_code', 'trade_date'], how='left')
            del df_stock_basic
        df = df.sort_values(['ts_code', 'trade_date'])
        # pre_close = last available close of the same bond; plain shift would
        # propagate NaN across suspension gaps
        df['pre_close'] = df.groupby('ts_code')['close'].ffill().groupby(df['ts_code']).shift(1)
        df['stk_close'] = df.groupby('ts_code')['stk_close'].ffill()
        for c in ['stk_pct_chg', 'stk_vol', 'stk_amount', 'stk_pe_ttm', 'stk_pb']:
            if c in df.columns:
                df[c] = df.groupby('ts_code')[c].ffill()
        # PIT fundamentals: values appear only from the first trading day
        # AFTER the announcement and are then forward-filled while current.
        for col, long_df in fina_by_metric.items():
            if long_df is None or long_df.empty:
                continue
            df = df.merge(
                long_df.rename(columns={{'factor_value': col}}),
                on=['ts_code', 'trade_date'], how='left')
            df[col] = df.groupby('ts_code')[col].ffill()

        # ---- CB mechanism fields (schema v2, 2026-09-20). Four merged sources
        # from myAKShare, all PIT-safe: (a) AD daily panel - ytm_rt + revision
        # clause terms + coupon schedule (price-derived or static terms, safe at
        # close); (b) events warehouse resolved.parquet - announcement T+1 via
        # available_date; (c) dynamic rating long table - shifted one trading
        # day (unknown intraday availability -> conservative T+1); (d) chinabond
        # credit curves - latest curve STRICTLY before trade_date (curves publish
        # end-of-day). NOTE: no try/except on purpose - a missing source must
        # fail the build loudly, not silently degrade the snapshot.
        import glob as _glob
        import json as _json
        import re as _re
        import numpy as np
        _ad_cols = ['ytm_rt', 'trigger_ratio', 'observation_days', 'required_days',
                    'coupon_text', 'interest_frequency', 'expired_redemption_price',
                    'volatility_rate']
        _parts = []
        for _f in sorted(_glob.glob('data_storage/warehouse/amazingdata_cb/daily/year=*')):
            _parts.append(pd.read_parquet(_f, columns=['ts_code', 'trade_date'] + _ad_cols))
        _ad = pd.concat(_parts, ignore_index=True).rename(columns=dict(
            trigger_ratio='revise_trigger_pct', observation_days='revise_obs_days',
            required_days='revise_req_days', interest_frequency='coupon_freq',
            expired_redemption_price='maturity_redeem_price',
            volatility_rate='ad_vol_rate'))
        del _parts
        def _parse_coupon(_t):
            if not isinstance(_t, str):
                return None
            _nums = _re.findall(r'([0-9]+(?:[.][0-9]+)?)[ 	]*%', _t)
            return ','.join(_nums) if len(_nums) >= 2 else None
        _ad['coupon_sched'] = _ad['coupon_text'].map(_parse_coupon)
        _ad = _ad.drop(columns=['coupon_text']).sort_values(['ts_code', 'trade_date'])
        df = df.merge(_ad, on=['ts_code', 'trade_date'], how='left')
        del _ad

        _ev = pd.read_parquet(
            'data_storage/warehouse/amazingdata_cb/events/resolved.parquet')
        _ev = _ev[_ev.quality_level == 'HIGH'].copy()
        _ev['avail'] = pd.to_numeric(_ev['available_date'], errors='coerce')
        _fr = _ev[_ev.event_family == 'FORCED_REDEMPTION']
        _notice = _fr[_fr.event_stage == 'NOTICE'].dropna(subset=['avail']).copy()
        _notice['end'] = pd.to_numeric(_notice['effective_date'], errors='coerce')
        _end_na = _notice['end'].isna()
        _notice.loc[_end_na, 'end'] = pd.to_numeric(
            _notice.loc[_end_na, 'action_deadline'], errors='coerce')
        _notice = _notice.dropna(subset=['end'])
        def _is_nocall(_p):
            try:
                _d = _json.loads(_p)
            except Exception:
                return False
            return any(isinstance(_v, str) and '不强赎' in _v for _v in _d.values())
        _nocall = _fr[_fr.event_stage == 'DECISION'].dropna(subset=['avail']).copy()
        _nocall = _nocall[_nocall['raw_payload_json'].map(_is_nocall)]
        _cpc = _ev[_ev.event_family == 'CONVERSION_PRICE_CHANGE'].dropna(
            subset=['avail']).copy()
        def _convp(_p):
            try:
                return _json.loads(_p).get('CONV_PRICE')
            except Exception:
                return None
        _cpc['newp'] = _cpc['raw_payload_json'].map(_convp)
        _cpc = _cpc.sort_values(['ts_code', 'event_date'])
        _cpc['ratio'] = _cpc['newp'] / _cpc.groupby('ts_code')['newp'].shift(1)
        # CONVERSION_PRICE_CHANGE also carries routine ex-rights adjustments
        # (dividends/splits, ratio ~0.99); a true downward revision cuts >=5%.
        _cpc = _cpc[_cpc['ratio'] < 0.95]
        _put = _ev[(_ev.event_family == 'PUT') & (_ev.event_stage == 'APPLICATION_OPEN')].dropna(
            subset=['avail'])
        # r2 (2026-09-21): NO_REVISION_DECISION (公告不下修) lives in the cninfo
        # ledger, not resolved.parquet; the ledger's ts_code is the UNDERLYING
        # STOCK - the bond code is cb_bond_codes (host-build pitfall caught and
        # mirrored here). avail = first trading day AFTER the announcement
        # (conservative T+1). Purity audited 2026-09-21: titles 100%
        # "不向下修正" (zero mixed redeem/put wording), 2363 rows, coverage
        # skewed 2023+ (2021:20 / 2022:222 / 2023-2026 main body).
        _nrv = pd.read_parquet(os.path.join(r"{myakshare_path}", 'data_storage',
                                            'sources', 'cninfo_announcement',
                                            'cb_event_ledger_20180102_20260827.parquet'))
        _nrv = _nrv[_nrv['event_stage'] == 'NO_REVISION_DECISION'].dropna(
            subset=['announcement_date', 'cb_bond_codes'])
        _nrv = _nrv.assign(ts_code=_nrv['cb_bond_codes'].astype(str).str.strip())
        _all_days = np.sort(df['trade_date'].unique())
        def _next_td(_x):
            _i = np.searchsorted(_all_days, int(_x), side='right')
            return int(_all_days[_i]) if _i < len(_all_days) else None
        _nrv = _nrv.assign(avail=_nrv['announcement_date'].astype(np.int64).map(_next_td))
        _nrv = _nrv.dropna(subset=['avail'])

        df = df.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
        _n = len(df)
        _dates = df['trade_date'].values.astype(np.int64)
        _fr_open = np.zeros(_n, dtype=np.int8)
        _d_notice = np.full(_n, np.nan)
        _d_nocall = np.full(_n, np.nan)
        _d_revise = np.full(_n, np.nan)
        _rev_cnt = np.zeros(_n, dtype=np.int32)
        _d_put = np.full(_n, np.nan)
        _d_norev = np.full(_n, np.nan)
        _eb = dict()
        for _nm, _g in (('notice', _notice), ('nocall', _nocall),
                        ('cpc', _cpc), ('put', _put), ('norev', _nrv)):
            _m = dict()
            for _k, _gg in _g.groupby('ts_code'):
                _m[_k] = np.sort(_gg['avail'].astype(np.int64).values)
            _eb[_nm] = _m
        _ne = dict()
        for _k, _gg in _notice.groupby('ts_code'):
            _ne[_k] = list(zip(_gg['avail'].astype(np.int64).values,
                               _gg['end'].astype(np.int64).values))
        _start = 0
        for _code, _size in df.groupby('ts_code', sort=False).size().items():
            _cal = _dates[_start:_start + _size]
            for _nm in _eb:
                if _code not in _eb[_nm]:
                    continue
                _evd = _eb[_nm][_code]
                _pos_ev = np.searchsorted(_cal, _evd, side='left')
                _last = np.searchsorted(_evd, _cal, side='right') - 1
                _has = _last >= 0
                _days = np.full(_size, np.nan)
                _days[_has] = np.arange(_size)[_has] - _pos_ev[_last[_has]]
                if _nm == 'notice':
                    _d_notice[_start:_start + _size] = _days
                elif _nm == 'nocall':
                    _d_nocall[_start:_start + _size] = _days
                elif _nm == 'cpc':
                    _d_revise[_start:_start + _size] = _days
                    _rev_cnt[_start:_start + _size] = _last + 1
                elif _nm == 'norev':
                    _d_norev[_start:_start + _size] = _days
                else:
                    _d_put[_start:_start + _size] = _days
            if _code in _ne:
                for _a, _e2 in _ne[_code]:
                    _lo = np.searchsorted(_cal, _a, side='left')
                    _hi = np.searchsorted(_cal, _e2, side='right')
                    if _lo < _hi:
                        _fr_open[_start + _lo:_start + _hi] = 1
            _start += _size
        df['fr_notice_open'] = _fr_open
        df['fr_days_since_notice'] = _d_notice
        df['fr_days_since_nocall'] = _d_nocall
        df['revise_days_since'] = _d_revise
        df['revise_count'] = _rev_cnt
        df['put_days_since'] = _d_put
        df['no_revise_days_since'] = _d_norev
        del _ev, _fr, _notice, _nocall, _cpc, _put, _nrv

        _rat = pd.read_parquet('data_storage/warehouse/cb_misc_sources/rating.parquet')
        _rat = _rat[(_rat['trade_date'] >= int(df['trade_date'].min()))
                    & (_rat['trade_date'] <= int(df['trade_date'].max()))]
        _rat = _rat.sort_values(['ts_code', 'trade_date'])
        _rat['rating_dyn'] = _rat.groupby('ts_code')['factor_value'].shift(1)
        df = df.merge(_rat[['ts_code', 'trade_date', 'rating_dyn']],
                      on=['ts_code', 'trade_date'], how='left')
        del _rat

        _cf = _glob.glob(
            'data_storage/sources/chinabond/credit_curve_raw/*/**/*.parquet',
            recursive=True)
        _cv = pd.concat([pd.read_parquet(_f, columns=['work_time', 'tenor_years',
                                                      'syl_pct', 'rating'])
                         for _f in _cf], ignore_index=True)
        _cv['cd'] = pd.to_numeric(
            _cv['work_time'].astype(str).str.replace('-', ''),
            errors='coerce').astype('Int64')
        _cv = _cv.dropna(subset=['cd'])
        _cv['cd'] = _cv['cd'].astype(np.int64)
        _grid = dict()
        _cdays = dict()
        for _r, _g in _cv.groupby('rating'):
            _g = _g.sort_values('cd')
            _cdays[_r] = np.sort(_g['cd'].unique())
            _m = dict()
            for _d2, _gg in _g.groupby('cd'):
                _gg = _gg.sort_values('tenor_years')
                _m[_d2] = (_gg['tenor_years'].values, _gg['syl_pct'].values)
            _grid[_r] = _m
        del _cv
        # rating_dyn ordinal -> chinabond curve bucket (inferred 2026-09-20 via
        # crosstab vs issue ratings: 1=AAA 2=AA+ 3=AA 4=AA- 5=A+ 6=A 7=A-)
        _ords = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        _lbls = ['AAA', 'AA+', 'AA', 'AA-', 'A+', 'A', 'A-']
        _spread = np.full(_n, np.nan)
        _tds_all = df['trade_date'].values.astype(np.int64)
        _yl = df['year_left'].values
        _rd = df['rating_dyn'].values
        _order = np.argsort(_tds_all, kind='stable')
        _tds, _yls, _rds, _idxs = _tds_all[_order], _yl[_order], _rd[_order], _order
        _ud, _st = np.unique(_tds, return_index=True)
        _en = np.append(_st[1:], len(_tds))
        for _d, _s, _e in zip(_ud, _st, _en):
            _tenor = _yls[_s:_e]
            _rr = _rds[_s:_e]
            _ok = np.isfinite(_tenor) & (_tenor > 0.05)
            for _o, _l in zip(_ords, _lbls):
                if _l not in _cdays:
                    continue
                _m = _ok & (_rr == _o)
                if not _m.any():
                    continue
                _j = np.searchsorted(_cdays[_l], _d, side='left') - 1
                if _j < 0:
                    continue
                _tg, _yg = _grid[_l][_cdays[_l][_j]]
                _oi = np.flatnonzero(_m)
                _spread[_idxs[_s + _oi]] = np.interp(_tenor[_oi], _tg, _yg)
        df['credit_spread'] = np.round(df['ytm_rt'].values - _spread, 4)
        print('mechanism v2 merged: fr_notice_open bond-days=%d, revise_count>0=%d, '
              'rating_dyn cov=%.3f, credit_spread cov=%.3f'
              % (int(_fr_open.sum()), int((_rev_cnt > 0).sum()),
                 float(df['rating_dyn'].notna().mean()),
                 float(df['credit_spread'].notna().mean())))
        return df

b = _BaseFrameLoader('{self.setting.start_date}', '{self.setting.end_date}')
df = b.load_cb_factor_base_frame()
import pandas as pd
df.to_parquet(r'{snap}')
print(len(df))
"""
        res = self._run_heavy(
            [sys.executable, "-c", build_script],
            kind="snapshot",
            label="cb_base_frame",
            cwd=self.setting.myakshare_path,
            timeout=self.setting.snapshot_build_timeout,
        )
        if res["reason"] == "timeout":
            raise RuntimeError(
                f"Snapshot build timed out after {self.setting.snapshot_build_timeout}s "
                "(engineering limit, not a factor verdict)"
            )
        if res["reason"] == "rss_kill":
            peak = (res["peak_rss_bytes"] or 0) / 1024**3
            raise RuntimeError(
                f"Snapshot build killed at peak RSS {peak:.2f}GB (engineering limit, not a factor verdict)"
            )
        if res["returncode"] != 0:
            raise RuntimeError(f"Snapshot build failed: {res['stderr'][-2000:]}")
        self._snapshot_meta_path(snap).write_text(
            json.dumps(self._snapshot_fingerprint()), encoding="utf-8"
        )
        logger.info(f"Snapshot ready: {snap} ({res['stdout'].strip()} rows)")
        return snap
    # ------------------------------------------------------------ execution
    def _execute_factor(self, task: Any, workspace: Any = None, code: str | None = None) -> tuple[str, pd.DataFrame | None]:
        """Get factor values, preferring the evaluator's own execution.

        The CoSTEER evaluator already runs `python factor.py` in the workspace
        (which writes result.h5 per the interface contract). Reuse it; only if
        it is missing (e.g. coding was skipped) execute the code ourselves on
        the data snapshot.
        """
        if workspace is not None and getattr(workspace, "workspace_path", None) is not None:
            h5_path = Path(workspace.workspace_path) / "result.h5"
            if h5_path.exists():
                try:
                    vals = pd.read_hdf(h5_path)
                    if isinstance(vals.index, pd.MultiIndex):
                        # framework convention: (datetime, instrument) index + one value column
                        vals = vals.reset_index()
                        vals = vals.rename(columns={"instrument": "ts_code", vals.columns[-1]: "factor_value"})
                        if "datetime" in vals.columns:
                            vals["trade_date"] = (
                                vals["datetime"].dt.strftime("%Y%m%d").astype("int64")
                            )
                            vals = vals.drop(columns=["datetime"])
                        return "Loaded factor values from workspace result.h5", vals
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Failed to read {h5_path}: {e}; falling back to local execution")

        if not code:
            return "no factor.py generated", None
        ws = Path(self.setting.workspace_root).resolve() / task.factor_name
        ws.mkdir(parents=True, exist_ok=True)
        factor_path = ws / "factor.py"
        factor_path.write_text(code, encoding="utf-8")

        runner_script = f"""
import sys
import pandas as pd
from importlib import util as iu
spec = iu.spec_from_file_location("factor_mod", r"{factor_path}")
mod = iu.module_from_spec(spec)
spec.loader.exec_module(mod)
df = pd.read_parquet(r"{self._ensure_data_snapshot()}")
out = mod.calculate(df)
assert set(["trade_date", "ts_code", "factor_value"]).issubset(out.columns), "output must have trade_date/ts_code/factor_value"
out.to_parquet(r"{ws / 'factor_values.parquet'}")
print("OK", len(out))
"""
        try:
            res = self._run_heavy(
                [sys.executable, str(_RLIMIT_EXEC_PY), "-c", runner_script],
                kind="exec",
                label=task.factor_name,
                cwd=ws,
                timeout=self.setting.execution_timeout,
            )
        except RuntimeError as e:  # slot admission failure (engineering)
            return f"Heavy-slot admission failed:\n{e}", None
        if res["reason"] == "timeout":
            return f"Execution timed out after {self.setting.execution_timeout}s", None
        if res["reason"] == "rss_kill":
            peak = (res["peak_rss_bytes"] or 0) / 1024**3
            return (
                f"Execution killed at peak RSS {peak:.2f}GB (engineering "
                "memory limit, not a factor verdict)",
                None,
            )
        if res["returncode"] != 0:
            err = res["stderr"] or res["stdout"]
            err = err[-1500:] if len(err) > 1500 else err
            return f"Execution failed:\n{err}", None
        vals = pd.read_parquet(ws / "factor_values.parquet")
        return "Execution succeeded.", vals

    # ------------------------------------------------------------ evaluation
    def _evaluate_factor(
        self,
        factor_name: str,
        vals: pd.DataFrame,
        extra_refs: dict[str, pd.DataFrame] | None = None,
        code: str | None = None,
        expected_direction: int | None = None,
    ) -> dict:
        """Evaluate on a scratch copy, then land or quarantine the factor.

        The matrix is evaluated in a scratch dir (raw month-end RankIC via
        myAKShare's ic_analyzer, plus a tier1 residual IC that orthogonalizes
        month-end factor ranks against TEN known style exposures from the
        warehouse) and checked for redundancy against the reference set
        (warehouse + accepted trial factors + same-batch siblings passed via
        extra_refs). Only non-redundant factors are written to the output dir;
        redundant ones are quarantined with an explicit veto message that
        flows back into the evolution feedback (2026-09-05 P0 fixes D1/D2/D3;
        2026-09-06 P2: tier1 3->10 exposures + within-batch twin guard;
        2026-09-11 P5: pseudo-wide-section gate before evaluation, plus
        dead-axis IC-rhythm and construction-diversity gates that need the
        generated factor.py via `code`. 2026-09-12 batch-2 (eval_v2): the
        three-column output contract is validated deterministically BEFORE
        evaluation (DATA_INVALID on breach), a static future-data scan runs
        on `code`, the h20 tail semantics follow forward_tail_fill, a
        next-open residual-IC口径 is computed for the candidate gate, and
        passing factors leave as status=CANDIDATE_REVIEW only after the
        candidate initial screen (mining-side; NOT a research verdict).
        """
        _v2 = bool(getattr(self.setting, "eval_v2", False))
        if _v2:
            ok, reason = validate_factor_frame(
                vals,
                start_date=int(self.setting.start_date),
                end_date=int(self.setting.end_date),
            )
            if not ok:
                rejected_dir = Path(self.setting.rejected_output_path)
                rejected_dir.mkdir(parents=True, exist_ok=True)
                out_path = rejected_dir / f"{factor_name}.parquet"
                try:
                    vals.to_parquet(out_path)
                except Exception:  # noqa: BLE001 - quarantine is best-effort
                    out_path = None
                return {
                    "factor": factor_name,
                    "status": "DATA_INVALID",
                    "rejected": f"DATA_INVALID: {reason}; quarantined without evaluation",
                    "accepted": False,
                    "output_path": str(out_path) if out_path else None,
                }
        eval_started_ts = time.time()
        static_findings = static_future_scan(code) if (_v2 and code) else []
        if static_findings:
            logger.warning(
                f"Future-data static scan findings for {factor_name}: {static_findings}"
            )
        matrix = vals.pivot(index="trade_date", columns="ts_code", values="factor_value")
        matrix = matrix.sort_index()

        # 显式冻结的小批防守合同：先逐券日核验，只使用原快照；不读全仓IC/暴露缓存。
        from rdagent.scenarios.cb_factor import _queue_eval as queue_eval
        seed_cfg = (queue_eval.eval_config_for(factor_name)
                    if getattr(self.setting, "queue", "legacy") == "defensive_xse" else None)
        if seed_cfg and seed_cfg.get("snapshot_only"):
            if static_findings:
                raise ValueError("snapshot_only factor has future-data static findings")
            metrics = queue_eval.evaluate(self.setting.queue, self.setting.myakshare_path, factor_name, matrix)
            out = Path(self.setting.rejected_output_path)
            out.mkdir(parents=True, exist_ok=True)
            output = out / f"{factor_name}.parquet"
            matrix.to_parquet(output)
            metrics.update(factor=factor_name, accepted=False, output_path=str(output))
            output.with_suffix(".metrics.json").write_text(json.dumps(metrics, default=str), encoding="utf-8")
            return metrics

        if getattr(self.setting, "queue", "legacy") == "terms":
            from rdagent.scenarios.cb_factor._queue_eval import check_event_contract
            contract = check_event_contract(self.setting.myakshare_path, factor_name, matrix)
            if contract and contract["status"] != "PASS":
                rejected_dir = Path(self.setting.rejected_output_path)
                rejected_dir.mkdir(parents=True, exist_ok=True)
                out_path = rejected_dir / f"{factor_name}.parquet"
                matrix.to_parquet(out_path)
                out_path.with_suffix(".contract.json").write_text(json.dumps(contract), encoding="utf-8")
                return {"factor": factor_name, "status": "DATA_INVALID", "accepted": False,
                        "rejected": "SPEC_MISMATCH: frozen event indicator contract failed before evaluation",
                        "event_contract": contract, "output_path": str(out_path)}

        # P5 gate 3 - pseudo-wide sections (cohort step functions) are caught
        # BEFORE the expensive IC eval: they are not factors at all.
        from rdagent.scenarios.cb_factor import engine_check as ec

        # queue mode (2026-09-20): defensive hold-gates and terms event-window
        # indicators are time-series constructions by declared seed semantics;
        # the pseudo-wide gate tests cross-sectional breadth and would misfire.
        # Pre-registered queue framework §1 (queue seeds carry the declaration).
        _queue_mode = str(getattr(self.setting, "queue", "legacy")) != "legacy"
        pseudo_wide = (
            {"flag": False, "skipped": "queue_mode"}
            if _queue_mode
            else ec.pseudo_wide_section(
                matrix,
                abs_nunique=self.setting.pseudo_wide_abs_nunique,
                ratio=self.setting.pseudo_wide_ratio,
                month_frac=self.setting.pseudo_wide_month_frac,
                min_evolution=self.setting.pseudo_wide_min_evolution,
                abs_frac=self.setting.pseudo_wide_abs_frac,
            )
        )
        if pseudo_wide.get("flag"):
            rejected_dir = Path(self.setting.rejected_output_path)
            rejected_dir.mkdir(parents=True, exist_ok=True)
            out_path = rejected_dir / f"{factor_name}.parquet"
            matrix.to_parquet(out_path)
            veto = (
                "PSEUDO_WIDE_SECTION: month-end cross-sections carry (almost) no "
                f"variation (degenerate_frac={pseudo_wide.get('degenerate_frac')}, "
                f"bond_evolution={pseudo_wide.get('bond_evolution')}); quarantined "
                "without evaluation. A cohort step function is not a factor - the "
                "cross-section must rank bonds against EACH OTHER."
            )
            metrics = {
                "factor": factor_name,
                "rejected": veto,
                "pseudo_wide": pseudo_wide,
                "accepted": False,
                "output_path": str(out_path),
            }
            if _v2:
                metrics["status"] = "DIAGNOSTIC_ONLY"
            ec.append_event(self._engine_event_log_path(), {
                "ts": time.time(), "event": "pseudo_wide", "factor": factor_name,
                **{k: v for k, v in pseudo_wide.items() if k != "flag"},
            })
            return metrics
        # batch-4 cheap-gate ordering (dedup_first): quarantine redundant
        # factors BEFORE paying for the IC-eval subprocess (~85% of historical
        # rejections were redundant). Same _corr_profile, same reference set -
        # the statistical口径 is unchanged, only the cost order moves.
        early_redundancy: dict | None = None
        if bool(getattr(self.setting, "dedup_first", False)):
            early_redundancy = self._redundancy_check(
                factor_name, matrix, extra_refs=extra_refs
            )
            if early_redundancy.get("is_redundant"):
                rejected_dir = Path(self.setting.rejected_output_path)
                rejected_dir.mkdir(parents=True, exist_ok=True)
                out_path = rejected_dir / f"{factor_name}.parquet"
                matrix.to_parquet(out_path)
                twin_note = " (same-batch twin)" if early_redundancy.get("twin_in_batch") else ""
                veto = (
                    f"REDUNDANT{twin_note} with '{early_redundancy.get('closest_factor')}' "
                    f"(mean|corr|={early_redundancy.get('max_abs_corr')} >= "
                    f"{self.setting.redundancy_threshold}); quarantined BEFORE evaluation "
                    "(dedup_first). Do not re-parameterize this family; propose a "
                    "different economic axis."
                )
                ec.append_event(self._engine_event_log_path(), {
                    "ts": time.time(),
                    "event": "REDUNDANT",
                    "factor": factor_name,
                })
                return {
                    "factor": factor_name,
                    "rejected": veto,
                    "accepted": False,
                    "status": "DIAGNOSTIC_ONLY" if _v2 else None,
                    "output_path": str(out_path),
                    **early_redundancy,
                }

        # The eval subprocess runs with cwd=myakshare_path for ic_analyzer
        # imports; scratch/cache paths must therefore be absolute or they
        # resolve against the wrong repo (2026-09-06: relative eval_scratch
        # made every batch4 evaluation fail at the scratch parquet read).
        scratch_dir = Path(self.setting.eval_scratch_path).resolve() / factor_name
        scratch_dir.mkdir(parents=True, exist_ok=True)
        scratch_parquet = scratch_dir / (factor_name + ".parquet")
        matrix.to_parquet(scratch_parquet)

        _strict = bool(getattr(self.setting, "cache_strict", False))
        _algo_v = int(getattr(self.setting, "cache_algo_version", CACHE_ALGO_VERSION))
        _eval_v2 = bool(getattr(self.setting, "eval_v2", False))
        _tail = str(getattr(self.setting, "forward_tail_fill", "last") or "last")
        # forward-return semantics versioning: tail fill (last/nan) and the
        # next-open口径 each get a distinct version slot so two semantics
        # never share one cache file (batch-2). v4 (2026-09-13) = calendar-
        # anchored targets; the bump retires every pre-v4 cache file.
        _fwd_ver = (
            _algo_v * 1000 + FORWARD_SEMANTICS_VERSION * 10 + (0 if _tail == "last" else 1)
        )
        _fwd_no_ver = _algo_v * 1000 + FORWARD_SEMANTICS_VERSION * 10 + 2
        if _strict:
            # version the single-file caches by their raw-source fingerprint
            # (cb_daily dir: per-file hash) plus the semantics version so a
            # source refresh never reuses a stale panel or stale forward
            # returns
            _fp = source_dir_fingerprint(
                Path(self.setting.myakshare_path)
                / "data_storage"
                / "sources"
                / "tushare"
                / "bond"
                / "daily"
            )
            _cbd_cached = versioned_cache_path(
                self.setting.shared_cache_root,
                "cb_daily",
                f"cb_daily_{self.setting.start_date}_{self.setting.end_date}",
                _fp,
            )
            _fwd_cached = versioned_cache_path(
                self.setting.shared_cache_root,
                "forward_returns",
                f"h{self.setting.holding_days}_{self.setting.start_date}_{self.setting.end_date}",
                _fp,
                _fwd_ver,
            )
            _fwd_no_cached = versioned_cache_path(
                self.setting.shared_cache_root,
                "forward_returns",
                f"h{self.setting.holding_days}_no_{self.setting.start_date}_{self.setting.end_date}",
                _fp,
                _fwd_no_ver,
            )
        else:
            _cbd_cached = cbdaily_cache_path(
                self.setting.shared_cache_root, self.setting.start_date, self.setting.end_date
            )
            _fwd_cached = forward_returns_path(
                self.setting.shared_cache_root,
                self.setting.holding_days,
                self.setting.start_date,
                self.setting.end_date,
            )
            if _tail == "nan":
                _fwd_cached = _fwd_cached.with_name(
                    _fwd_cached.stem + f"__tail_nan_v{_fwd_ver}.parquet"
                )
            _fwd_no_cached = forward_returns_path(
                self.setting.shared_cache_root,
                self.setting.holding_days,
                self.setting.start_date,
                self.setting.end_date,
            ).with_name(
                f"h{self.setting.holding_days}_no_{self.setting.start_date}_{self.setting.end_date}__v{_fwd_no_ver}.parquet"
            )
        _shared_root = Path(self.setting.shared_cache_root).resolve()
        eval_script = f"""
import sys, json, os
sys.path.insert(0, r"{self.setting.myakshare_path}")
sys.path.insert(0, r"{Path(self.setting.myakshare_path) / 'research_layer/factor_evaluation'}")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from ic_analyzer import (load_cb_daily, compute_forward_returns_vectorized,
                         get_month_end_dates, compute_ic_series, analyze_ic)
root = r"{self.setting.myakshare_path}"
# cb_daily is static history; cached in the SHARED cross-worker cache dir
# (atomic write, one copy for all workers) so loading ~100 monthly parquets
# off the 9p mount happens once per window, not per worker.
_cache = r"{_cbd_cached}"
if os.path.exists(_cache):
    cb_daily = pd.read_parquet(_cache)
else:
    cb_daily = load_cb_daily(root, "{self.setting.start_date}", "{self.setting.end_date}")
    _tmp = _cache + ".tmp{{}}".format(os.getpid())
    cb_daily.to_parquet(_tmp)
    os.replace(_tmp, _cache)

holding = {self.setting.holding_days}
name = "{factor_name}"
matrix = pd.read_parquet(r"{scratch_parquet}")
if "trade_date" in matrix.columns:
    matrix = matrix.set_index("trade_date")
matrix = matrix.apply(pd.to_numeric, errors="coerce").sort_index()

# forward returns are identical for every factor and worker: precomputed once
# into the shared cache (vectorized, bounded memory) and reloaded here. Shared
# by the raw IC series and the tier1 residual IC below.
_fwd_cache = r"{_fwd_cached}"
if os.path.exists(_fwd_cache):
    fwd = pd.read_parquet(_fwd_cache)
else:
    fwd = compute_forward_returns_vectorized(cb_daily, holding, tail_fill="{_tail}")
    _tmp = _fwd_cache + ".tmp{{}}".format(os.getpid())
    fwd.to_parquet(_tmp)
    os.replace(_tmp, _fwd_cache)
month_ends = get_month_end_dates(cb_daily)
ic_series = compute_ic_series(matrix, fwd, month_ends, holding)
summary = analyze_ic(ic_series, name)

# next-open execution口径 (batch-2): signal at T close -> T+1 available open
# entry -> open exit after the holding period. Missing execution price
# (open NaN/0) or an incomplete holding period is NaN = un-evaluable, never
# fabricated from close. Cached under its own semantics version.
_v2 = {int(_eval_v2)}
fwd_no = None
no_summary = {{"no_n_months": 0}}
no_ic_series = []
if _v2:
    try:
        from ic_analyzer import compute_forward_returns_next_open
        _fwd_no_cache = r"{_fwd_no_cached}"
        if os.path.exists(_fwd_no_cache):
            fwd_no = pd.read_parquet(_fwd_no_cache)
        else:
            fwd_no = compute_forward_returns_next_open(cb_daily, holding)
            _tmp = _fwd_no_cache + ".tmp{{}}".format(os.getpid())
            fwd_no.to_parquet(_tmp)
            os.replace(_tmp, _fwd_no_cache)
        _no_col = "fwd_no_ret_{{}}d".format(holding)
        no_ic_series = compute_ic_series(matrix, fwd_no, month_ends, holding, ret_col=_no_col)
        _ns = analyze_ic(no_ic_series, name)
        no_summary = {{"no_IC_mean": _ns.get("IC_mean"), "no_IC_std": _ns.get("IC_std"),
                      "no_ICIR": _ns.get("ICIR"), "no_IC_win_rate": _ns.get("IC_win_rate"),
                      "no_n_months": _ns.get("n_months") or 0}}
    except ImportError:
        no_summary = {{"no_n_months": 0, "no_note": "ic_analyzer lacks compute_forward_returns_next_open"}}

# tier1 residual IC: orthogonalize month-end factor ranks against TEN known
# CB style exposures loaded from the warehouse factor parquets (2026-09-06:
# upgraded from the 3-exposure version). These ten are exactly the set that
# absorbed every strong-looking candidate in the five-batch independent
# validation, including the redemption-uncertainty axis (~90% of its IC).
# Exposure month-end cross-sections come from the SHARED slice cache (one
# small parquet per factor, atomic writes): no multi-GB pickle loads here.
EXPO_NAMES = "{self.setting.tier1_exposures}".split(",")
_expo_root = r"{_shared_root}"
_wh_dir = r"{Path(self.setting.factor_warehouse_path).resolve()}"
import os as _os, glob as _glob
_exposures = {{}}
for _n in EXPO_NAMES:
    _n = _n.strip()
    _p = _os.path.join(_wh_dir, _n + ".parquet")
    if not _os.path.exists(_p):
        continue
    _cands = sorted(_glob.glob(_os.path.join(_expo_root, "monthend", _n + "__m*.parquet")))
    _use = None
    if _cands:
        if {int(_strict)}:
            # strict key: the slice must match the CURRENT source stat
            _st = _os.stat(_p)
            _want = "__m{{}}_s{{}}_v{{}}.".format(_st.st_mtime_ns, _st.st_size, {_algo_v})
            for _c in _cands:
                if _want in _os.path.basename(_c):
                    _use = _c
                    break
        else:
            _use = _cands[-1]
    if _use is not None:
        try:
            _exposures[_n] = pd.read_parquet(_use)
            continue
        except Exception:
            pass  # corrupt slice: fall through and rebuild from the source
    _m = pd.read_parquet(_p)
    if "trade_date" in _m.columns:
        _m = _m.set_index("trade_date")
    _m = _m.apply(pd.to_numeric, errors="coerce").sort_index()
    _m.index = _m.index.astype(int)
    _md = pd.Series(_m.index.values)
    _me = set(_md.groupby(_md // 100).max().tolist())
    _slice = _m.loc[[d for d in _m.index if d in _me]].astype("float32")
    _exposures[_n] = _slice
    if {int(_strict)}:
        _st = _os.stat(_p)
        _key = "__m{{}}_s{{}}_v{{}}".format(_st.st_mtime_ns, _st.st_size, {_algo_v})
    else:
        _key = "__m{{}}".format(int(_os.path.getmtime(_p)))
    _dst = _os.path.join(_expo_root, "monthend", _n + _key + ".parquet")
    _os.makedirs(_os.path.dirname(_dst), exist_ok=True)
    _tmp = _dst + ".tmp{{}}".format(_os.getpid())
    _slice.to_parquet(_tmp)
    try:
        _os.replace(_tmp, _dst)
    except OSError:
        pass  # another worker wrote the same slice first; content identical
ret_col = "fwd_ret_{{}}d".format(holding)
tier1_ics = []
tier1_expo_seen = {{}}
for date in month_ends:
    if date not in matrix.index:
        continue
    frow = matrix.loc[date].dropna()
    dfx = pd.DataFrame({{"f": frow}})
    used_cols = []
    for c, emat in _exposures.items():
        if date in emat.index:
            dfx[c] = emat.loc[date]
            used_cols.append(c)
    if not used_cols:
        continue
    dfx = dfx.dropna()
    fwd_row = fwd[fwd["trade_date"] == date][["ts_code", ret_col]].dropna(subset=[ret_col])
    dfx = dfx.merge(fwd_row.set_index("ts_code"), left_index=True, right_index=True, how="inner")
    if len(dfx) < 50:
        continue
    fr = dfx["f"].rank(pct=True).to_numpy()
    X = np.column_stack(
        [np.ones(len(dfx))] + [dfx[c].rank(pct=True).to_numpy() for c in used_cols]
    )
    beta, _, _, _ = np.linalg.lstsq(X, fr, rcond=None)
    resid = fr - X.dot(beta)
    ic, _ = spearmanr(resid, dfx[ret_col].to_numpy())
    if pd.notna(ic):
        tier1_ics.append(float(ic))
        for c in used_cols:
            tier1_expo_seen[c] = tier1_expo_seen.get(c, 0) + 1

tier1_fields = {{}}
if tier1_ics:
    arr = np.asarray(tier1_ics, dtype=float)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    tier1_fields["tier1_ic_mean"] = float(arr.mean())
    tier1_fields["tier1_ic_t"] = float(arr.mean() / (sd / np.sqrt(len(arr)))) if sd > 0 else None
    tier1_fields["tier1_icir"] = float(arr.mean() / sd) if sd > 0 else None
    tier1_fields["tier1_n_months"] = int(len(arr))
    ic_mean = summary.get("IC_mean")
    if ic_mean is not None and pd.notna(ic_mean) and abs(float(ic_mean)) > 1e-9:
        tier1_fields["tier1_retention"] = float(arr.mean() / float(ic_mean))
if tier1_ics:
    tier1_fields["tier1_exposures"] = ",".join(
        sorted(c for c, k in tier1_expo_seen.items() if k >= len(tier1_ics) * 0.5)
    )
elif _exposures:
    tier1_fields["tier1_exposures"] = "(no month met the >=50 bond floor)"

# tier1 residual IC on the next-open execution口径 (batch-2): the candidate
# gate reads THIS series, not the close-to-close one above. Same ten
# exposures, same >=50 bond floor; months without a valid next-open return
# for enough bonds simply drop out (un-evaluable, not zero).
tier1_no_fields = {{}}
if _v2 and fwd_no is not None:
    _no_col = "fwd_no_ret_{{}}d".format(holding)
    tier1_no_ics = []
    for date in month_ends:
        if date not in matrix.index:
            continue
        frow = matrix.loc[date].dropna()
        dfx = pd.DataFrame({{"f": frow}})
        used_cols = []
        for c, emat in _exposures.items():
            if date in emat.index:
                dfx[c] = emat.loc[date]
                used_cols.append(c)
        if not used_cols:
            continue
        dfx = dfx.dropna()
        fwd_row = fwd_no[fwd_no["trade_date"] == date][["ts_code", _no_col]].dropna(subset=[_no_col])
        dfx = dfx.merge(fwd_row.set_index("ts_code"), left_index=True, right_index=True, how="inner")
        if len(dfx) < 50:
            continue
        fr = dfx["f"].rank(pct=True).to_numpy()
        X = np.column_stack(
            [np.ones(len(dfx))] + [dfx[c].rank(pct=True).to_numpy() for c in used_cols]
        )
        beta, _, _, _ = np.linalg.lstsq(X, fr, rcond=None)
        resid = fr - X.dot(beta)
        ic, _ = spearmanr(resid, dfx[_no_col].to_numpy())
        if pd.notna(ic):
            tier1_no_ics.append(float(ic))
    if tier1_no_ics:
        arr = np.asarray(tier1_no_ics, dtype=float)
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        tier1_no_fields["tier1_no_ic_mean"] = float(arr.mean())
        tier1_no_fields["tier1_no_ic_t"] = float(arr.mean() / (sd / np.sqrt(len(arr)))) if sd > 0 else None
        tier1_no_fields["tier1_no_icir"] = float(arr.mean() / sd) if sd > 0 else None
        tier1_no_fields["tier1_no_n_months"] = int(len(arr))
        no_mean = no_summary.get("no_IC_mean")
        if no_mean is not None and pd.notna(no_mean) and abs(float(no_mean)) > 1e-9:
            tier1_no_fields["tier1_no_retention"] = float(arr.mean() / float(no_mean))

row = dict(summary)
row.update(tier1_fields)
row.update(no_summary)
row.update(tier1_no_fields)
# pre-registered queue evaluation (2026-09-20): defensive hold-gate /
# terms event-study metrics ride alongside the IC block. Queue factors are
# NOT ranked by IC; the landing screen reads these fields instead.
_queue = "{self.setting.queue}"
if _queue != "legacy":
    try:
        import importlib.util as _ilu
        from pathlib import Path as _P
        _spec = _ilu.spec_from_file_location(
            "cb_queue_eval", str(_P(r"{Path(__file__).resolve().parent}") / "_queue_eval.py"))
        _qe = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_qe)
        _qm = _qe.evaluate(_queue, r"{self.setting.myakshare_path}", "{factor_name}", matrix)
        if isinstance(_qm, dict):
            for _k, _v in _qm.items():
                if isinstance(_v, (int, float, str, bool)) or _v is None:
                    row[_k] = _v
    except Exception as _qe_err:
        row["queue_error"] = "{{}}: {{}}".format(type(_qe_err).__name__, _qe_err)
# P5: ship the monthly IC series out of the eval subprocess (rounded floats;
# NaN -> null) - the dead-axis rhythm check and the 2D engine-cap rule both
# consume it.
row["ic_series"] = [
    [int(r["trade_date"]), None if pd.isna(r["IC"]) else round(float(r["IC"]), 6)]
    for _, r in ic_series.iterrows()
]
if _v2 and isinstance(no_ic_series, pd.DataFrame) and len(no_ic_series):
    row["no_ic_series"] = [
        [int(r["trade_date"]), None if pd.isna(r["IC"]) else round(float(r["IC"]), 6)]
        for _, r in no_ic_series.iterrows()
    ]
print(json.dumps(row, default=str))
"""
        res = self._run_heavy(
            [sys.executable, "-c", eval_script],
            kind="eval",
            label=factor_name,
            cwd=self.setting.myakshare_path,
            timeout=self.setting.eval_timeout,
            rss_limit_gb=float(getattr(self.setting, "eval_rss_limit_gb", 0.0) or 0.0),
        )
        if res["reason"] == "timeout":
            raise RuntimeError(
                f"IC evaluation timed out after {self.setting.eval_timeout}s "
                "(engineering limit, not a factor verdict)"
            )
        if res["reason"] == "rss_kill":
            peak = (res["peak_rss_bytes"] or 0) / 1024**3
            raise RuntimeError(
                f"IC evaluation killed: peak RSS {peak:.2f}GB > "
                f"{self.setting.eval_rss_limit_gb}GB (engineering memory limit, "
                "not a factor verdict)"
            )
        if res["returncode"] != 0:
            raise RuntimeError(f"IC evaluation failed: {(res['stderr'] or res['stdout'])[-1500:]}")
        metrics = json.loads(res["stdout"].strip().splitlines()[-1])
        metrics.setdefault("factor", factor_name)
        ic_series = metrics.pop("ic_series", [])
        metrics.pop("no_ic_series", None)  # host-side rhythm gates stay on the c2c series
        metrics["expected_direction"] = expected_direction
        if _v2 and static_findings:
            metrics["future_static"] = static_findings

        # Value-level dedup against the reference set (warehouse + accepted
        # trial factors + same-batch siblings accepted earlier this round).
        # With dedup_first this is already computed (and passed) before the
        # eval subprocess - reuse it instead of recomputing.
        metrics.update(
            early_redundancy
            if early_redundancy is not None
            else self._redundancy_check(factor_name, matrix, extra_refs=extra_refs)
        )

        # ---- P5 gates (2026-09-11) -------------------------------------------
        # dead-axis IC-rhythm reskin (single-layer conviction BY DESIGN: the
        # frozen reference set carries the prior dead-axis verdict, rhythm
        # similarity transfers it; two-sided - mirrors ride the same exposure)
        dead_axis_note = None
        refs = self._dead_axis_refs()
        if refs and ic_series:
            da = ec.dead_axis_hit(
                ic_series, refs,
                self.setting.dead_axis_ic_threshold,
                self.setting.rhythm_min_months,
            )
            metrics["dead_axis_rhythm"] = da
        # construction diversity: complexity ceiling + 2D blueprint cap
        engine_fields = {}
        if code:
            sk = ec.skeleton_keys(code, self.setting.atom_components)
            sk["family"] = ec.detect_family(code)
            engine_fields = sk

        complexity_over = bool(
            code and engine_fields["complexity_score"] > self.setting.complexity_max_score
        )
        engine_capped = False
        if not complexity_over:
            cap_state = self._engine_registry().cap_state(
                ic_series,
                self.setting.engine_family_cap,
                self.setting.rhythm_exemption_threshold,
                self.setting.rhythm_min_months,
            )
            engine_fields["cap_state"] = cap_state
            engine_capped = bool(cap_state.get("capped"))
        if engine_fields:
            metrics["engine"] = engine_fields

        if complexity_over:
            veto = (
                f"COMPLEXITY_CEILING: AST complexity {engine_fields['complexity_score']} > "
                f"{self.setting.complexity_max_score} (clean-factor ceiling); quarantined. Do "
                "NOT dodge the construction-diversity cap by stacking operators."
            )
        elif engine_capped:
            cs = engine_fields["cap_state"]
            veto = (
                "RHYTHM_CAP: this factor's monthly-IC rhythm already matches "
                f"{cs.get('count')} accepted factor(s) within "
                f"{self.setting.engine_cap_window_hours:.0f}h (closest "
                f"'{(cs.get('closest') or {}).get('name')}' at "
                f"{(cs.get('closest') or {}).get('rhythm_corr')}; per-worker cap "
                f"{self.setting.engine_family_cap}); quarantined. Same construction AND "
                "same rhythm = a re-roll of the same bet; vary the economics so the "
                "bet wins/loses in different months, or change economic driver."
            )
        elif (
            metrics.get("dead_axis_rhythm", {}).get("hit")
            and self.setting.dead_axis_ic_mode == "enforce"
        ):
            da = metrics["dead_axis_rhythm"]
            veto = (
                f"DEAD_AXIS_RESKIN: monthly-IC rhythm corr {da.get('ic_rhythm_corr')} with "
                f"'{da.get('closest_ref')}' (a factor already REJECTed for dead-axis "
                "membership); quarantined. Rotating the statistic (HHI / entropy / "
                "concentration / burst coordination / participation covariance / ...) "
                "does not change the dead axis."
            )
            dead_axis_note = da
        elif metrics.get("is_redundant"):
            twin_note = " (same-batch twin)" if metrics.get("twin_in_batch") else ""
            veto = (
                f"REDUNDANT{twin_note} with '{metrics.get('closest_factor')}' "
                f"(mean|corr|={metrics.get('max_abs_corr')} >= {self.setting.redundancy_threshold}); "
                "quarantined, NOT added to the factor warehouse. Do not "
                "re-parameterize this family; propose a different economic axis."
            )
        else:
            veto = None

        # ---- batch-2 gates before landing (eval_v2) ------------------------
        # 1. point-in-time verification by prefix recompute; static findings
        #    alone are suspicion - a clean prefix recompute clears them, a
        #    mismatch is DATA_INVALID, anything unverifiable is 待审.
        if _v2 and veto is None:
            if code:
                pit_ok, pit_note = self._future_data_check(factor_name, code, vals)
            else:
                pit_ok, pit_note = False, "no factor code; cannot verify point-in-time"
            metrics["pit_check"] = {"ok": pit_ok, "note": pit_note}
            if not pit_ok:
                if str(pit_note).startswith("mismatch"):
                    veto = (
                        f"DATA_INVALID: future-data prefix recompute {pit_note}; values "
                        f"before {self.setting.prefix_check_cutoff} changed when the "
                        "future was removed; quarantined."
                    )
                else:
                    veto = (
                        f"PIT_UNVERIFIED: {pit_note}; quarantined pending manual review "
                        "(待审), not a research rejection."
                    )
        # 2. acceptance guard: another worker may have landed a twin while
        #    this evaluation ran; re-check against files newer than our start.
        if (
            _v2
            and veto is None
            and getattr(self.setting, "accept_guard", False)
        ):
            late = self._redundancy_check(
                factor_name, matrix, only_files_newer_than=eval_started_ts
            )
            if late.get("is_redundant"):
                veto = (
                    f"REDUNDANT (late twin) with '{late.get('closest_factor')}' "
                    f"(mean|corr|={late.get('max_abs_corr')}); another worker landed it "
                    "while this one evaluated; quarantined."
                )
        # 3. mining-side candidate initial screen (NOT a research verdict;
        #    the host validation-side survive gate stays unchanged).
        if _v2 and veto is None:
            if _queue_mode:
                # queue factors land on the pre-registered queue gates, not
                # the IC-direction screen (framework §1; e.g. a defensive
                # hold-gate has no expected residual-IC sign to match).
                promoted = metrics.get("promoted_diag")
                screen = {
                    "pass": bool(promoted),
                    "failed": (
                        None if promoted else (
                            metrics.get("queue_error")
                            or "queue gates not met (see gates.*/T_G*/D_G* fields)"
                        )
                    ),
                }
                metrics["screen"] = screen
            else:
                screen = self._candidate_screen(metrics, matrix)
                metrics["screen"] = screen
            if not screen["pass"]:
                veto = (
                    "SCREEN_FAIL (mining-side initial screen; diagnostic, not a "
                    f"research verdict): {screen['failed']}"
                )

        if veto:
            rejected_dir = Path(self.setting.rejected_output_path)
            rejected_dir.mkdir(parents=True, exist_ok=True)
            out_path = rejected_dir / f"{factor_name}.parquet"
            matrix.to_parquet(out_path)
            metrics["rejected"] = veto
        else:
            out_path = self.output_dir / f"{factor_name}.parquet"
            if _v2 and getattr(self.setting, "accept_guard", False):
                with self._accept_lock():
                    matrix.to_parquet(out_path)
            else:
                matrix.to_parquet(out_path)
            metrics["rejected"] = None
            # the rhythm cap needs every accepted factor's IC series, even
            # when the source code was unavailable for fingerprinting
            self._engine_registry().add(
                factor_name,
                engine_fields.get("l0_signature", ""),
                engine_fields.get("l1_blueprint", ""),
                engine_fields.get("family"),
                ic_series,
            )
        metrics["output_path"] = str(out_path)
        metrics["accepted"] = veto is None
        if _v2:
            # status machine: legacy `accepted` stays for compatibility but is
            # no longer a research-pass marker; CANDIDATE_REVIEW factors await
            # host-side validation before any promotion.
            if metrics["rejected"] is None:
                metrics["status"] = "CANDIDATE_REVIEW"
            elif str(metrics["rejected"]).startswith("DATA_INVALID"):
                metrics["status"] = "DATA_INVALID"
            else:
                metrics["status"] = "DIAGNOSTIC_ONLY"
        ec.append_event(self._engine_event_log_path(), {
            "ts": time.time(),
            "event": "accepted" if veto is None else str(veto).split(":")[0],
            "factor": factor_name,
            **({"blueprint": engine_fields.get("l1_blueprint"),
                "family": engine_fields.get("family"),
                "complexity": engine_fields.get("complexity_score")} if code else {}),
        })

        # absorbed-by-style flag: only meaningful with enough tier1 months.
        if metrics.get("tier1_n_months") is not None and metrics["tier1_n_months"] >= 24:
            retention = metrics.get("tier1_retention")
            metrics["tier1_absorbed"] = (
                bool(retention < 0.3) if retention is not None else None
            )
        else:
            metrics["tier1_absorbed"] = None
        return metrics

    def _reference_dirs(self) -> list[Path]:
        """Dedup reference dirs: the warehouse plus the accepted trial output
        (when an isolated factor_output_path is configured), so accepted new
        factors are visible to later rounds and same-batch siblings."""
        dirs = [self.factor_dir]
        out = Path(self.output_dir)
        if str(out) != str(self.factor_dir):
            dirs.append(out)
        return dirs

    # ------------------------------------------------------- P5 gate helpers
    def _engine_event_log_path(self) -> Path:
        """Shared append-only observability log (myAKShare bind mount is the
        only path all three workers see; the gitignore volumes are NOT
        shared - verified 2026-09-11)."""
        return Path(self.setting.myakshare_path) / "git_ignore_folder" / "engine_events.jsonl"

    def _engine_registry(self):
        if self._engine_registry_obj is None:
            from rdagent.scenarios.cb_factor.engine_check import EngineRegistry

            self._engine_registry_obj = EngineRegistry(
                Path(self.setting.engine_registry_path).resolve(),
                window_hours=self.setting.engine_cap_window_hours,
            )
        return self._engine_registry_obj

    def _dead_axis_refs(self) -> dict:
        if self._dead_axis_refs_cache is None:
            from rdagent.scenarios.cb_factor.engine_check import load_dead_axis_refs

            self._dead_axis_refs_cache = load_dead_axis_refs(
                Path(__file__).resolve().parent / "data" / "dead_axis_ic_refs.json"
            )
        return self._dead_axis_refs_cache

    # ------------------------------------------------------ heavy-task runner
    def _run_heavy(
        self,
        args: list[str],
        *,
        kind: str,
        label: str,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        rss_limit_gb: float = 0.0,
    ) -> dict:
        """Run one heavy subprocess (snapshot / factor execution / IC eval)
        under the cross-worker slot lease with RSS instrumentation.

        Batch-1 (2026-09-12): with ``heavy_slots=0`` (default) this is a
        passthrough with the same captured output as ``subprocess.run``; with
        slots enabled it bounds machine-wide heavy concurrency to the slot
        count (worst-case VM budget, see conf.heavy_slots) and records
        wait time / RSS peak / cgroup peak delta to heavy_metrics.jsonl.
        The optional RSS kill line turns a balloon into an engineering error
        instead of a cgroup OOM kill.
        """
        with _hs.heavy_task(self.setting, kind=kind, label=label) as handle:
            result = _hs.run_with_watch(
                args,
                cwd=cwd,
                timeout=timeout,
                rss_limit_gb=rss_limit_gb,
                poll_s=float(getattr(self.setting, "eval_rss_poll_s", 2.0)),
            )
            handle.peak_rss_bytes = result["peak_rss_bytes"]
            return result

    # -------------------------------------------------- batch-2 gate helpers
    @staticmethod
    def _month_end_dates_of(matrix: pd.DataFrame) -> list[int]:
        dates = pd.Series(matrix.index.values)
        month_ends = set(dates.groupby(dates // 100).max().tolist())
        return [d for d in matrix.index if d in month_ends]

    def _candidate_screen(self, metrics: dict, matrix: pd.DataFrame) -> dict:
        """Mining-side candidate initial screen (batch-2).

        Passing only routes the factor into the trial candidate queue for
        host-side review; it is NOT a research verdict and the validation-
        side survive gate (retention 0.5) is unchanged. Requirements:
        >=screen_min_months valid month-ends (raw and tier1), median
        month-end width >=screen_min_bonds, all ten exposures present, raw
        and tier1 residual IC same sign, tier1_retention >= 0.3, >=
        screen_min_no_months next-open months with tier1_no_retention >=
        screen_min_no_retention (2026-09-13), direction pre-declared in the
        spec, and the next-open residual IC matching the declared direction.
        """
        import numpy as np

        checks: dict[str, bool] = {}
        reasons: list[str] = []

        def _req(name: str, ok: bool, why: str) -> None:
            checks[name] = bool(ok)
            if not ok:
                reasons.append(why)

        _req(
            "min_months",
            (metrics.get("n_months") or 0) >= self.setting.screen_min_months,
            f"n_months={metrics.get('n_months')}<{self.setting.screen_min_months}",
        )
        me_rows = matrix.loc[self._month_end_dates_of(matrix)]
        width = me_rows.notna().sum(axis=1)
        med = float(width.median()) if len(width) else 0.0
        _req(
            "min_bonds_median",
            med >= self.setting.screen_min_bonds,
            f"median month-end width={med:.0f}<{self.setting.screen_min_bonds}",
        )
        wanted = {x.strip() for x in str(self.setting.tier1_exposures).split(",") if x.strip()}
        seen = {x.strip() for x in str(metrics.get("tier1_exposures") or "").split(",") if x.strip()}
        _req(
            "exposures_complete",
            wanted <= seen,
            f"tier1 exposures incomplete, missing {sorted(wanted - seen)}",
        )
        _req(
            "tier1_months",
            (metrics.get("tier1_n_months") or 0) >= self.setting.screen_min_months,
            f"tier1_n_months={metrics.get('tier1_n_months')}<{self.setting.screen_min_months}",
        )
        ret = metrics.get("tier1_retention")
        _req(
            "retention",
            ret is not None and pd.notna(ret) and float(ret) >= self.setting.screen_min_retention,
            f"tier1_retention={ret}<{self.setting.screen_min_retention}",
        )
        no_months = metrics.get("tier1_no_n_months")
        _req(
            "no_months",
            no_months is not None and pd.notna(no_months)
            and int(no_months) >= self.setting.screen_min_no_months,
            f"tier1_no_n_months={no_months}<{self.setting.screen_min_no_months}"
            " (next-open leg has too few evaluable months)",
        )
        no_ret = metrics.get("tier1_no_retention")
        _req(
            "no_retention",
            no_ret is not None and pd.notna(no_ret)
            and float(no_ret) >= self.setting.screen_min_no_retention,
            f"tier1_no_retention={no_ret}<{self.setting.screen_min_no_retention}"
            " (next-open retention below floor)",
        )
        raw, resid = metrics.get("IC_mean"), metrics.get("tier1_ic_mean")
        _req(
            "raw_resid_same_sign",
            raw is not None
            and resid is not None
            and pd.notna(raw)
            and pd.notna(resid)
            and abs(float(resid)) > 0
            and np.sign(float(raw)) == np.sign(float(resid)),
            f"raw IC_mean={raw} vs tier1 residual={resid} sign mismatch/zero",
        )
        direction = metrics.get("expected_direction")
        _req(
            "direction_declared",
            direction in (1, -1),
            "expected_direction not pre-declared (+1/-1) in the factor spec",
        )
        no_resid = metrics.get("tier1_no_ic_mean")
        if direction in (1, -1):
            _req(
                "direction_match",
                no_resid is not None
                and pd.notna(no_resid)
                and abs(float(no_resid)) > 0
                and (1 if float(no_resid) > 0 else -1) == direction,
                f"next-open residual IC {no_resid} contradicts declared direction {direction:+d}",
            )
        return {"pass": not reasons, "failed": "; ".join(reasons), "checks": checks,
                "median_width": round(med, 1)}

    def _run_code_on_snapshot(
        self, code: str, factor_name: str, snapshot: Path, tag: str
    ) -> pd.DataFrame | None:
        """Execute generated factor code against a specific snapshot parquet
        (prefix-recompute helper). RLIMIT-wrapped and heavy-slot admitted."""
        ws = Path(self.setting.workspace_root).resolve() / f"_prefix_{tag}_{factor_name}"
        ws.mkdir(parents=True, exist_ok=True)
        factor_path = ws / "factor.py"
        factor_path.write_text(code, encoding="utf-8")
        out_parquet = ws / "factor_values.parquet"
        runner_script = f"""
import sys
import pandas as pd
from importlib import util as iu
spec = iu.spec_from_file_location("factor_mod", r"{factor_path}")
mod = iu.module_from_spec(spec)
spec.loader.exec_module(mod)
df = pd.read_parquet(r"{snapshot}")
out = mod.calculate(df)
assert set(["trade_date", "ts_code", "factor_value"]).issubset(out.columns)
out.to_parquet(r"{out_parquet}")
print("OK", len(out))
"""
        res = self._run_heavy(
            [sys.executable, str(_RLIMIT_EXEC_PY), "-c", runner_script],
            kind="prefix",
            label=factor_name,
            cwd=ws,
            timeout=self.setting.execution_timeout,
        )
        if res["returncode"] != 0 or not out_parquet.exists():
            return None
        return pd.read_parquet(out_parquet)

    def _future_data_check(
        self, factor_name: str, code: str, vals: pd.DataFrame
    ) -> tuple[bool, str]:
        """Point-in-time verification by prefix recompute (batch-2).

        Rerun the factor code on the snapshot truncated at
        prefix_check_cutoff; the values on earlier dates must be unchanged
        when the future is removed. Returns (ok, note): note 'clean' when
        identical, 'mismatch...' when values moved (future leakage), and
        'unverified...' on engineering failure - never silently passed.
        """
        import numpy as np

        cutoff = int(self.setting.prefix_check_cutoff)
        try:
            snap = Path(self.setting.local_snapshot_path).resolve()
            if not snap.exists():
                snap = self.data_cache_path
            if not snap.exists():
                return False, "unverified: no data snapshot available"
            prefix_dir = Path(self.setting.shared_cache_root) / "snapshot_prefix"
            prefix_dir.mkdir(parents=True, exist_ok=True)
            prefix_snap = prefix_dir / f"cb_{self.setting.start_date}_{cutoff}.parquet"
            if not prefix_snap.exists():
                # predicate pushdown: only the pre-cutoff rows are ever
                # materialized (a full snapshot read in a dev/smoke container
                # once pushed the whole WSL2 VM into OOM - 2026-09-12)
                head = pd.read_parquet(snap, filters=[("trade_date", "<=", cutoff)])
                if head.empty:
                    return False, "unverified: empty prefix snapshot"
                from rdagent.scenarios.cb_factor._shared_cache import atomic_write_parquet

                atomic_write_parquet(head, prefix_snap)
        except Exception as e:  # noqa: BLE001 - verification infra failure
            return False, f"unverified: prefix snapshot build failed ({type(e).__name__}: {e})"

        try:
            prefix_vals = self._run_code_on_snapshot(code, factor_name, prefix_snap, str(cutoff))
        except RuntimeError as e:
            return False, f"unverified: prefix rerun failed ({e})"
        if prefix_vals is None or prefix_vals.empty:
            return False, "unverified: prefix rerun produced no output"

        # compare on the last trading dates before the cutoff
        # (prefix_check_compare_days, default 60 — was hardcoded 20 until
        # 2026-09-13, so leaks earlier than the final month slipped through)
        dates = sorted(d for d in vals["trade_date"].unique() if d <= cutoff)
        if not dates:
            return False, "unverified: no overlapping dates before cutoff"
        compare_days = int(getattr(self.setting, "prefix_check_compare_days", 60) or 60)
        check_dates = set(dates[-compare_days:])
        a = vals[vals["trade_date"].isin(check_dates)][["trade_date", "ts_code", "factor_value"]]
        b = prefix_vals[prefix_vals["trade_date"].isin(check_dates)][
            ["trade_date", "ts_code", "factor_value"]
        ]
        m = a.merge(b, on=["trade_date", "ts_code"], suffixes=("_full", "_prefix"))
        m = m.dropna(subset=["factor_value_full", "factor_value_prefix"])
        if len(m) < 100:
            return False, f"unverified: only {len(m)} comparable rows before cutoff"
        diff = (m["factor_value_full"].astype(float) - m["factor_value_prefix"].astype(float)).abs()
        scale = m["factor_value_full"].astype(float).std() or 1.0
        worst = float(diff.max())
        if worst > 1e-8 * max(1.0, float(scale)):
            return False, (
                f"mismatch: {int((diff > 1e-8 * max(1.0, float(scale))).sum())}/{len(m)} rows "
                f"changed when truncating at {cutoff} (max|delta|={worst:.3e})"
            )
        return True, "clean"

    @contextmanager
    def _accept_lock(self):
        """Cross-worker acceptance lock (batch-2): one landing at a time
        machine-wide, so the incremental re-check and the parquet write are
        atomic against twin co-acceptance by another worker."""
        lease = _hs.HeavySlotLease(
            self.setting.shared_cache_root,
            slots=1,
            ttl_s=self.setting.heavy_slot_ttl_s,
            heartbeat_s=self.setting.heavy_slot_heartbeat_s,
            poll_s=self.setting.heavy_slot_poll_s,
            prefix="accept",
        )
        if not lease.acquire(float(getattr(self.setting, "accept_guard_wait_s", 600.0))):
            raise RuntimeError(
                "ACCEPT_LOCK: acceptance lock not free in time (engineering limit, "
                "not a factor verdict)"
            )
        try:
            yield
        finally:
            lease.release()

    def _redundancy_check(
        self,
        factor_name: str,
        new_matrix: pd.DataFrame,
        extra_refs: dict[str, pd.DataFrame] | None = None,
        only_files_newer_than: float | None = None,
    ) -> dict:
        """Compare a new factor against all reference factors.

        For each month-end date, compute the cross-sectional Spearman correlation
        between the new factor and each existing factor; report the factor with
        the highest average |correlation|. Redundant if > redundancy_threshold.
        Cross-sections too narrow for the primary bond floor are retried with
        the narrow floor instead of being skipped (2026-09-05 D2 fix:
        batch3 narrow-state factors with a 10-17 bond median previously
        escaped dedup entirely). extra_refs carries same-batch siblings
        accepted earlier in the round (2026-09-06 P2 fix: identical twins
        generated in one round must not both land).

        Month-end cross-sections of the whole reference set live in the shared
        cross-worker slice cache (one small parquet per factor, atomic writes,
        incremental by construction): reading the warehouse off the 9p mount
        stays a one-off per newly landed factor instead of a full-inventory
        rebuild whose multi-GB transient was the dominant OOM driver.
        """
        import numpy as np

        threshold = self.setting.redundancy_threshold

        def _normalize(matrix: pd.DataFrame) -> pd.DataFrame:
            """Warehouse parquets store trade_date as a column; pivot to the
            (trade_date x ts_code) matrix form and coerce to numeric."""
            if "trade_date" in matrix.columns:
                matrix = matrix.set_index("trade_date")
            matrix = matrix.apply(pd.to_numeric, errors="coerce")
            return matrix.sort_index()

        def _month_end_rows(matrix: pd.DataFrame) -> pd.DataFrame:
            dates = pd.Series(matrix.index.values)
            month_ends = set(dates.groupby(dates // 100).max().tolist())
            return matrix.loc[[d for d in matrix.index if d in month_ends]]

        refs: dict[str, Path] = {}
        for d in self._reference_dirs():
            for path in d.glob("*.parquet"):
                if (
                    only_files_newer_than is not None
                    and path.stat().st_mtime <= only_files_newer_than
                ):
                    continue  # acceptance-guard incremental recheck: new landings only
                refs.setdefault(path.stem, path)
        names_now = sorted(refs)

        # Shared cross-worker slice cache (2026-09-12): missing slices are
        # built one factor at a time (bounded transient), hot slices are
        # served from a small in-process LRU, and only new warehouse files
        # ever trigger work. Replaces the whole-inventory pickle cache.
        # batch-1: strict keys validate the embedded source fingerprint on
        # every read; single-pass mode drops the prebuild-everything-then-
        # rescan pass (with 731 slices vs a 256-entry LRU the prewarm
        # double-read most of the warehouse from disk).
        store = MonthEndSliceStore(
            self.setting.shared_cache_root,
            lru_bytes=float(getattr(self.setting, "cache_lru_bytes", 0.0) or 0.0),
            strict=bool(getattr(self.setting, "cache_strict", False)),
            algo_version=int(getattr(self.setting, "cache_algo_version", CACHE_ALGO_VERSION)),
        )
        single_pass = bool(getattr(self.setting, "dedup_single_pass", False))
        if not single_pass:
            built = store.prebuild(refs)
            if built:
                logger.info(
                    f"Month-end slice cache: built {built} new slice(s), "
                    f"{len(names_now)} reference factors total"
                )

        new_matrix = _normalize(new_matrix)
        # month-end dates present in the new factor
        dates = new_matrix.index.values
        month_ends = pd.Series(dates).groupby(pd.Series(dates) // 100).max().tolist()
        new_me = new_matrix.loc[[d for d in month_ends if d in new_matrix.index]]

        from scipy.stats import rankdata

        def _corr_profile(
            new_df: pd.DataFrame, other_df: pd.DataFrame, min_dates: int = 12, min_bonds: int = 30
        ) -> list[float]:
            """Vectorized per-date Spearman between two (dates x bonds) frames."""
            common_dates = new_df.index.intersection(other_df.index)
            if len(common_dates) < min_dates:
                return []
            new_df = new_df.loc[common_dates]
            other_df = other_df.loc[common_dates]
            cols = new_df.columns.intersection(other_df.columns)
            if len(cols) < min_bonds:
                return []
            a = new_df[cols].to_numpy(dtype=float)
            b = other_df[cols].to_numpy(dtype=float)
            mask = ~(np.isnan(a) | np.isnan(b))
            cnt = mask.sum(axis=1)
            ok = cnt >= min_bonds
            if not ok.any():
                return []
            # NaN -> +inf ranks last; masked out of the moments below, so the
            # ranks of valid entries are unaffected (ties handled by 'average').
            ar = rankdata(np.where(np.isnan(a), np.inf, a), axis=1)
            br = rankdata(np.where(np.isnan(b), np.inf, b), axis=1)
            m = mask.astype(float)
            cnt_safe = np.where(cnt > 0, cnt, 1)
            am = (ar * m).sum(axis=1) / cnt_safe
            bm = (br * m).sum(axis=1) / cnt_safe
            ac = (ar - am[:, None]) * m
            bc = (br - bm[:, None]) * m
            cov = (ac * bc).sum(axis=1) / cnt_safe
            va = (ac * ac).sum(axis=1) / cnt_safe
            vb = (bc * bc).sum(axis=1) / cnt_safe
            denom = np.sqrt(va * vb)
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = np.where(denom > 0, cov / denom, np.nan)
            return corr[ok & ~np.isnan(corr)].tolist()

        best = {"max_abs_corr": 0.0, "closest_factor": None, "is_redundant": False, "twin_in_batch": False}

        def _consider(other_name: str, other_me: pd.DataFrame, twin: bool) -> None:
            if len(other_me) < 12:
                return
            corrs = _corr_profile(
                new_me, other_me, min_bonds=self.setting.dedup_min_bonds
            )
            if not corrs:
                # narrow-state fallback: cross-sections below the primary bond
                # floor are still compared at the relaxed floor instead of
                # escaping dedup entirely (batch3 stray lesson)
                corrs = _corr_profile(
                    new_me, other_me, min_bonds=self.setting.dedup_min_bonds_narrow
                )
            if not corrs:
                return
            min_eff = int(getattr(self.setting, "dedup_min_eff_months", 0) or 0)
            if min_eff and len(corrs) < min_eff:
                return  # batch-2: too few months actually contribute to the mean
            mean_abs = float(np.mean(np.abs(corrs)))
            if mean_abs > best["max_abs_corr"]:
                best.update(
                    {
                        "max_abs_corr": round(mean_abs, 4),
                        "closest_factor": other_name,
                        "is_redundant": bool(mean_abs > threshold),
                        "twin_in_batch": twin,
                    }
                )

        for other_name in names_now:
            if other_name == factor_name:
                continue
            if single_pass:
                # ensure() validates the strict key against the current source
                # and rebuilds stale slices inline: exactly one load per ref
                # per check, no separate prewarm pass. A cold strict cache
                # rebuilds every slice here, so release arrow's cached
                # allocations periodically (2026-09-12: a bulk build otherwise
                # grows past a 2.5 GB cgroup).
                other_me = store.ensure(other_name, refs[other_name])
                if store.builds and store.builds % 50 == 0:
                    from rdagent.scenarios.cb_factor._shared_cache import release_arrow_memory

                    release_arrow_memory()
            else:
                other_me = store.get(other_name)
            if other_me is None:
                continue
            _consider(other_name, other_me, twin=False)
        if single_pass and store.builds:
            logger.info(
                f"Month-end slice cache (single pass): built {store.builds} "
                f"stale/missing slice(s), {len(names_now)} reference factors total"
            )
        # same-batch siblings accepted earlier this round: raw full matrices,
        # reduced to month-end rows before comparison
        for other_name, other in (extra_refs or {}).items():
            if other_name == factor_name:
                continue
            other_me = _month_end_rows(_normalize(other))
            _consider(other_name, other_me, twin=True)
        if best["is_redundant"]:
            logger.info(
                f"Factor {factor_name} is redundant with '{best['closest_factor']}' "
                f"(mean |corr|={best['max_abs_corr']:.3f} > {threshold})"
            )
        return best

    # ------------------------------------------------------------------ api
    def develop(self, exp: Experiment) -> Experiment:
        """Execute all sub-tasks; attach results as exp.result (DataFrame)."""
        rows = []
        batch_accepted: dict[str, pd.DataFrame] = {}
        _v2 = bool(getattr(self.setting, "eval_v2", False))
        for task, ws in zip(exp.sub_tasks, exp.sub_workspace_list):
            code = ws.file_dict.get("factor.py") if ws and getattr(ws, "file_dict", None) else None
            feedback, vals = self._execute_factor(task, workspace=ws, code=code)
            if vals is None or vals.empty:
                rows.append({
                    "factor": task.factor_name,
                    "error": feedback,
                    **({"status": "EXECUTION_FAILED"} if _v2 else {}),
                })
                continue
            try:
                metrics = self._evaluate_factor(
                    task.factor_name,
                    vals,
                    extra_refs=batch_accepted,
                    code=code,
                    expected_direction=getattr(task, "expected_direction", None),
                )
                metrics["error"] = None
                rows.append(metrics)
                if metrics.get("accepted"):
                    # visible as a dedup reference for same-batch siblings
                    batch_accepted[task.factor_name] = vals.pivot(
                        index="trade_date", columns="ts_code", values="factor_value"
                    ).sort_index()
            except Exception as e:  # noqa: BLE001
                rows.append({
                    "factor": task.factor_name,
                    "error": str(e)[:500],
                    **({"status": "EXECUTION_FAILED"} if _v2 else {}),
                })
        exp.result = pd.DataFrame(rows)
        logger.log_object(exp.result, tag="cb factor eval result")
        return exp


class CBFactorExperiment2Feedback(Experiment2Feedback):
    """Summarize evaluation results into a HypothesisFeedback via LLM."""

    def __init__(self, scen: Any) -> None:
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING

        self.setting = CB_FACTOR_SETTING
        self.factor_dir = Path(self.setting.factor_warehouse_path)

    def generate_feedback(self, exp: Experiment, trace: Trace) -> HypothesisFeedback:
        hypothesis = exp.hypothesis
        current = exp.result
        task_details = [t.get_task_information() for t in exp.sub_tasks] if exp.sub_tasks else []

        baseline = None
        sota = trace.get_sota_hypothesis_and_experiment()
        if sota is not None and sota[1] is not None and getattr(sota[1], "result", None) is not None:
            baseline = sota[1].result

        def fmt(df: pd.DataFrame | None) -> str:
            if df is None or not isinstance(df, pd.DataFrame) or df.empty:
                return "No baseline result yet (first round)."
            return df.to_string(index=False, max_colwidth=60)

        # explicit veto digest: the full `rejected` strings get truncated by
        # max_colwidth in fmt(), which historically let clone vetoes slip out
        # of the feedback text unnoticed (2026-09-06 P2 fix).
        veto_lines: list[str] = []
        caution_lines: list[str] = []
        if isinstance(current, pd.DataFrame) and not current.empty:
            for _, r in current.iterrows():
                rej = r.get("rejected")
                if rej is not None and pd.notna(rej) and str(rej).strip():
                    veto_lines.append(f"- {r.get('factor')}: {str(rej)}")
                elif r.get("tier1_absorbed") is True:
                    veto_lines.append(
                        f"- {r.get('factor')}: tier1_absorbed=True "
                        f"(re-skin of known style exposures; tier1_retention="
                        f"{r.get('tier1_retention')})"
                    )
                else:
                    da = r.get("dead_axis_rhythm")
                    if isinstance(da, dict) and da.get("hit"):
                        # soft-mode caution (P5: dead-axis enforcement failed
                        # its calibration gate; the flag still feeds back)
                        caution_lines.append(
                            f"- {r.get('factor')}: CAUTION monthly-IC rhythm corr "
                            f"{da.get('ic_rhythm_corr')} with '{da.get('closest_ref')}' "
                            "(a REJECTed dead-axis factor). Verify the economic driver "
                            "is genuinely different, not a statistic re-skin."
                        )
        veto_block = ""
        if veto_lines:
            veto_block = (
                "\n\nVETOED / ABSORBED this round (do NOT re-propose these axes "
                "and do NOT re-parameterize the same family):\n" + "\n".join(veto_lines)
            )
        if caution_lines:
            veto_block += (
                "\n\nCAUTION (not vetoed, but verify the driver is genuinely "
                "different):\n" + "\n".join(caution_lines)
            )

        combined = (
            f"Current experiment results:\n{fmt(current)}\n\n"
            f"Baseline (SOTA) results:\n{fmt(baseline)}{veto_block}"
        )

        sys_prompt = T(".prompts:factor_feedback_generation.system").r()
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as _s

        _fb_budget = None
        _fb_tail = T(".prompts:factor_feedback_generation.tail").r()
        if getattr(_s, "prompt_v2", False):
            # v2 (2026-09-13): the budget caps the FINAL request — the blob is
            # rendered exactly once through user_v2 (hypothesis/task_details
            # live INSIDE the blob), the system prompt is measured, and the
            # recorded tokens_in is the true request size
            from rdagent.scenarios.cb_factor._prompt_budget import PromptBudget

            _fb_budget = PromptBudget("feedback", _s.feedback_input_tokens)
            usr_prompt = _fb_budget.final_render(
                required=[("task_details", str(task_details)), ("hypothesis", str(hypothesis))],
                optional=[("combined_result", combined)],
                render=lambda blob: T(".prompts:factor_feedback_generation.user_v2").r(
                    assembled=blob, tail=_fb_tail
                ),
                system_prompt=sys_prompt,
                setting=_s,
            )
        else:
            usr_prompt = T(".prompts:factor_feedback_generation.user").r(
                hypothesis_text=str(hypothesis),
                task_details=str(task_details),
                combined_result=combined,
                tail=_fb_tail,
            )
        response = APIBackend().build_messages_and_create_chat_completion(
            user_prompt=usr_prompt,
            system_prompt=sys_prompt,
            json_mode=True,
        )
        from rdagent.utils import convert2bool

        try:
            r = json.loads(response)
        except json.JSONDecodeError as e:
            # one corrective retry with the specific parse error; a malformed
            # reply must not silently drop this round's feedback
            logger.warning(f"feedback JSON parse failed ({e}); one corrective retry")
            retry_prompt = usr_prompt + (
                f"\n\nYour previous reply was NOT valid JSON ({e}). Respond again with "
                "EXACTLY the JSON keys specified, no markdown fences, no commentary."
            )
            if _fb_budget is not None:
                # re-measure the ACTUAL retry request (2026-09-13: the retry
                # used to re-record the stale pre-retry blob count)
                _fb_budget.verify_final(retry_prompt, sys_prompt, _s, retry=1)
            retry = APIBackend().build_messages_and_create_chat_completion(
                user_prompt=retry_prompt,
                system_prompt=sys_prompt,
                json_mode=True,
            )
            r = json.loads(retry)

        # batch-3 + 2026-09-13 fix: replace-best is decided by CODE from the
        # evaluation table, not trusted from the model. A factor qualifies
        # only if accepted AND non-redundant AND tier1_retention >= floor.
        # Under eval_v2 (status column present) it must additionally be in
        # CANDIDATE_REVIEW state (not DIAGNOSTIC_ONLY / DATA_INVALID / ...)
        # with enough next-open months, next-open retention above its own
        # floor, and a next-open residual IC sign that matches the declared
        # direction — otherwise a close-only retention could push a factor
        # whose execution口径 leg is nearly empty into SOTA
        # (Trace.get_sota_hypothesis_and_experiment reads only `decision`).
        # Legacy rows (eval_v2 off, no status key) keep the legacy rule.
        def _qualified(df: pd.DataFrame | None) -> list[str]:
            if not isinstance(df, pd.DataFrame) or df.empty:
                return []
            min_ret = float(getattr(self.setting, "screen_min_retention", 0.3))
            min_no_ret = float(getattr(self.setting, "screen_min_no_retention", 0.3))
            min_no_months = int(getattr(self.setting, "screen_min_no_months", 24))
            out = []
            for _, row in df.iterrows():
                if row.get("accepted") is not True:
                    continue
                status = row.get("status")
                if status is not None and status != "CANDIDATE_REVIEW":
                    continue  # v2: only the candidate queue state may qualify
                ret = row.get("tier1_retention")
                if ret is None or pd.isna(ret) or float(ret) < min_ret:
                    continue
                if status == "CANDIDATE_REVIEW":
                    no_ret = row.get("tier1_no_retention")
                    no_months = row.get("tier1_no_n_months")
                    no_resid = row.get("tier1_no_ic_mean")
                    direction = row.get("expected_direction")
                    if (
                        no_ret is None
                        or pd.isna(no_ret)
                        or float(no_ret) < min_no_ret
                        or no_months is None
                        or pd.isna(no_months)
                        or int(no_months) < min_no_months
                        or no_resid is None
                        or pd.isna(no_resid)
                        or float(no_resid) == 0
                        or direction not in (1, -1)
                        or (1 if float(no_resid) > 0 else -1) != direction
                    ):
                        continue
                out.append(str(row.get("factor")))
            return out

        qualified = _qualified(current)
        model_decision = convert2bool(r.get("Replace Best Result", "no"))
        decision = bool(qualified)
        if model_decision != decision:
            r["Observations"] = (
                str(r.get("Observations", ""))
                + f"\n[System override: 'Replace Best Result' set to {'yes' if decision else 'no'} "
                f"by code - qualifying factors: {qualified or 'none'} "
                "(accepted AND non-redundant AND retention floors AND next-open "
                "direction agreement; CANDIDATE_REVIEW state only under eval_v2).]"
            )
            logger.info(f"replace-best decision override: model={model_decision} -> code={decision} ({qualified})")

        return HypothesisFeedback(
            observations=r.get("Observations", ""),
            hypothesis_evaluation=r.get("Feedback for Hypothesis", ""),
            new_hypothesis=r.get("New Hypothesis", ""),
            reason=r.get("Reasoning", ""),
            decision=decision,
        )
