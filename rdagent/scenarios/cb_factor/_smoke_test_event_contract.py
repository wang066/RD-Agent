"""Offline regression: an altered event factor must never reach return evaluation."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

root = Path(__file__).resolve().parents[3]
myak = Path('/app/myAKShare') if Path('/app/myAKShare').exists() else root.parent / 'myAKShare'
sys.path.insert(0, str(myak))
from research_layer.factor_evaluation import terms_eval as te

spec = importlib.util.spec_from_file_location('queue_eval', Path(__file__).with_name('_queue_eval.py'))
qe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qe)

df = pd.DataFrame({
    'ts_code': ['A'] * 4 + ['B'] * 4,
    'trade_date': [20200102, 20200103, 20200106, 20200107] * 2,
    'fr_notice_open': [0, 1, 1, 0, 1, 1, 0, 1],
    'close': [100.] * 8, 'conv_value': [90.] * 8,
})
cfg = {'flag': 'notice', 'direction': '-', 'output_contract': 'event_indicator_v1'}
good = df.assign(factor_value=[0., 1., 0., 0., 0., 0., 0., 1.]).pivot(
    index='trade_date', columns='ts_code', values='factor_value')
bad = good * .3
with patch.object(qe, 'eval_config_for', return_value=cfg), \
     patch.object(qe, '_snapshot', return_value=df), \
     patch.object(qe, '_import_evaluators', return_value=(None, te)):
    with patch.object(te, 'evaluate_terms_event', side_effect=AssertionError('DRIFT REACHED RETURN EVALUATION')):
        rep = qe.evaluate('terms', str(myak), 'probe', bad)
        assert rep['event_contract.status'] == 'SPEC_MISMATCH', rep
        for wrong in [good * 0, good.shift(1), good.drop(index=20200103),
                      pd.concat([good, good.iloc[:1]]), good.assign(C=0)]:
            rep = qe.evaluate('terms', str(myak), 'probe', wrong)
            assert rep['event_contract.status'] == 'SPEC_MISMATCH', rep
    with patch.object(te, 'evaluate_terms_event', return_value={'promoted_diag': False}) as evaluation:
        rep = qe.evaluate('terms', str(myak), 'probe', good)
        assert rep['event_contract.status'] == 'PASS', rep
        assert len(evaluation.call_args.kwargs['events_override']) == 2
        assert evaluation.call_count == 1
print('event contract regression OK (drift blocked before returns)')

seed = {'seed_id': 'TERM-5', 'queue': 'terms', 'status': 'registered',
        'factor_name': 'probe', 'construction': 'Frozen 0/1 event day.', 'eval_config': cfg}
with patch.object(qe, 'load_seeds', return_value=[seed]):
    frozen = qe.frozen_event_spec('[QUEUE_SEED:TERM-5]', 'terms')
    assert set(frozen['variables']) == {'trade_date', 'ts_code', 'fr_notice_open'}
    assert frozen['expected_direction'] == '-'
    assert qe.frozen_event_spec('[QUEUE_SEED:TERM-5]', 'legacy') is None
revise = df.assign(revise_days_since=[None, 0, 1, 2] * 2, revise_count=[2] * 4 + [1] * 4)
rev_cfg = {'flag': 'revise', 'first_count': 1, 'output_contract': 'event_indicator_v1'}
rev_good = good * 0
rev_good.loc[20200103, 'B'] = 1
assert te.validate_event_indicator(revise, rev_good, rev_cfg)['status'] == 'PASS'
rev_bad = rev_good.copy(); rev_bad.loc[20200103, 'A'] = 1
assert te.validate_event_indicator(revise, rev_bad, rev_cfg)['status'] == 'SPEC_MISMATCH'

filter_df = df.assign(stk_eps=[1., 1., 1., None, -1., 1., 0., 1.],
                      stk_ocfps=[-1., 0., 1., -1., -1., -1., -1., float('inf')])
filter_cfg = {'kind': 'defensive_xse', 'snapshot_only': True,
              'output_contract': 'profit_cash_filter_v1', 'direction': '+',
              'start_date': 20180102, 'end_date': 20260130}
filter_good = good.copy()
filter_good.loc[:, 'A'] = [0., 1., 1., 1.]
filter_good.loc[:, 'B'] = [1., 0., 1., 1.]
with patch.object(qe, 'eval_config_for', return_value=filter_cfg), \
     patch.object(qe, '_snapshot', return_value=filter_df), \
     patch.object(qe, 'evaluate_defensive_xse', side_effect=AssertionError('DRIFT REACHED RETURNS')):
    for wrong in [filter_good * -1, filter_good * 0, filter_good.drop(index=20200103)]:
        rep = qe.evaluate('defensive_xse', str(myak), 'filter_probe', wrong)
        assert rep['status'] == 'DATA_INVALID' and not rep['accepted'], rep
    rep = qe.evaluate('defensive_xse', str(myak), 'filter_probe', filter_good)
    assert rep['matrix_contract.status'] == 'PASS' and rep['generic_ic'] == 'NOT_RUN'
    assert rep['queue_error'] == 'DEDUP_INSUFFICIENT_MONTHS'
    with patch.object(qe, '_snapshot', return_value=filter_df.assign(trade_date=20260904)):
        try:
            qe.evaluate('defensive_xse', str(myak), 'filter_probe', filter_good)
        except ValueError:
            pass
        else:
            raise AssertionError('quarantined snapshot was not rejected')
print('snapshot filter regression OK (exact binary contract and date ceiling)')

if '--integration' in sys.argv:
    sys.path.insert(0, str(root))
    from rdagent.scenarios.cb_factor import proposal as prop, _queue_eval as live_qe
    from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as setting
    from rdagent.scenarios.cb_factor.runner import CBFactorRunner
    from rdagent.scenarios.cb_factor.coder import CBFactorCoSTEER
    from rdagent.components.coder.factor_coder import FactorCoSTEER

    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(live_qe, 'load_seeds', return_value=[seed]), \
         patch.object(live_qe, '_snapshot', return_value=df), \
         patch.multiple(setting, queue='terms', factor_warehouse_path=tmp,
                        factor_output_path=tmp, rejected_output_path=tmp):
        converter = prop.CBFactorHypothesis2Experiment.__new__(prop.CBFactorHypothesis2Experiment)
        with patch.object(prop, 'APIBackend', side_effect=AssertionError('frozen spec called LLM')):
            exp = converter.convert('[QUEUE_SEED:TERM-5]', SimpleNamespace())
        task = exp.sub_tasks[0]
        assert task.factor_name == 'probe' and task.expected_direction == -1
        assert set(task.variables) == set(frozen['variables'])
        assert task.factor_formulation == frozen['formulation']
        override = converter.convert_response('{"wrong": {"description":"weighted premium", "formula":"61-day", "variables":{}}}',
                                              '[QUEUE_SEED:TERM-5]', SimpleNamespace())
        assert override.sub_tasks[0].factor_formulation == task.factor_formulation
        runner = CBFactorRunner.__new__(CBFactorRunner)
        runner.setting = SimpleNamespace(eval_v2=False, queue='terms', myakshare_path=str(myak), rejected_output_path=tmp)
        result = runner._evaluate_factor('probe', bad.rename_axis('trade_date').reset_index().melt(
            id_vars='trade_date', var_name='ts_code', value_name='factor_value'))
        assert result['status'] == 'DATA_INVALID' and not result['accepted']
        assert Path(tmp, 'probe.contract.json').exists()
        coder = CBFactorCoSTEER.__new__(CBFactorCoSTEER); coder.scen = None
        order = []
        with patch.object(CBFactorRunner, '_ensure_data_snapshot', side_effect=lambda: order.append('snapshot') or Path(tmp, 'snapshot.parquet')), \
             patch.object(FactorCoSTEER, 'develop', side_effect=lambda value: order.append('coding') or value):
            coder.develop(exp)
        assert order == ['snapshot', 'coding']
    print('event integration OK (frozen spec, runner gate, cold coding order; zero LLM)')

    filter_seed = {**seed, 'seed_id': 'DEF-15', 'queue': 'defensive_xse',
                   'factor_name': 'filter_probe', 'eval_config': filter_cfg}
    with tempfile.TemporaryDirectory() as tmp, \
         patch.object(live_qe, 'load_seeds', return_value=[filter_seed]), \
         patch.object(live_qe, '_snapshot', return_value=filter_df), \
         patch.object(live_qe, 'evaluate_defensive_xse', side_effect=AssertionError('DRIFT REACHED RETURNS')), \
         patch.object(CBFactorRunner, '_run_heavy', side_effect=AssertionError('FILTER REACHED GENERIC IC')), \
         patch.multiple(setting, queue='defensive_xse', factor_warehouse_path=tmp,
                        factor_output_path=tmp, rejected_output_path=tmp):
        with patch.object(prop, 'APIBackend', side_effect=AssertionError('frozen spec called LLM')):
            exp = converter.convert('[QUEUE_SEED:DEF-15]', SimpleNamespace())
        assert exp.sub_tasks[0].factor_name == 'filter_probe'
        assert set(exp.sub_tasks[0].variables) == {'trade_date', 'ts_code', 'stk_eps', 'stk_ocfps'}
        runner.setting = SimpleNamespace(eval_v2=True, queue='defensive_xse', myakshare_path=str(myak),
                                         rejected_output_path=tmp, start_date=20180102, end_date=20260130)
        for mat, expected in [(filter_good * 0, 'DATA_INVALID'), (filter_good, 'DIAGNOSTIC_ONLY')]:
            vals = mat.rename_axis('trade_date').reset_index().melt(
                id_vars='trade_date', var_name='ts_code', value_name='factor_value')
            result = runner._evaluate_factor('filter_probe', vals)
            assert result['status'] == expected and not result['accepted'], result
        assert result['queue_error'] == 'DEDUP_INSUFFICIENT_MONTHS'
        assert Path(tmp, 'filter_probe.metrics.json').exists()
    print('snapshot filter integration OK (frozen spec, runner isolation; zero LLM)')
