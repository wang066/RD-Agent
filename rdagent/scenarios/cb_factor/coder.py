"""CoSTEER coder configured for the CB factor scenario.

The generic FactorCoSTEER machinery (knowledge management, evaluators, evolving
strategy) is reused; only the scenario description differs. Execution of the
generated code is handled by CBFactorRunner, not by this coder.
"""

from rdagent.components.coder.factor_coder import FactorCoSTEER


class CBFactorCoSTEER(FactorCoSTEER):
    def develop(self, exp):
        import os
        from rdagent.scenarios.cb_factor.runner import CBFactorRunner
        from rdagent.scenarios.cb_factor._queue_eval import eval_config_for

        # Coding executes __main__ before the runner phase, including on a cold volume.
        if any((eval_config_for(t.factor_name) or {}).get("output_contract") for t in exp.sub_tasks):
            snapshot = CBFactorRunner(self.scen)._ensure_data_snapshot()
            os.environ["CB_SNAPSHOT_PATH"] = str(snapshot)
        return super().develop(exp)
