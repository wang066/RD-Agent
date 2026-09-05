"""CoSTEER coder configured for the CB factor scenario.

The generic FactorCoSTEER machinery (knowledge management, evaluators, evolving
strategy) is reused; only the scenario description differs. Execution of the
generated code is handled by CBFactorRunner, not by this coder.
"""

from rdagent.components.coder.factor_coder import FactorCoSTEER


class CBFactorCoSTEER(FactorCoSTEER):
    pass
