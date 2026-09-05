"""CB factor experiment: reuses the generic FactorTask/FactorFBWorkspace machinery."""

from rdagent.components.coder.factor_coder.factor import (
    FactorFBWorkspace,
    FactorTask,
)
from rdagent.core.experiment import Experiment


class CBFactorExperiment(Experiment):
    def __init__(self, sub_tasks: list[FactorTask], hypothesis=None, workspace_template=None) -> None:
        super().__init__(sub_tasks, hypothesis=hypothesis)
        # Qlib prompt templates reference experiment.stdout when rendering
        # last_hypothesis_and_feedback; provide a compatible attribute.
        self.stdout: str = ""

    def prepare_workspace(self) -> None:
        """Create empty FBWorkspaces for each sub-task."""
        from rdagent.components.coder.factor_coder.factor import FactorFBWorkspace

        self.sub_workspace_list = [
            FactorFBWorkspace(target_task=t, raise_exception=False) for t in self.sub_tasks
        ]
