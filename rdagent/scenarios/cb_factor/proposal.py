"""Hypothesis generation for the convertible-bond factor scenario."""

import json

from rdagent.components.proposal import FactorHypothesis2Experiment, FactorHypothesisGen
from rdagent.core.proposal import Hypothesis, Scenario, Trace
from rdagent.log import rdagent_logger as logger
from rdagent.scenarios.cb_factor.experiment import CBFactorExperiment
from rdagent.utils.agent.tpl import T


def _normalize_direction(raw: object) -> int | None:
    """+1/-1 from free-form model output ("+1", "-1", "positive", "负", ...).

    Only unambiguous markers map; anything vague returns None (undeclared),
    which the candidate screen reports as direction_declared=False.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return 1 if float(raw) > 0 else (-1 if float(raw) < 0 else None)
    s = str(raw).strip().lower()
    if s in ("+1", "1", "+", "positive", "正", "正方向", "正向"):
        return 1
    if s in ("-1", "-", "negative", "负", "负方向", "负向"):
        return -1
    return None


class CBFactorHypothesisGen(FactorHypothesisGen):
    def prepare_context(self, trace: Trace) -> tuple[dict, bool]:
        hypothesis_and_feedback = (
            # CB-specific template: our experiment.result is a per-factor metrics
            # DataFrame, not the Qlib metric-indexed series the qlib template assumes.
            T("scenarios.cb_factor.prompts:hypothesis_and_feedback").r(trace=trace)
            if len(trace.hist) > 0
            else "No previous hypothesis and feedback available since it's the first round."
        )
        last_hypothesis_and_feedback = (
            T("scenarios.cb_factor.prompts:last_hypothesis_and_feedback").r(
                experiment=trace.hist[-1][0], feedback=trace.hist[-1][1]
            )
            if len(trace.hist) > 0
            else "No previous hypothesis and feedback available since it's the first round."
        )
        context_dict = {
            "hypothesis_and_feedback": hypothesis_and_feedback,
            "last_hypothesis_and_feedback": last_hypothesis_and_feedback,
            "RAG": (
                "Prefer simple, robust constructions - but screen every idea against the "
                "dead-axis list first; a simple re-parameterization of a dead axis "
                "(momentum/dispersion reskins included) is still dead. Declare the "
                "expected direction of the month-end residual IC explicitly."
                if len(trace.hist) < 10
                else "Now try factors with higher expected IC on genuinely different "
                "economic axes (nonlinear interactions, term-structure, flow-based); "
                "re-rolls of accepted/dead rhythms are quarantined by the engine cap."
            ),
            "hypothesis_output_format": T("scenarios.cb_factor.prompts:factor_hypothesis_output_format").r(),
            "hypothesis_specification": T("scenarios.cb_factor.prompts:factor_hypothesis_specification").r(),
        }
        return context_dict, True

    def convert_response(self, response: str) -> Hypothesis:
        d = json.loads(response)
        return Hypothesis(
            hypothesis=d.get("hypothesis"),
            reason=d.get("reason"),
            concise_reason=d.get("concise_reason"),
            concise_observation=d.get("concise_observation"),
            concise_justification=d.get("concise_justification"),
            concise_knowledge=d.get("concise_knowledge"),
        )


class CBFactorHypothesis2Experiment(FactorHypothesis2Experiment):
    def prepare_context(self, hypothesis: Hypothesis, trace: Trace) -> tuple[dict, bool]:
        scenario = trace.scen.get_scenario_all_desc()
        experiment_output_format = T("scenarios.cb_factor.prompts:factor_experiment_output_format").r()

        if len(trace.hist) == 0:
            hypothesis_and_feedback = "No previous hypothesis and feedback available since it's the first round."
        else:
            hypothesis_and_feedback = T("scenarios.cb_factor.prompts:hypothesis_and_feedback").r(trace=trace)

        return {
            "target_hypothesis": str(hypothesis),
            "scenario": scenario,
            "hypothesis_and_feedback": hypothesis_and_feedback,
            "experiment_output_format": experiment_output_format,
            "target_list": [],
            "RAG": None,
        }, True

    def convert_response(self, response: str, hypothesis: Hypothesis, trace: Trace) -> CBFactorExperiment:
        import json
        import re
        from pathlib import Path

        from rdagent.components.coder.factor_coder.factor import FactorTask
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING

        # strip optional markdown fences before parsing
        response = response.strip()
        response = re.sub(r"^```(?:json)?\s*|\s*```$", "", response, flags=re.S)
        try:
            response_dict = json.loads(response)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response, re.DOTALL)
            response_dict = json.loads(match.group(0)) if match else {}

        # Models return several shapes; normalize them all to a {name: spec} map.
        #   A) direct map:  {"factor_name": {"description":..., "formulation":..., "variables":{...}}}
        #   B) flat spec:   {"factor_spec": {"name":..., "description":...}}
        #   C) nested map:  {"factor_spec": {"factor_name": {...spec...}}}
        #   D) top-level spec: {"description":..., "formulation":...}
        def _is_spec(d: object) -> bool:
            return isinstance(d, dict) and ("description" in d or "formulation" in d)

        if isinstance(response_dict, dict) and len(response_dict) == 1:
            inner = next(iter(response_dict.values()))
            if isinstance(inner, dict):
                if isinstance(inner.get("name"), str) and _is_spec(inner):
                    # B: promote "name" to the outer key
                    response_dict = {inner["name"]: inner}
                elif inner and all(_is_spec(v) for v in inner.values()):
                    # C: unwrap one level
                    response_dict = inner
                # else: already shape A - leave untouched
            elif isinstance(inner, str):
                try:
                    inner_loaded = json.loads(inner)
                    if isinstance(inner_loaded, dict):
                        response_dict = inner_loaded
                except json.JSONDecodeError:
                    pass
        if isinstance(response_dict, dict) and _is_spec(response_dict) and not any(
            _is_spec(v) for v in response_dict.values()
        ):
            # D: top-level object IS the spec itself
            response_dict = {"factor": response_dict}

        tasks = []
        for factor_name, spec in response_dict.items():
            if not isinstance(spec, dict) or not isinstance(factor_name, str):
                continue
            clean_name = re.sub(r"\W+", "_", factor_name).strip("_").lower()[:30]
            if factor_name == "factor":
                # flat spec had no explicit name: derive from the hypothesis text
                clean_name = re.sub(r"\W+", "_", str(hypothesis.hypothesis))[:24].strip("_").lower() or "cb_factor"
            description = spec.get("description") or spec.get("hypothesis") or ""
            formulation = spec.get("formulation") or spec.get("formula") or spec.get("definition") or ""
            variables = spec.get("variables") or spec.get("fields") or {}
            if isinstance(variables, list):
                # framework expects a name->description mapping; accept lists defensively
                variables = {str(v): "" for v in variables}
            if not clean_name or not description:
                continue
            task = FactorTask(
                factor_name=clean_name,
                factor_description=description,
                factor_formulation=formulation,
                variables=variables,
            )
            # batch-2 direction pre-registration: the candidate screen requires
            # the declared sign to match the next-open residual IC, so the
            # model must commit before seeing any evaluation numbers.
            raw_dir = spec.get("expected_direction", spec.get("direction"))
            task.expected_direction = _normalize_direction(raw_dir)
            tasks.append(task)
        # Name-level dedup: drop factors whose name already exists in the
        # warehouse, the accepted trial output, or the rejected quarantine
        # (2026-09-05: quarantined names are blocked so the loop cannot
        # regenerate a rejected clone under the same name).
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING

        taken_dirs = [
            Path(CB_FACTOR_SETTING.factor_warehouse_path),
            Path(CB_FACTOR_SETTING.factor_output_path or CB_FACTOR_SETTING.factor_warehouse_path),
            Path(CB_FACTOR_SETTING.rejected_output_path),
        ]

        def _name_taken(name: str) -> bool:
            return any((d / (name + ".parquet")).exists() for d in taken_dirs)

        unique_tasks = [t for t in tasks if not _name_taken(t.factor_name)]
        if len(unique_tasks) < len(tasks):
            dropped = [t.factor_name for t in tasks if t not in unique_tasks]
            logger.info(f"Duplicate factor names skipped (already in warehouse/rejected): {dropped}")
        exp = CBFactorExperiment(unique_tasks, hypothesis=hypothesis)
        return exp
