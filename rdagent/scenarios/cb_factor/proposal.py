"""Hypothesis generation for the convertible-bond factor scenario."""

import json
from types import SimpleNamespace

from rdagent.components.proposal import FactorHypothesis2Experiment, FactorHypothesisGen
from rdagent.core.proposal import Hypothesis, Scenario, Trace
from rdagent.log import rdagent_logger as logger
from rdagent.oai.llm_utils import APIBackend
from rdagent.scenarios.cb_factor.experiment import CBFactorExperiment
from rdagent.utils.agent.tpl import T
from rdagent.utils.workflow import wait_retry

from rdagent.scenarios.cb_factor._prompt_budget import PromptBudget


def _raise_outage_as_empty(e: RuntimeError, stage: str) -> None:
    """Translate an exhausted-LLM-retries outage into FactorEmptyError.

    2026-09-13 root cause of the silent loop deaths (loop_exits rc=1): the
    AgentRouter deepseek channel intermittently fails long enough to exhaust
    the backend's 10 retries; the RuntimeError then propagated out of gen()
    and killed the WHOLE loop process (trace reset to Loop 0 + 300s cold
    restart). FactorEmptyError is in CBFactorRDLoop.skip_loop_error, so the
    framework degrades an upstream outage to a SKIPPED round (feedback step
    -> next round) instead of a process death. Real code bugs still raise.
    """
    from rdagent.core.exception import FactorEmptyError

    if "Failed to create chat completion" in str(e) or "missing 'final_decision'" in str(e):
        raise FactorEmptyError(
            f"LLM upstream unavailable at {stage} (retries exhausted); "
            f"skipping this round: {e}"
        ) from e
    raise e


class QueueExhaustedError(Exception):
    """Terminal: queue mode has no unconsumed registered seed left.

    Deliberately NOT a FactorEmptyError subclass: FactorEmptyError sits in
    CBFactorRDLoop.skip_loop_error, so an exhausted queue would otherwise
    spin the loop (serve-nothing -> feedback -> serve-nothing) until an
    escaping variant kills the process (observed 2026-09-22 & 09-25:
    exhausted terms/defensive queue crash-looped rc=1 every ~5.5 min with
    zero output). loop.py catches this type in main() and parks the worker
    (zero CPU, zero LLM calls) until new seeds are registered and the
    container is restarted.
    """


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


def _trimmed_history(trace: Trace, keep_full: int, condensed_rounds: int) -> str:
    """Render hypothesis_and_feedback with only the last ``keep_full`` full
    rounds; older rounds become one condensed line each (batch-3: the legacy
    template rendered the WHOLE trace every round)."""
    hist = list(trace.hist)
    if len(hist) <= keep_full:
        return T("scenarios.cb_factor.prompts:hypothesis_and_feedback").r(trace=trace)
    full_part = T("scenarios.cb_factor.prompts:hypothesis_and_feedback").r(
        trace=SimpleNamespace(hist=hist[-keep_full:])
    )
    lines = [
        f"(Older trials condensed - full detail kept only for the last {keep_full} rounds:",
    ]
    for exp, fb in hist[-(keep_full + condensed_rounds):-keep_full]:
        h = " ".join(str(getattr(exp, "hypothesis", "")).split())[:160]
        ev = str(
            getattr(fb, "hypothesis_evaluation", "")
            or getattr(fb, "observations", "")
        ).replace("\n", " ")
        lines.append(f"- {h} :: {ev[:120]})")
    return "\n".join(lines) + "\n\n" + full_part


class CBFactorHypothesisGen(FactorHypothesisGen):
    def prepare_context(self, trace: Trace) -> tuple[dict, bool]:
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as s

        # prompt_v2: return RAW parts — budgeting happens in gen() where the
        # real system prompt exists and can be measured (2026-09-13: the blob
        # used to be assembled here against a guessed system reserve, and the
        # template then re-embedded last-round/RAG parts on top of it)
        hypothesis_and_feedback = (
            _trimmed_history(trace, s.trace_full_rounds, s.trace_condensed_rounds)
            if getattr(s, "prompt_v2", False)
            else (
                # CB-specific template: our experiment.result is a per-factor metrics
                # DataFrame, not the Qlib metric-indexed series the qlib template assumes.
                T("scenarios.cb_factor.prompts:hypothesis_and_feedback").r(trace=trace)
                if len(trace.hist) > 0
                else "No previous hypothesis and feedback available since it's the first round."
            )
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

    def _seeded_hypothesis(self, trace: Trace, queue: str) -> Hypothesis:
        """Pre-registered queue mode (2026-09-20): the hypothesis comes from
        the frozen seed table (S0 four-element gate embedded per seed); the
        LLM only translates the seed into factor code downstream. Seed
        consumption is tracked by name-level landing checks - a seed whose
        factor_name already exists (warehouse/trial/rejected) is consumed, so
        the queue drains naturally and re-runs stay idempotent."""
        from pathlib import Path

        from rdagent.core.exception import FactorEmptyError
        from rdagent.scenarios.cb_factor._queue_eval import load_seeds

        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as s

        seeds = [
            x for x in load_seeds()
            if x.get("queue") == queue and x.get("status") == "registered"
        ]
        if not seeds:
            raise QueueExhaustedError(f"queue '{queue}' has no registered seeds")
        taken_dirs = [
            Path(s.factor_warehouse_path),
            Path(s.factor_output_path or s.factor_warehouse_path),
            Path(s.rejected_output_path),
        ]
        for seed in seeds:
            name = seed["factor_name"]
            if any((d / (name + ".parquet")).exists() for d in taken_dirs):
                continue
            s0 = seed["s0"]
            hyp = (
                f"[QUEUE_SEED:{seed['seed_id']}] {seed['hypothesis']}\n"
                f"S0-1 counterparty: {s0['counterparty']}\n"
                f"S0-2 mechanism: {s0['mechanism']}\n"
                f"S0-3 falsifiable predictions: {'; '.join(s0['predictions'])}\n"
                f"S0-4 field as-of: {s0['fields_asof']}\n"
                f"construction spec: {seed['construction']}\n"
                f"citation: {seed['citation']}"
            )
            logger.info(f"queue '{queue}' serving seed {seed['seed_id']} -> {name}")
            return Hypothesis(
                hypothesis=hyp,
                reason=seed["construction"],
                concise_reason=seed["hypothesis"],
                concise_observation=seed["hypothesis"],
                concise_justification=s0["mechanism"],
                concise_knowledge=seed["citation"],
            )
        raise QueueExhaustedError(
            f"queue '{queue}' exhausted: every registered seed already landed"
        )

    @staticmethod
    def _s0_gate_freegen(d: dict) -> None:
        """Free-generation sideline S0 gate: the reply must carry a complete
        's0' object {counterparty, mechanism, predictions>=2, fields_asof};
        incomplete replies are DROPPED (logged) - the smoke G1 audit reads
        these drops. Framework §3/§5."""
        from rdagent.core.exception import FactorEmptyError

        s0 = d.get("s0")
        ok = (
            isinstance(s0, dict)
            and all(s0.get(k) for k in ("counterparty", "mechanism", "fields_asof"))
            and isinstance(s0.get("predictions"), list)
            and len(s0["predictions"]) >= 2
        )
        if not ok:
            logger.info(
                "FREEGEN_S0_REJECT (dropped, incomplete four-element s0): "
                + str(d.get("hypothesis"))[:160]
            )
            raise FactorEmptyError(
                "freegen hypothesis dropped by the S0 gate "
                "(missing/incomplete s0: counterparty/mechanism/predictions>=2/fields_asof)"
            )

    def gen(self, trace: Trace, plan=None) -> Hypothesis:
        """batch-3 + 2026-09-13: budget measures the FINAL request (system +
        rendered user prompt, blob embedded exactly once via the _v2 template),
        with one corrective JSON retry whose prompt is re-measured."""
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as s

        _queue = str(getattr(s, "queue", "legacy"))
        if _queue != "legacy" and not getattr(s, "freegen_enabled", False):
            return self._seeded_hypothesis(trace, _queue)
        if not getattr(s, "prompt_v2", False):
            if _queue != "legacy":
                # never bypass the v2 path in queue mode: the base gen() uses
                # its own convert_response and would skip the S0 gate
                logger.warning(
                    "queue mode with freegen requires prompt_v2; forcing the v2 "
                    "path so the S0 gate is not bypassed"
                )
            else:
                return super().gen(trace, plan)
        context_dict, json_flag = self.prepare_context(trace)
        system_prompt = T("components.proposal.prompts:hypothesis_gen.system_prompt").r(
            targets=self.targets,
            scenario=self.scen.get_scenario_all_desc(filtered_tag=self.targets),
            hypothesis_output_format=context_dict["hypothesis_output_format"],
            hypothesis_specification=context_dict["hypothesis_specification"],
            user_instruction=(plan.get("user_instruction", None) if plan is not None else None),
        )
        budget = PromptBudget("hypothesis", s.hypothesis_input_tokens)
        user_prompt = budget.final_render(
            required=[("RAG", context_dict["RAG"])],
            optional=[
                ("hypothesis_and_feedback", context_dict["hypothesis_and_feedback"]),
                ("last_hypothesis_and_feedback", context_dict["last_hypothesis_and_feedback"]),
            ],
            render=lambda blob: T("scenarios.cb_factor.prompts:factor_hypothesis_user_v2").r(
                assembled=blob
            ),
            system_prompt=system_prompt,
            setting=s,
        )
        try:
            resp = APIBackend().build_messages_and_create_chat_completion(
                user_prompt, system_prompt, json_mode=json_flag, json_target_type=dict[str, str | dict]
            )
        except RuntimeError as e:
            _raise_outage_as_empty(e, "hypothesis")
        try:
            return self.convert_response(resp)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"hypothesis JSON parse failed ({e}); one corrective retry")
            retry_prompt = user_prompt + (
                f"\n\nYour previous reply was NOT valid JSON ({e}). Respond again with "
                "EXACTLY the JSON keys specified, no markdown fences, no commentary."
            )
            budget.verify_final(retry_prompt, system_prompt, s, retry=1)
            try:
                resp2 = APIBackend().build_messages_and_create_chat_completion(
                    retry_prompt, system_prompt, json_mode=True, json_target_type=dict[str, str | dict]
                )
            except RuntimeError as e:
                _raise_outage_as_empty(e, "hypothesis-retry")
            return self.convert_response(resp2)

    def convert_response(self, response: str) -> Hypothesis:
        d = json.loads(response)
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as s

        if str(getattr(s, "queue", "legacy")) != "legacy":
            # free-generation sideline: enforce the S0 four-element gate on the
            # raw dict (seeded hypotheses carry their S0 in the hypothesis text)
            self._s0_gate_freegen(d)
            s0 = d.get("s0") or {}
            d["reason"] = str(d.get("reason") or "") + (
                f" | S0: counterparty={s0.get('counterparty')}; "
                f"mechanism={s0.get('mechanism')}; "
                f"predictions={s0.get('predictions')}; asof={s0.get('fields_asof')}"
            )
        return Hypothesis(
            hypothesis=d.get("hypothesis"),
            reason=d.get("reason"),
            concise_reason=d.get("concise_reason"),
            concise_observation=d.get("concise_observation"),
            concise_justification=d.get("concise_justification"),
            concise_knowledge=d.get("concise_knowledge"),
        )


class CBFactorHypothesis2Experiment(FactorHypothesis2Experiment):
    @wait_retry(retry_n=5)
    def convert(self, hypothesis: Hypothesis, trace: Trace) -> CBFactorExperiment:
        """Override of the base LLM call (2026-09-13): under prompt_v2 the
        budget measures the FINAL request — the frozen hypothesis is the first
        REQUIRED part of the blob and the _v2 template embeds the blob exactly
        once (the base template re-rendered target_hypothesis separately,
        duplicating it and letting the real request exceed the nominal
        budget). The legacy path keeps the base rendering unchanged."""
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as s

        from rdagent.scenarios.cb_factor._queue_eval import frozen_event_spec
        if frozen_event_spec(str(hypothesis), s.queue) is not None:
            return self.convert_response("{}", hypothesis, trace)

        context, json_flag = self.prepare_context(hypothesis, trace)
        system_prompt = T("components.proposal.prompts:hypothesis2experiment.system_prompt").r(
            targets=self.targets,
            scenario=trace.scen.get_scenario_all_desc(filtered_tag=self.targets),
            experiment_output_format=context["experiment_output_format"],
        )
        if getattr(s, "prompt_v2", False):
            budget = PromptBudget("spec", s.spec_input_tokens)
            user_prompt = budget.final_render(
                required=[("target_hypothesis", str(hypothesis))],
                optional=[("hypothesis_and_feedback", context["hypothesis_and_feedback"])],
                render=lambda blob: T("scenarios.cb_factor.prompts:factor_spec_user_v2").r(
                    targets=self.targets, assembled=blob
                ),
                system_prompt=system_prompt,
                setting=s,
            )
        else:
            user_prompt = T("components.proposal.prompts:hypothesis2experiment.user_prompt").r(
                targets=self.targets,
                target_hypothesis=context["target_hypothesis"],
                hypothesis_and_feedback=(
                    context["hypothesis_and_feedback"] if "hypothesis_and_feedback" in context else ""
                ),
                last_hypothesis_and_feedback=(
                    context["last_hypothesis_and_feedback"] if "last_hypothesis_and_feedback" in context else ""
                ),
                sota_hypothesis_and_feedback=(
                    context["sota_hypothesis_and_feedback"] if "sota_hypothesis_and_feedback" in context else ""
                ),
                target_list=context["target_list"],
                RAG=context["RAG"],
            )
        try:
            resp = APIBackend().build_messages_and_create_chat_completion(
                user_prompt,
                system_prompt,
                json_mode=json_flag,
                json_target_type=dict[str, dict[str, str | dict]],
            )
        except RuntimeError as e:
            _raise_outage_as_empty(e, "spec")
        return self.convert_response(resp, hypothesis, trace)

    def prepare_context(self, hypothesis: Hypothesis, trace: Trace) -> tuple[dict, bool]:
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as s

        scenario = trace.scen.get_scenario_all_desc()
        experiment_output_format = T("scenarios.cb_factor.prompts:factor_experiment_output_format").r()

        if len(trace.hist) == 0:
            hypothesis_and_feedback = "No previous hypothesis and feedback available since it's the first round."
        elif getattr(s, "prompt_v2", False):
            hypothesis_and_feedback = _trimmed_history(
                trace, s.trace_full_rounds, s.trace_condensed_rounds
            )
        else:
            hypothesis_and_feedback = T("scenarios.cb_factor.prompts:hypothesis_and_feedback").r(trace=trace)

        # prompt_v2: budgeting moved into convert() (the real system prompt is
        # measured there); this returns the RAW trimmed history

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

        from rdagent.scenarios.cb_factor._queue_eval import frozen_event_spec
        frozen = frozen_event_spec(str(hypothesis), CB_FACTOR_SETTING.queue)
        if frozen is not None:
            response = json.dumps({frozen["factor_name"]: frozen})

        # strip optional markdown fences before parsing
        response = response.strip()
        response = re.sub(r"^```(?:json)?\s*|\s*```$", "", response, flags=re.S)
        try:
            response_dict = json.loads(response)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response, re.DOTALL)
            response_dict = json.loads(match.group(0)) if match else {}
        # 2026-09-13: a spec reply with no JSON object used to become an EMPTY
        # experiment that silently passed through convert (wait_retry only
        # retries on exceptions) and produced an empty round — raise instead
        # so the decorator retries
        if not isinstance(response_dict, dict) or not response_dict:
            raise ValueError(
                "spec response contained no JSON object; refusing to build an "
                f"empty experiment (response head: {response[:200]!r})"
            )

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
            # batch-2 direction pre-registration: the candidate screen requires
            # the declared sign to match the next-open residual IC, so the
            # model must commit before seeing any evaluation numbers. Passed
            # via the constructor (2026-09-13) so get_task_information()
            # surfaces the frozen commitment to the coder and the feedback
            # loop instead of hiding it on a dynamic attribute.
            raw_dir = spec.get("expected_direction", spec.get("direction"))
            task = FactorTask(
                factor_name=clean_name,
                factor_description=description,
                factor_formulation=formulation,
                variables=variables,
                expected_direction=_normalize_direction(raw_dir),
            )
            tasks.append(task)
        if not tasks:
            # every parse path yielded zero usable specs — same treatment as
            # no-JSON: retry instead of an empty experiment
            raise ValueError(
                "spec response parsed to zero factor specs (unusable shape); "
                f"response head: {response[:200]!r}"
            )
        # queue mode (2026-09-20): force the seed's factor_name onto the task
        # so the name-level landing check doubles as seed consumption
        # accounting (a landed seed is never re-served by _seeded_hypothesis)
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as _qs

        if str(getattr(_qs, "queue", "legacy")) != "legacy":
            import re as _re0

            m = _re0.search(r"\[QUEUE_SEED:([A-Z]+-\d+)\]", str(hypothesis))
            if m:
                from rdagent.scenarios.cb_factor._queue_eval import load_seeds as _ls

                seed_names = {x["seed_id"]: x["factor_name"] for x in _ls()}
                forced = seed_names.get(m.group(1))
                if forced:
                    for t in tasks:
                        t.factor_name = forced
                    logger.info(f"queue seed {m.group(1)} forces factor_name={forced}")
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
        # batch-3: one factor per round keeps the loop's feedback attributable
        # to a single hypothesis (0 = legacy model-provided list)
        from rdagent.scenarios.cb_factor.conf import CB_FACTOR_SETTING as s

        cap = int(getattr(s, "max_factors_per_round", 0) or 0)
        if cap > 0 and len(unique_tasks) > cap:
            dropped = [t.factor_name for t in unique_tasks[cap:]]
            logger.info(f"max_factors_per_round={cap}: kept {unique_tasks[0].factor_name}, dropped {dropped}")
            unique_tasks = unique_tasks[:cap]
        exp = CBFactorExperiment(unique_tasks, hypothesis=hypothesis)
        return exp
