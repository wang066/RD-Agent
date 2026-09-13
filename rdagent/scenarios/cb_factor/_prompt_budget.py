"""Prompt input budgets and prompt observability for cb_factor (batch-3).

Every LLM stage gets a fixed INPUT budget (hypothesis 12k / spec 16k /
feedback 8k tokens by default). Optional context parts (older trace rounds,
the semantic factor map, the SOTA baseline table) are trimmed until the
assembled prompt fits; the REQUIRED parts (spec templates, scenario
contract, frozen hypothesis) are never silently dropped - if they alone
exceed the budget we raise instead of sending an over-budget request.

Each call records stage, estimated input tokens, a prompt hash and what was
cut (logger + append-only prompt_metrics.jsonl under the shared cache root)
so batch-4 can measure model-call counts against the era_6b baseline.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

from rdagent.log import rdagent_logger as logger

_METRICS_LOG = "prompt_metrics.jsonl"


def count_tokens(text: str) -> int:
    """Exact-ish token count via the framework's tokenizer, chars/3 fallback."""
    if not text:
        return 0
    try:
        from rdagent.oai.llm_utils import APIBackend

        return int(APIBackend().build_messages_and_calculate_token(
            user_prompt=text, system_prompt=""
        ))
    except Exception:  # noqa: BLE001 - tokenizer must never break prompting
        return max(1, len(text) // 3)


def trim_to_tokens(text: str, budget_tokens: int, keep_head: bool = True) -> tuple[str, int]:
    """Character-approximate trim of ``text`` to ~budget tokens (3 chars/token).

    A zero/negative budget yields a placeholder, never the unchanged text
    (callers rely on trimming always making progress)."""
    if not text:
        return text, 0
    if budget_tokens <= 0:
        return "...[dropped: over budget]", len(text)
    max_chars = budget_tokens * 3
    if len(text) <= max_chars:
        return text, 0
    cut = len(text) - max_chars
    if keep_head:
        return text[:max_chars] + "\n...[trimmed]", cut
    return "...[trimmed]\n" + text[-max_chars:], cut


class PromptBudget:
    """Assemble a prompt from required + optional parts under a token budget.

    ``required`` parts are concatenated in order and never trimmed; optional
    parts are trimmed from the largest first until everything fits. If the
    required parts alone exceed the budget, ``assemble`` raises RuntimeError
    (engineering error: do NOT send an over-budget request).
    """

    def __init__(self, stage: str, budget_tokens: int) -> None:
        self.stage = stage
        self.budget = int(budget_tokens)
        self.cuts: list[str] = []
        self.tokens_in: int | None = None
        self.sha: str | None = None

    def assemble(
        self,
        required: list[tuple[str, str]],
        optional: list[tuple[str, str]],
        reserve_tokens: int = 0,
    ) -> str:
        """Concatenate required + optional parts under ``budget - reserve_tokens``.

        ``reserve_tokens`` is the measured size of the fixed request parts that
        surround the blob (system prompt, template wrapper, retry-suffix
        headroom) — the blob budget must net them out so the FINAL request,
        not just the blob, stays under the stage budget.
        """
        cap = self.budget - int(reserve_tokens)
        for name, text in required:
            req_tokens = sum(count_tokens(t) for _, t in required)
            if req_tokens > cap:
                raise RuntimeError(
                    f"PROMPT_BUDGET[{self.stage}]: required parts alone are ~{req_tokens} "
                    f"tokens > working budget {cap} (stage budget {self.budget} - reserve "
                    f"{reserve_tokens}); refusing to send an over-budget "
                    "request (engineering limit, not a factor verdict)"
                )
        parts: list[tuple[str, str, bool]] = [(n, t, False) for n, t in required]
        parts += [(n, t, True) for n, t in optional]
        total = sum(count_tokens(t) for _, t, _ in parts)
        # trim optional parts largest-first until we fit; every iteration must
        # make progress (a part that cannot shrink char-wise is dropped to a
        # placeholder), and the guard bounds the loop defensively
        guard = 0
        while total > cap and guard < 40:
            guard += 1
            optionals = [(i, p) for i, p in enumerate(parts) if p[2]]
            if not optionals:
                break
            i, (name, text, _opt) = max(optionals, key=lambda ip: len(ip[1][1]))
            if not text:
                break
            over = total - cap
            old_tokens = count_tokens(text)
            trimmed, _ = trim_to_tokens(text, max(0, old_tokens - over))
            if count_tokens(trimmed) >= old_tokens:
                trimmed = f"...[{name} dropped: over budget]"
            new_tokens = count_tokens(trimmed)
            self.cuts.append(
                f"{name}: {old_tokens}->{new_tokens} tokens"
            )
            total += new_tokens - old_tokens
            parts[i] = (name, trimmed, True)
        combined = "\n\n".join(t for _, t, _ in parts)
        self.tokens_in = total
        self.sha = hashlib.sha256(combined.encode("utf-8", errors="ignore")).hexdigest()[:12]
        return combined

    def final_render(
        self,
        required: list[tuple[str, str]],
        optional: list[tuple[str, str]],
        render,
        system_prompt: str = "",
        setting=None,
        retry_reserve_tokens: int = 128,
        extra: dict | None = None,
    ):
        """Assemble the blob, render the FINAL user prompt via ``render(blob)``,
        then measure the true request (final user + system prompts) and, while
        it exceeds the stage budget, re-assemble with a larger reserve and
        re-render (bounded loop).

        2026-09-13 fix: the budget used to cap only the assembled blob, but
        the final template re-embedded some parts (hypothesis, task details,
        RAG, target hypothesis) and added a system prompt — the actual request
        could far exceed the nominal budget. ``render`` must embed the blob
        exactly ONCE. ``retry_reserve_tokens`` keeps headroom for a
        corrective-retry suffix (see verify_final). Records the true token
        count when ``setting`` is given. Returns the final user prompt.
        """
        fixed = count_tokens(system_prompt)
        reserve = retry_reserve_tokens
        final = ""
        for _ in range(6):
            blob = self.assemble(required, optional, reserve_tokens=fixed + reserve)
            final = render(blob)
            total = count_tokens(final) + fixed
            if total <= self.budget:
                break
            over = total - self.budget
            self.cuts.append(
                f"final-prompt overflow: ~{total}>{self.budget}; re-assembling with +{over + 64} reserve"
            )
            reserve += over + 64
        self.tokens_in = count_tokens(final) + fixed
        self.sha = hashlib.sha256(
            (final + "\x00" + system_prompt).encode("utf-8", errors="ignore")
        ).hexdigest()[:12]
        if self.tokens_in > self.budget:
            raise RuntimeError(
                f"PROMPT_BUDGET[{self.stage}]: final request ~{self.tokens_in} tokens > "
                f"budget {self.budget} even after trimming optional parts and 6 re-assembly "
                "passes; refusing to send an over-budget request (engineering limit, not "
                "a factor verdict)"
            )
        if setting is not None:
            self.record(setting, extra=extra)
        return final

    def verify_final(
        self,
        user_prompt: str,
        system_prompt: str = "",
        setting=None,
        retry: int = 1,
        extra: dict | None = None,
    ) -> None:
        """Re-measure an already-built request against the stage budget.

        Used for corrective-retry prompts (the original user prompt plus an
        appended error suffix): the retry must also stay under the cap and the
        recorded token count must reflect the request ACTUALLY sent, not the
        pre-retry blob (2026-09-13 fix: the retry used to re-record the stale
        blob count with a retry flag). Raises on overflow instead of sending.
        """
        total = count_tokens(user_prompt) + count_tokens(system_prompt)
        self.tokens_in = total
        self.sha = hashlib.sha256(
            (user_prompt + "\x00" + system_prompt).encode("utf-8", errors="ignore")
        ).hexdigest()[:12]
        if total > self.budget:
            raise RuntimeError(
                f"PROMPT_BUDGET[{self.stage}]: request ~{total} tokens > budget {self.budget}; "
                "refusing to send an over-budget request (engineering limit, not a factor verdict)"
            )
        if setting is not None:
            self.record(setting, retry=retry, extra=extra)

    def record(self, setting, extra: dict | None = None, retry: int = 0) -> None:
        """Logger + shared append-only metrics line (no-op without a shared root)."""
        msg = (
            f"PROMPT[{self.stage}] tokens_in~{self.tokens_in} budget={self.budget} "
            f"sha={self.sha} retry={retry} cuts={self.cuts or 'none'}"
        )
        (logger.warning if self.cuts else logger.info)(msg)
        root = getattr(setting, "shared_cache_root", None)
        if not root:
            return
        try:
            rec = {
                "ts": round(time.time(), 3),
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "stage": self.stage,
                "tokens_in": self.tokens_in,
                "budget": self.budget,
                "sha": self.sha,
                "retry": retry,
                "cuts": self.cuts,
            }
            rec.update(extra or {})
            path = Path(root) / _METRICS_LOG
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass  # metrics must never break the mining loop
