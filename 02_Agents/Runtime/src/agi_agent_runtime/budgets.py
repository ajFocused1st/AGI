"""Runtime budget accounting for routed model and tool attempts."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import math

from agi_contracts import ModelRequest, ModelResponse, ModelUsage

from .routing import BudgetPolicy, RoutingPolicy

# Conservative host-side approximation (~4 characters per token for English and JSON).
CHARS_PER_TOKEN = 4
# Chat-template tokens a provider adds around each message (role markers, separators).
MESSAGE_OVERHEAD_TOKENS = 8
# A call is not worth making with less room than this left for the reply.
MIN_OUTPUT_TOKENS = 512
# Below this much of the run's reply budget, even a required call cannot answer.
MIN_BUDGET_REPLY_TOKENS = 128
# Optional extra calls (re-asks, critique, follow-up rounds) need room for a full reply.
OPTIONAL_CALL_REPLY_TOKENS = 400
# An optional call resends the evidence, so it needs input room for a prompt this much
# larger than the last one.
OPTIONAL_CALL_PROMPT_MARGIN = 1.15


def _estimate_text_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_prompt_tokens(request: ModelRequest) -> int:
    """Approximate prompt tokens from message text, before any provider call."""

    return sum(_estimate_text_tokens(message.content) for message in request.messages)


class BudgetExceeded(RuntimeError):
    """Raised when a routed run would exceed a host-owned budget."""


@dataclass
class BudgetEvent:
    kind: str
    phase: str
    accepted: bool
    reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "kind": self.kind,
            "phase": self.phase,
            "accepted": self.accepted,
            "reason": self.reason,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }
        if self.estimated:
            payload["estimated"] = True
        return payload


@dataclass
class BudgetLedger:
    policy: RoutingPolicy
    model_attempts: int = 0
    tool_attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    events: list[BudgetEvent] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "tier": self.policy.tier.value,
            "model_attempts": self.model_attempts,
            "tool_attempts": self.tool_attempts,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "events": [event.as_dict() for event in self.events],
        }


class BudgetGovernor:
    """Counts every attempted call and rejects work before a hard limit is crossed."""

    def __init__(self, policy: RoutingPolicy, *, context_tokens: int | None = None) -> None:
        self.policy = policy
        self.ledger = BudgetLedger(policy=policy)
        # The provider's context window (prompt + reply) when the host knows it. A call
        # that would not fit is never sent: Ollama silently cuts an oversized prompt.
        self.context_tokens = context_tokens
        self._started_clock = perf_counter()
        # How far the character estimate undercounts the provider's real prompt tokens
        # (chat template, tokenizer), learnt from each call's reported usage.
        self._prompt_scale = 1.0
        self.last_prompt_tokens = 0

    def reserve_model_request(self, phase: str, request: ModelRequest) -> ModelRequest:
        """Reserve a call and return the request to send, fitted to the context window and
        to the run's remaining reply budget."""

        fitted = self.fit_output_budget(phase, self.fit_context(phase, request))
        self.reserve_model_call(phase, fitted)
        return fitted

    def output_tokens_left(self) -> int:
        return self.policy.budget.max_output_tokens - self.ledger.output_tokens

    def input_tokens_left(self) -> int | None:
        limit = self.policy.budget.max_input_tokens
        return None if limit is None else limit - self.ledger.input_tokens

    def room_for_optional_call(self) -> bool:
        """True if the budgets left can hold another call as large as the last one."""

        if self.output_tokens_left() < OPTIONAL_CALL_REPLY_TOKENS:
            return False
        left = self.input_tokens_left()
        return left is None or left >= self.last_prompt_tokens * OPTIONAL_CALL_PROMPT_MARGIN

    def projected_prompt_tokens(self, request: ModelRequest) -> int:
        """The character estimate scaled by how much it has undercounted on this run."""

        estimate = estimate_prompt_tokens(request) + MESSAGE_OVERHEAD_TOKENS * len(request.messages)
        return math.ceil(estimate * self._prompt_scale)

    def fit_output_budget(self, phase: str, request: ModelRequest) -> ModelRequest:
        """Lower max_tokens to the reply budget left, so no call can overrun the run's limit.

        A reply cut off at that limit is handled like any unreadable reply; overrunning the
        budget after the call would instead stop the whole run.
        """

        left = self.output_tokens_left()
        if left >= request.max_tokens:
            return request
        if left < MIN_BUDGET_REPLY_TOKENS:
            reason = f"output token budget nearly spent: {max(left, 0)} tokens left for a reply"
            self.ledger.events.append(BudgetEvent("output_budget", phase, False, reason))
            raise BudgetExceeded(reason)
        self.ledger.events.append(
            BudgetEvent(
                "output_budget",
                phase,
                True,
                f"max_tokens lowered {request.max_tokens} -> {left} to the run's remaining reply budget",
            )
        )
        return request.model_copy(update={"max_tokens": left})

    def fit_context(self, phase: str, request: ModelRequest) -> ModelRequest:
        """Lower max_tokens so prompt + reply fit the window; reject a prompt that cannot fit."""

        if self.context_tokens is None:
            return request
        prompt = estimate_prompt_tokens(request) + MESSAGE_OVERHEAD_TOKENS * len(request.messages)
        room = self.context_tokens - prompt
        if room >= request.max_tokens:
            return request
        if room < MIN_OUTPUT_TOKENS:
            reason = (
                f"context window exceeded: estimated prompt {prompt} tokens leaves {max(room, 0)} "
                f"for the reply (< {MIN_OUTPUT_TOKENS}) in a {self.context_tokens}-token window"
            )
            self.ledger.events.append(
                BudgetEvent("context_window", phase, False, reason, input_tokens=prompt, estimated=True)
            )
            raise BudgetExceeded(reason)
        reason = (
            f"max_tokens lowered {request.max_tokens} -> {room} so the estimated prompt "
            f"({prompt}) and reply fit the {self.context_tokens}-token window"
        )
        self.ledger.events.append(
            BudgetEvent("context_window", phase, True, reason, input_tokens=prompt, estimated=True)
        )
        return request.model_copy(update={"max_tokens": room})

    def reserve_model_call(self, phase: str, request: ModelRequest | None = None) -> None:
        """Reject a call before it is made if it would exceed the call or input-token budget."""

        self._raise_if_time_exceeded(phase)
        next_count = self.ledger.model_attempts + 1
        if next_count > self.policy.budget.max_model_calls:
            reason = _reason("model call", next_count, self.policy.budget.max_model_calls)
            self.ledger.events.append(BudgetEvent("model_call", phase, False, reason))
            raise BudgetExceeded(reason)
        limit = self.policy.budget.max_input_tokens
        if request is not None and limit is not None:
            projected = self.ledger.input_tokens + self.projected_prompt_tokens(request)
            if projected > limit:
                reason = "pre-flight " + _reason("input token", projected, limit)
                self.ledger.events.append(BudgetEvent("model_call", phase, False, reason))
                raise BudgetExceeded(reason)
        self.ledger.model_attempts = next_count
        self.ledger.events.append(BudgetEvent("model_call", phase, True))

    def record_model_usage(
        self,
        phase: str,
        usage: ModelUsage,
        *,
        request: ModelRequest | None = None,
        response: ModelResponse | None = None,
    ) -> None:
        """Record provider usage; when a provider omits counts, use host estimates, never 0."""

        estimated = False
        input_tokens = usage.input_tokens
        if input_tokens is not None and request is not None:
            estimate = estimate_prompt_tokens(request) + MESSAGE_OVERHEAD_TOKENS * len(request.messages)
            if estimate > 0:
                self._prompt_scale = max(self._prompt_scale, input_tokens / estimate)
        if input_tokens is None:
            input_tokens = estimate_prompt_tokens(request) if request is not None else 0
            estimated = request is not None
        output_tokens = usage.output_tokens
        if output_tokens is None:
            output_tokens = _estimate_text_tokens(response.content) if response is not None else 0
            estimated = estimated or response is not None
        total_tokens = usage.total_tokens
        if total_tokens is None or estimated:
            total_tokens = input_tokens + output_tokens
        self.ledger.input_tokens += input_tokens
        self.last_prompt_tokens = input_tokens
        self.ledger.output_tokens += output_tokens
        self.ledger.total_tokens += total_tokens
        self.ledger.events.append(
            BudgetEvent(
                "model_usage",
                phase,
                True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                estimated=estimated,
            )
        )
        self._raise_if_token_budget_exceeded(self.policy.budget, phase)

    def reserve_tool_call(self, phase: str) -> None:
        self._raise_if_time_exceeded(phase)
        next_count = self.ledger.tool_attempts + 1
        if next_count > self.policy.budget.max_tool_calls:
            reason = _reason("tool call", next_count, self.policy.budget.max_tool_calls)
            self.ledger.events.append(BudgetEvent("tool_call", phase, False, reason))
            raise BudgetExceeded(reason)
        self.ledger.tool_attempts = next_count
        self.ledger.events.append(BudgetEvent("tool_call", phase, True))

    def _raise_if_token_budget_exceeded(self, budget: BudgetPolicy, phase: str) -> None:
        failures = []
        if budget.max_input_tokens is not None and self.ledger.input_tokens > budget.max_input_tokens:
            failures.append(
                _reason("input token", self.ledger.input_tokens, budget.max_input_tokens)
            )
        if self.ledger.output_tokens > budget.max_output_tokens:
            failures.append(
                _reason("output token", self.ledger.output_tokens, budget.max_output_tokens)
            )
        if budget.max_total_tokens is not None and self.ledger.total_tokens > budget.max_total_tokens:
            failures.append(
                _reason("total token", self.ledger.total_tokens, budget.max_total_tokens)
            )
        if failures:
            reason = "; ".join(failures)
            self.ledger.events.append(BudgetEvent("budget_exceeded", phase, False, reason))
            raise BudgetExceeded(reason)

    def _raise_if_time_exceeded(self, phase: str) -> None:
        elapsed = perf_counter() - self._started_clock
        if elapsed <= self.policy.budget.max_wallclock_seconds:
            return
        reason = (
            f"wallclock budget exceeded: {elapsed:.3f}s > "
            f"{self.policy.budget.max_wallclock_seconds:.3f}s"
        )
        self.ledger.events.append(BudgetEvent("budget_exceeded", phase, False, reason))
        raise BudgetExceeded(reason)


def _reason(label: str, observed: int, limit: int) -> str:
    return f"{label} budget exceeded: {observed} > {limit}"
