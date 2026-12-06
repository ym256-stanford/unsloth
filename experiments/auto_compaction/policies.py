"""Turn groups, token counting types and the shared tool-result cap.

Offline: standard library only. Every policy (Trim, Mask, Summary) works on the same
canonical source transcript, so scripted tool results are capped once, here, before any
policy sees them. Otherwise one huge tool output would decide which policy "wins" for
reasons unrelated to compaction. Counting goes through an injected callable so the model's
real tokenizer is used in the run and a fake one in tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

Counter = Callable[[list[dict]], int]
TextCounter = Callable[[str], int]

OMISSION_MARKER = "\n[... {omitted} characters omitted by the harness tool-result cap ...]\n"


class CannotFit(Exception):
    """The input cannot be made to fit; ``detail`` says why, for the run record."""

    def __init__(self, message: str = "", detail: dict[str, Any] | None = None):
        super().__init__(message)
        self.detail: dict[str, Any] = dict(detail or {})


@dataclass(frozen = True)
class Group:
    """One user message plus everything up to the next user message."""

    index: int
    messages: tuple[dict, ...]


def split_prefix(messages: list[dict]) -> tuple[list[dict], list[Group]]:
    """Split into leading system messages and turn groups.

    Raises ValueError if a tool message has no earlier matching tool_calls id in its group.
    """
    i = 0
    while i < len(messages) and messages[i].get("role") == "system":
        i += 1
    prefix = list(messages[:i])
    raw: list[list[dict]] = []
    for message in messages[i:]:
        if message.get("role") == "user" or not raw:
            raw.append([])
        raw[-1].append(message)
    groups: list[Group] = []
    for index, chunk in enumerate(raw):
        seen: set[str] = set()
        for message in chunk:
            for call in message.get("tool_calls") or []:
                seen.add(call.get("id"))
            if message.get("role") == "tool" and message.get("tool_call_id") not in seen:
                raise ValueError(
                    f"tool message {message.get('id')!r} has no matching tool call "
                    f"{message.get('tool_call_id')!r} earlier in its group"
                )
        groups.append(Group(index = index, messages = tuple(chunk)))
    return prefix, groups


@dataclass(frozen = True)
class CappedText:
    text: str
    capped: bool
    original_tokens: int
    final_tokens: int
    omitted_chars: int


def _assemble(text: str, kept: int) -> tuple[str, int]:
    head_n = (kept + 1) // 2
    tail_n = kept // 2
    omitted = len(text) - head_n - tail_n
    tail = text[len(text) - tail_n :] if tail_n else ""
    return text[:head_n] + OMISSION_MARKER.format(omitted = omitted) + tail, omitted


def cap_tool_text(text: str, cap: int, count_text: TextCounter) -> CappedText:
    """Cap ``text`` to ``cap`` tokens, keeping head and tail around an exact marker.

    Binary search over the number of kept characters (half head, half tail, cut on
    character boundaries); the marker is part of the counted text.
    """
    original = count_text(text)
    if original <= cap:
        return CappedText(text, False, original, original, 0)
    best, best_omitted = _assemble(text, 0)
    if count_text(best) > cap:
        raise CannotFit(
            "tool-result cap is smaller than the omission marker",
            {"reason": "cap_below_marker", "cap": cap, "marker_tokens": count_text(best)},
        )
    lo, hi = 0, len(text) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate, omitted = _assemble(text, mid)
        if count_text(candidate) <= cap:
            lo, best, best_omitted = mid, candidate, omitted
        else:
            hi = mid - 1
    return CappedText(best, True, original, count_text(best), best_omitted)


def cap_source(
    messages: list[dict], cap: int, count_text: TextCounter
) -> tuple[list[dict], dict[str, CappedText]]:
    """Return new messages with every tool content capped, keyed by message id."""
    out: list[dict] = []
    results: dict[str, CappedText] = {}
    for message in messages:
        if message.get("role") != "tool":
            out.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(
                f"tool message {message.get('id')!r} content must be a string, "
                f"got {type(content).__name__}"
            )
        capped = cap_tool_text(content, cap, count_text)
        results[message["id"]] = capped
        out.append({**message, "content": capped.text})
    return out, results


@dataclass
class TrimState:
    """How many of the oldest groups are gone. Only grows, so evicted turns never return."""

    evicted_groups: int = 0


def _flatten(groups: list[Group]) -> list[dict]:
    return [message for group in groups for message in group.messages]


def trim_fit(
    prefix: list[dict],
    groups: list[Group],
    state: TrimState,
    *,
    budget: int,
    count: Counter,
    k_mode: str,
) -> list[dict]:
    """Keep the prefix and the newest groups that fit, evicting oldest groups first.

    ``one_group`` evicts one group per step; ``half_evictable`` evicts half (rounded up) of
    the groups other than the newest. The newest group is never evicted: if prefix plus it
    is over budget, raise CannotFit and leave ``state`` unchanged. Inputs are not mutated.
    """
    if k_mode not in ("one_group", "half_evictable"):
        raise ValueError(f"unknown k_mode {k_mode!r}")
    if not groups:
        return list(prefix)
    evicted = min(state.evicted_groups, len(groups) - 1)
    while True:
        kept = groups[evicted:]
        messages = list(prefix) + _flatten(kept)
        tokens = count(messages)
        if tokens <= budget:
            state.evicted_groups = max(state.evicted_groups, evicted)
            return messages
        evictable = len(kept) - 1
        if evictable == 0:
            raise CannotFit(
                "newest group does not fit the budget",
                {
                    "reason": "newest_group_over_budget",
                    "group_index": kept[0].index,
                    "tokens": tokens,
                    "budget": budget,
                },
            )
        evicted += 1 if k_mode == "one_group" else -(-evictable // 2)


MASK_PLACEHOLDER = "[tool result removed by the harness to save context]"


@dataclass
class MaskState:
    masked_ids: set[str]
    trim: TrimState


def _apply_masks(groups: list[Group], masked_ids: set[str]) -> list[Group]:
    """New groups where masked tool messages are new dicts with placeholder content."""
    out: list[Group] = []
    for group in groups:
        messages = tuple(
            {**m, "content": MASK_PLACEHOLDER}
            if m.get("role") == "tool" and m.get("id") in masked_ids
            else m
            for m in group.messages
        )
        out.append(Group(index = group.index, messages = messages))
    return out


def mask_fit(
    prefix: list[dict],
    groups: list[Group],
    state: MaskState,
    *,
    budget: int,
    count: Counter,
    keep_recent: int,
    k_mode: str,
) -> list[dict]:
    """Mask old tool-result bodies while over budget, then Trim if that is not enough.

    Eligible: unmasked tool messages outside the newest ``keep_recent`` groups among those
    not yet evicted. Masked ids persist in ``state`` and are re-applied on every call.
    """
    live = groups[state.trim.evicted_groups :]
    eligible = live[: max(len(live) - keep_recent, 0)]
    candidates = [
        m["id"]
        for group in eligible
        for m in group.messages
        if m.get("role") == "tool" and m.get("id") not in state.masked_ids
    ]
    masked = _apply_masks(groups, state.masked_ids)
    while candidates and count(list(prefix) + _flatten(masked[state.trim.evicted_groups :])) > budget:
        state.masked_ids.add(candidates.pop(0))
        masked = _apply_masks(groups, state.masked_ids)
    return trim_fit(prefix, masked, state.trim, budget = budget, count = count, k_mode = k_mode)


Summarize = Callable[..., tuple[str, dict]]
"""(request messages, allocation, *, step) -> (summary text, call record). ``step`` is
``"update"`` for a rolling update and ``"shorten"`` for the one shorten request."""

SUMMARY_HEADER = "Summary of earlier conversation:\n"


@dataclass
class SummaryState:
    """Rolling summary text; ``consumed_groups`` groups are summarized and never return."""

    text: str = ""
    consumed_groups: int = 0
    calls: list[dict] = field(default_factory = list)


def _render_message(message: dict) -> list[str]:
    role = message.get("role")
    content = message.get("content") or ""
    if role == "tool":
        name = message.get("name") or message.get("tool_call_id") or ""
        return [f"tool_result {name}: {content}"]
    lines: list[str] = []
    calls = message.get("tool_calls") or []
    if content or not calls:
        lines.append(f"{role}: {content}")
    for call in calls:
        function = call.get("function") or {}
        name = function.get("name") or call.get("name") or ""
        arguments = function.get("arguments", call.get("arguments", ""))
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, sort_keys = True)
        lines.append(f"tool_call {name}({arguments})")
    return lines


# The prompt states the summary's limit, in tokens and in words. Day 2 smoke summaries ran 1.4-1.8
# tokens per word (identifiers cost more), so the word limit is half the token allocation.
SUMMARY_ALLOCATION_FIELD = "{allocation}"
SUMMARY_WORDS_FIELD = "{words}"
SUMMARY_WORDS_PER_TOKEN = 0.5


def _limit_prompt(prompt_template: str, allocation: int) -> str:
    """The prompt with its ``{allocation}`` (tokens) and ``{words}`` filled in. A prompt that does not
    state the allocation is refused: the model cannot keep to a limit it is never told."""
    if SUMMARY_ALLOCATION_FIELD not in prompt_template:
        raise ValueError(f"the summary prompt must state its limit with {SUMMARY_ALLOCATION_FIELD}")
    return prompt_template.replace(SUMMARY_ALLOCATION_FIELD, str(allocation)).replace(
        SUMMARY_WORDS_FIELD, str(int(allocation * SUMMARY_WORDS_PER_TOKEN))
    )


def summary_request(prompt_template: str, previous: str, chunk: list[dict], allocation: int) -> list[dict]:
    """System message with the fixed prompt (limit filled in), then one user message with the
    previous summary and the new turns."""
    system = _limit_prompt(prompt_template, allocation)
    turns = "\n".join(line for message in chunk for line in _render_message(message))
    body = (
        f"<previous_summary>\n{previous}\n</previous_summary>\n"
        f"<new_turns>\n{turns}\n</new_turns>"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": body},
    ]


def shorten_request(prompt_template: str, summary: str, allocation: int) -> list[dict]:
    """The one retry for a summary over its allocation: the shorten prompt (limit filled in), then
    the summary to rewrite."""
    return [
        {"role": "system", "content": _limit_prompt(prompt_template, allocation)},
        {"role": "user", "content": f"<summary>\n{summary}\n</summary>"},
    ]


def _summary_block(text: str) -> list[dict]:
    return [{"role": "system", "content": SUMMARY_HEADER + text}] if text else []


def summary_fit(
    prefix: list[dict],
    groups: list[Group],
    state: SummaryState,
    *,
    budget: int,
    count: Counter,
    count_text: TextCounter,
    summarize: Summarize,
    prompt_template: str,
    shorten_template: str,
    allocation: int,
    threshold: float,
    recent: int,
) -> list[dict]:
    """Bounded rolling summary of evicted turns plus the newest complete groups.

    ``state.consumed_groups`` is the number of oldest groups already summarized; they
    never reappear verbatim. If prefix + summary block + live groups is over
    ``threshold * budget``, every live group except the newest ``recent`` is summarized in
    chronological chunks of complete groups, each chunk's request (previous summary +
    chunk + instructions) counting at most ``budget``. A group whose request alone does
    not fit raises CannotFit (``group_too_large_for_summary``). A summary over ``allocation``
    gets one shorten request (``shorten_template``, counted within ``budget`` first) and is
    replaced by the result if that fits; otherwise ``summary_over_allocation``. A summary cut
    at max_tokens gets no retry, since shortening it would silently drop its lost end.
    If the result is still over ``budget``, the oldest retained groups are summarized too,
    down to the newest group; if that group alone does not fit, CannotFit
    (``newest_group_over_budget``).

    Inputs are never mutated. ``state`` is updated as each chunk is consumed, so a
    CannotFit raised later leaves the earlier consumed chunks recorded.
    """

    def build() -> list[dict]:
        return list(prefix) + _summary_block(state.text) + _flatten(groups[state.consumed_groups :])

    def overrun(text: str, record: Any) -> Optional[dict]:
        """Why ``text`` is over its allocation, or None. A summary cut at max_tokens would recount
        as fitting, so the length stop decides."""
        used = count_text(text)
        if isinstance(record, dict) and record.get("finish_reason") == "length":
            return {"reason": "summary_over_allocation", "finish_reason": "length", "tokens": used, "allocation": allocation}
        if used > allocation:
            return {"reason": "summary_over_allocation", "tokens": used, "allocation": allocation}
        return None

    def consume(target: int) -> None:
        while state.consumed_groups < target:
            chunk: list[Group] = []
            for group in groups[state.consumed_groups : target]:
                request = summary_request(
                    prompt_template, state.text, _flatten(chunk + [group]), allocation
                )
                tokens = count(request)
                if tokens <= budget:
                    chunk.append(group)
                    continue
                if not chunk:
                    raise CannotFit(
                        "group does not fit a summary request",
                        {
                            "reason": "group_too_large_for_summary",
                            "group_index": group.index,
                            "tokens": tokens,
                            "budget": budget,
                        },
                    )
                break
            request = summary_request(prompt_template, state.text, _flatten(chunk), allocation)
            text, record = summarize(request, allocation, step = "update")
            state.text = text
            state.calls.append(record)
            state.consumed_groups += len(chunk)
            over = overrun(text, record)
            if over is None:
                continue
            if "finish_reason" in over:
                raise CannotFit("summary was cut at max_tokens", over)
            request = shorten_request(shorten_template, text, allocation)
            tokens = count(request)
            if tokens > budget:
                raise CannotFit(
                    "summary is over its token allocation and its shorten request is over budget",
                    {**over, "shorten_request_tokens": tokens, "budget": budget},
                )
            text, record = summarize(request, allocation, step = "shorten")
            state.text = text
            state.calls.append(record)
            still = overrun(text, record)
            if still is not None:
                raise CannotFit(
                    "summary is over its token allocation after one shorten request",
                    {**still, "before_shorten": over["tokens"]},
                )

    messages = build()
    if count(messages) <= threshold * budget:
        return messages
    live = len(groups) - state.consumed_groups
    consume(len(groups) - min(recent, live))
    while True:
        messages = build()
        tokens = count(messages)
        if tokens <= budget:
            return messages
        retained = groups[state.consumed_groups :]
        if len(retained) <= 1:
            raise CannotFit(
                "newest group does not fit the budget",
                {
                    "reason": "newest_group_over_budget",
                    "group_index": retained[0].index if retained else None,
                    "tokens": tokens,
                    "budget": budget,
                },
            )
        consume(state.consumed_groups + 1)
