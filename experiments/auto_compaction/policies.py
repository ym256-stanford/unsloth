"""Turn groups, token counting types and the shared tool-result cap.

Offline: standard library only. Every policy (Trim, Mask, Summary) works on the same
canonical source transcript, so scripted tool results are capped once, here, before any
policy sees them. Otherwise one huge tool output would decide which policy "wins" for
reasons unrelated to compaction. Counting goes through an injected callable so the model's
real tokenizer is used in the run and a fake one in tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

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
