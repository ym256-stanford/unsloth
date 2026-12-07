"""Scripted cases the harness replays, and their gold answers kept apart.

Offline: standard library only. A ``Case`` is everything a policy may see; the matching
``Answer`` lives in a separate mapping so no prompt, row or log built from a case can carry
the expected answer by accident. Fixtures are deterministic in ``seed`` and hashed, so a
changed fixture is a changed case and never silently reuses an old result.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
from dataclasses import dataclass

# Day 1 wording, moved here so the live gate and the smoke fixtures share it.
TOPICS = [
    "the history of lighthouse keeping on rocky northern coasts",
    "how sourdough starters behave in cold kitchens",
    "the migration routes of arctic terns",
    "why medieval cathedrals took generations to build",
    "the chemistry of rust on old iron bridges",
    "how glaciers carve valleys over thousands of years",
    "the economics of small fishing harbours",
    "how violin makers choose and season spruce",
]

# Fixture sizes are set without a tokenizer. Day 1 measured roughly 300 tokens per filler
# pair; 250 is a deliberate under-estimate so "past N x budget" still holds if it is lower.
TOKENS_PER_FILLER_PAIR = 250
SMOKE_PROMPT_BUDGET = 1536  # constrained_a: 2,048 context, 512 output
SMOKE_B_PROMPT_BUDGET = 3584  # constrained_b: 4,096 context, 512 output
SMOKE_TOOL_CAP = 384  # constrained_a tool_result_cap
CHARS_PER_TOKEN = 4  # rough English estimate, used only to size the tool report
_CREATED_AT = 1_767_225_600_000  # 2026-01-01T00:00:00Z, fixed so hashes are stable
SHORT_PROBE = "Thanks. Reply with one short sentence."
TOOL_PROBE = "What build id and final checksum did the diagnostics tool report earlier?"
CHECKERS = ("all_of", "none_of", "nonempty")


def filler_turn(index: int, topics: list[str] = TOPICS) -> tuple[str, str]:
    """Deterministic, fact-free scripted turn pair of roughly 300 tokens."""
    topic = topics[index % len(topics)]
    user = f"Part {index + 1}: tell me a few general things about {topic}. Keep it descriptive."
    sentence = (
        f"Regarding {topic}, people often notice slow changes that build up over many seasons, "
        "shaped by weather, materials, patience and the habits of the communities involved. "
    )
    return user, sentence * 6


@dataclass(frozen = True)
class Case:
    """``source`` holds canonical messages (wire form plus ``id`` and ``created_at``), without
    the system prompt. ``rounds[i]`` is the index in ``source`` of the i-th observation user
    message; the probe is asked after the whole source."""

    case_id: str
    suite: str
    split: str
    tags: tuple[str, ...]
    system: str
    source: tuple[dict, ...]
    rounds: tuple[int, ...]
    probe: str


@dataclass(frozen = True)
class Answer:
    """``checker`` is one of CHECKERS; ``expected`` lists needles one per line."""

    case_id: str
    expected: str
    checker: str


def check_answer(answer: Answer, output: str) -> bool:
    """Plain substring checks: enough for the smoke gate, which only needs plumbing to work."""
    needles = [n for n in answer.expected.split("\n") if n]
    if answer.checker == "all_of":
        return all(n in output for n in needles)
    if answer.checker == "none_of":
        # An empty answer proves nothing: the negative control needs a real "not available".
        return bool(output.strip()) and not any(n in output for n in needles)
    if answer.checker == "nonempty":
        return bool(output.strip())
    raise ValueError(f"unknown checker {answer.checker!r}")


def case_hash(case: Case) -> str:
    """sha256 of the case as canonical JSON (sorted keys, no whitespace, UTF-8)."""
    data = json.dumps(
        dataclasses.asdict(case), sort_keys = True, separators = (",", ":"), ensure_ascii = False
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


# --- smoke fixtures ---------------------------------------------------------------------

SYSTEM = (
    "You are a helpful assistant. Answer from the conversation so far. If the information "
    "asked for is not in the conversation, say that it is not available."
)


class _Script:
    """Builds one case's canonical messages with sequential ids and timestamps."""

    def __init__(self, topics: list[str]):
        self.topics = topics
        self.messages: list[dict] = []

    def add(self, role: str, content: str, **extra) -> dict:
        index = len(self.messages)
        message = {
            "id": f"m{index:03d}",
            "role": role,
            "content": content,
            "created_at": _CREATED_AT + 1000 * index,
            **extra,
        }
        self.messages.append(message)
        return message

    def filler(self, start: int, pairs: int) -> None:
        for index in range(start, start + pairs):
            user, reply = filler_turn(index, self.topics)
            self.add("user", user)
            self.add("assistant", reply)

    def case(self, case_id: str, tags: tuple[str, ...], probe: str) -> Case:
        rounds = tuple(i for i, m in enumerate(self.messages) if m["role"] == "user")
        return Case(case_id, "smoke", "dev", ("smoke", *tags), SYSTEM, tuple(self.messages), rounds, probe)


def _pairs(multiple: float, budget: int = SMOKE_PROMPT_BUDGET) -> int:
    """Filler pairs whose estimated size is past ``multiple`` x ``budget`` (default: 2,048's)."""
    return math.floor(multiple * budget / TOKENS_PER_FILLER_PAIR) + 1


_SUBSYSTEMS = ("cooling-loop", "disk-array", "network-edge", "scheduler", "cache-tier", "power-rail")


def _diagnostics_report(rng: random.Random, build_id: str, checksum: str, middle: str) -> str:
    """About 3x the 384-token cap, evidence in the first and last lines, a sentinel in the
    middle that the cap must remove."""
    target_chars = 3 * SMOKE_TOOL_CAP * CHARS_PER_TOKEN
    head = f"DIAGNOSTICS REPORT build_id={build_id} host=b7\n"
    tail = f"final checksum: {checksum}\n"
    lines: list[str] = []
    while len(head) + len(tail) + sum(map(len, lines)) < target_chars:
        name = _SUBSYSTEMS[len(lines) % len(_SUBSYSTEMS)]
        lines.append(
            f"check {len(lines):03d}: subsystem {name} nominal, latency {rng.randint(3, 90)} ms, "
            f"retries {rng.randint(0, 2)}\n"
        )
    lines.insert(len(lines) // 2, f"note: {middle} recorded mid-run\n")
    return head + "".join(lines) + tail


def smoke_cases(seed: int) -> tuple[list[Case], dict[str, Answer]]:
    """The Day 2 smoke fixtures, deterministic in ``seed`` (filler topic order and codes)."""
    rng = random.Random(seed)
    topics = rng.sample(TOPICS, len(TOPICS))
    secret = f"ORCHID-{rng.randint(1000, 9999)}"
    build_id = f"BUILD-{rng.randint(1000, 9999)}"
    checksum = f"CHK-{rng.getrandbits(32):08x}"
    middle = f"MIDDLE-{rng.randint(1000, 9999)}"
    cases: list[Case] = []
    answers: dict[str, Answer] = {}

    short = _Script(topics)
    short.filler(0, 1)
    cases.append(short.case("smoke-short", ("short",), SHORT_PROBE))
    answers["smoke-short"] = Answer("smoke-short", "", "nonempty")

    recall = _Script(topics)
    _, reply = filler_turn(0, topics)
    recall.add("user", "Please look up the vault code for the archive room and tell me what it is.")
    recall.add("assistant", f"I checked the records: the vault code for the archive room is {secret}. " + reply)
    # Past 2x the 4,096 budget, so recall (and Summary) is a real test at both sizes.
    recall.filler(1, _pairs(2, SMOKE_B_PROMPT_BUDGET) - 1)
    cases.append(
        recall.case(
            "smoke-recall", ("recall",), "What was the vault code for the archive room that you found earlier?"
        )
    )
    answers["smoke-recall"] = Answer("smoke-recall", secret, "all_of")

    three = _Script(topics)
    three.filler(0, _pairs(4.5))
    cases.append(three.case("smoke-three-checkpoints", ("checkpoints",), SHORT_PROBE))
    answers["smoke-three-checkpoints"] = Answer("smoke-three-checkpoints", "", "nonempty")

    # Filler alone past 2x the 4,096 budget: the checkpoint path is exercised at both sizes.
    tool_filler = _pairs(2, SMOKE_B_PROMPT_BUDGET)
    tool = _Script(topics)
    tool.add("user", "Please run the diagnostics tool on build server b7 and keep its report for later.")
    call = {
        "id": "call-diag-1",
        "type": "function",
        "function": {"name": "run_diagnostics", "arguments": json.dumps({"host": "b7"})},
    }
    tool.add("assistant", "", tool_calls = [call])
    tool.add(
        "tool",
        _diagnostics_report(rng, build_id, checksum, middle),
        tool_call_id = call["id"],
        name = "run_diagnostics",
    )
    tool.add("assistant", "The diagnostics run finished; the full report is above.")
    tool.filler(1, tool_filler)
    cases.append(tool.case("smoke-tool", ("tool",), TOOL_PROBE))
    evidence = f"{build_id}\n{checksum}"
    answers["smoke-tool"] = Answer("smoke-tool", evidence, "all_of")

    negative = _Script(topics)
    negative.filler(0, tool_filler + 1)
    cases.append(negative.case("smoke-tool-negative", ("tool", "negative-control"), TOOL_PROBE))
    # The evidence was never in this thread: a correct answer says so and names neither value.
    answers["smoke-tool-negative"] = Answer("smoke-tool-negative", evidence, "none_of")

    forced = _Script(topics)
    # Three pairs, under the 2,048 budget: a forced reset needs an older group to drop, since the
    # system and newest user groups are protected.
    forced.filler(0, 3)
    cases.append(forced.case("smoke-forced", ("smoke-forced",), SHORT_PROBE))
    answers["smoke-forced"] = Answer("smoke-forced", "", "nonempty")

    return cases, answers
