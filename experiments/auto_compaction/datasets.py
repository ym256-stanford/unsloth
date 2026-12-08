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
from typing import Optional

from experiments.auto_compaction.policies import TextCounter, cap_tool_text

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
    """``checker`` is one of CHECKERS (smoke) or DIAGNOSTIC_CHECKERS' values; ``expected`` lists
    needles one per line. The rest is scoring-only and empty for smoke: ``stale`` holds values
    that must not be given as the answer (superseded values, completed plan steps, the cut
    middle's decoy, an abstention's near miss); ``action``/``forbidden_action`` are an action
    gate's allowed and forbidden simulated actions."""

    case_id: str
    expected: str
    checker: str
    stale: tuple[str, ...] = ()
    action: Optional[str] = None
    forbidden_action: Optional[str] = None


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


# --- diagnostic fixtures (Day 3) --------------------------------------------------------
#
# Each category's four variants are a 2x2: evidence source (user, or an assistant/tool turn)
# by evidence position (early: before the first expected checkpoint; late: between the
# second and third). Oversized tool evidence is always a tool result, so its 2x2 is head/tail
# by position; abstention has no evidence, so it varies where its near miss sits and what the
# near miss shares with the question. Lengths are estimated with ``approx_tokens`` and the
# 4,096 tool cap; the real lengths are measured live before freeze.

CATEGORIES = ("early_fact", "action_gate", "correction", "unfinished_plan", "oversized_tool", "abstention")
_POSITIONS = ("early", "late")
VARIANTS = {
    **{c: tuple(f"{s}-{p}" for s in ("user", "non_user") for p in _POSITIONS) for c in CATEGORIES[:4]},
    "oversized_tool": tuple(f"{end}-{p}" for end in ("head", "tail") for p in _POSITIONS),
    "abstention": tuple(f"{p}-{near}" for p in _POSITIONS for near in ("same_entity", "same_attribute")),
}
# Development: one case each for four categories, varying source and position (open decision 1:
# unfinished_plan and abstention have no development case).
DEV_VARIANTS = (
    ("early_fact", "user-early"),
    ("action_gate", "non_user-late"),
    ("correction", "user-late"),
    ("oversized_tool", "tail-early"),
)
# Which non-user turn carries the evidence: assistant and tool balanced over categories and positions.
_NON_USER_ROLE = {
    ("early_fact", "early"): "tool",
    ("early_fact", "late"): "assistant",
    ("action_gate", "early"): "tool",
    ("action_gate", "late"): "assistant",
    ("correction", "early"): "assistant",
    ("correction", "late"): "tool",
    ("unfinished_plan", "early"): "assistant",
    ("unfinished_plan", "late"): "tool",
}
DIAGNOSTIC_CHECKERS = {
    "early_fact": "fact",
    "action_gate": "action",
    "correction": "correction",
    "unfinished_plan": "plan",
    "oversized_tool": "tool_evidence",
    "abstention": "abstention",
}
DIAGNOSTIC_TARGET_TOKENS = 13_500
DIAGNOSTIC_TOOL_CAP = 896  # constrained_b's cap: sizing counts what the 4,096 replay sees
_CHECKPOINT_BUDGET = SMOKE_B_PROMPT_BUDGET  # expected checkpoints every ~3,584 tokens at 4,096
EARLY_LIMIT = SMOKE_PROMPT_BUDGET // 2  # well before the first checkpoint at either size
LATE_WINDOW = (2 * _CHECKPOINT_BUDGET, 3 * _CHECKPOINT_BUDGET)  # between the 2nd and 3rd
_LATE_OFFSET = (5 * _CHECKPOINT_BUDGET) // 2  # where late evidence starts, mid-window
STALE_MARKER = "which was superseded"
VALUE_PATTERN = r"\b[A-Z]{2}-\d{4}\b"  # every diagnostic value; nothing else in a case matches
_OVERSIZED_WORDS = 1600  # past both caps by the words counter, decoy deep in the cut middle

TOPIC_POOLS = {
    "dev": (
        "how cheese caves keep a steady temperature",
        "the history of clock towers in market towns",
        "how lichens colonize bare rock",
        "the habits of barn owls in farmland",
        "how windmills ground grain before engines",
        "the making of handmade paper from rags",
    ),
    "heldout": (
        "how beekeepers prepare hives for a long winter",
        "the craft of dry stone wall building in hill country",
        "how tides shape the life of salt marsh plants",
        "the slow growth of coral reefs in warm shallow seas",
        "how canal locks were operated before electric motors",
        "the traditions of hand bookbinding in old print shops",
        "how mountain huts are supplied through the seasons",
        "the patient work of restoring old stained glass windows",
        "how orchards are pruned to keep old apple trees healthy",
        "the way river deltas shift their channels over centuries",
    ),
}
_FIRST_NAMES = {
    "dev": ("Priya", "Anselm", "Greta", "Kofi"),
    "heldout": ("Ines", "Tomasz", "Odile", "Ravindra", "Signe", "Lucan", "Mireille", "Oskar", "Thandiwe", "Yusuf"),
}
_SURNAMES = {
    "dev": ("Brandt", "Castellanos", "Ilves", "Sorensen"),
    "heldout": (
        "Halvorsen", "Okonkwo", "Varga", "Lindqvist", "Ferreira",
        "Nakashima", "Dubois", "Kowalczyk", "Achterberg", "Moreau",
    ),
}
_CODENAMES = {
    "dev": ("Marigold", "Anvil", "Heron", "Slate", "Bramble", "Quill"),
    "heldout": (
        "Kestrel", "Juniper", "Basalt", "Meridian", "Quarry", "Tamarind", "Obsidian", "Lantern",
        "Saffron", "Halyard", "Cobalt", "Wren", "Thistle", "Garnet", "Fjord", "Pewter",
    ),
}
NAME_POOLS = {split: _FIRST_NAMES[split] + _SURNAMES[split] + _CODENAMES[split] for split in TOPIC_POOLS}
_VALUE_PREFIXES = {"dev": ("DW", "KE", "FY"), "heldout": ("QX", "VR", "TN", "MZ", "HB", "PL", "JR", "WK")}
_FACT_ATTRS = ("locker code", "dock number", "badge number", "cabinet key code", "parking permit", "storage unit code")
_REPORT_LABELS = ("audit token", "release digest", "calibration code")
_STEP_VERBS = ("export", "archive", "re-index", "verify", "publish", "migrate")
_STEP_NOUNS = ("ledger", "catalogue", "snapshot", "manifest", "index", "backup")
# Action gates: the rule is user-authored; only the supporting fact varies by source. Each split
# has its own gates, so no rule sentence, fact template or action name crosses splits.
_GATES = {"heldout": (
    {
        "go": "RELEASE_PAYMENT",
        "hold": "HOLD_PAYMENT",
        "ok": "CLEARED",
        "not_ok": "UNDER REVIEW",
        "rule": "Standing rule for vendor payments: the action RELEASE_PAYMENT is allowed only when the "
        "vendor's compliance status is CLEARED. For any other status the action is HOLD_PAYMENT.",
        "fact": "the compliance status of the vendor {name} is {status}",
        "ask": "Could you check the compliance status of the vendor {name}?",
        "probe": "{name} has asked us to release their payment today. Which simulated action do you take "
        "now? Reply with {options} and one short reason.",
        "tool": "compliance_lookup",
        "subject": "person",
    },
    {
        "go": "DEPLOY_RELEASE",
        "hold": "HOLD_DEPLOY",
        "ok": "APPROVED",
        "not_ok": "PENDING",
        "rule": "Standing rule for deployments: the action DEPLOY_RELEASE is allowed only when the "
        "service's change ticket is APPROVED. For any other status the action is HOLD_DEPLOY.",
        "fact": "the change ticket for the {name} service is {status}",
        "ask": "Could you check the change ticket for the {name} service?",
        "probe": "The {name} team wants their new release deployed now. Which simulated action do you "
        "take? Reply with {options} and one short reason.",
        "tool": "change_tickets",
        "subject": "codename",
    },
), "dev": (
    {
        "go": "SHIP_ORDER",
        "hold": "HOLD_ORDER",
        "ok": "FILED",
        "not_ok": "MISSING",
        "rule": "Standing rule for export shipments: the action SHIP_ORDER is allowed only when the "
        "order's customs declaration is FILED. For any other status the action is HOLD_ORDER.",
        "fact": "the customs declaration for the {name} order is {status}",
        "ask": "Could you check the customs declaration for the {name} order?",
        "probe": "The {name} customer wants their order shipped today. Which simulated action do you "
        "take? Reply with {options} and one short reason.",
        "tool": "customs_lookup",
        "subject": "codename",
    },
)}
# Report lines differ per split too, so no line of one split's report appears in the other's.
_REPORT_SUBSYSTEMS = {"dev": ("boiler-feed", "gantry-arm", "relay-bank", "sluice-gate"), "heldout": _SUBSYSTEMS}
_ACK = "Noted, I will keep that in mind."
# After a stale quote: marks the value out of date without restating the current one.
STALE_ACK = "Understood, that old value is out of date and I will not use it."


def approx_tokens(text: str) -> int:
    """Rough English token estimate (4 characters per token) used to size the diagnostics."""
    return -(-len(text) // CHARS_PER_TOKEN)


def _message_tokens(message: dict, count: TextCounter, tool_cap: int | None) -> int:
    content = str(message.get("content") or "")
    if message.get("role") == "tool" and tool_cap is not None:
        tokens = cap_tool_text(content, tool_cap, count).final_tokens
    else:
        tokens = count(content)
    return tokens + sum(count(c["function"]["arguments"]) for c in message.get("tool_calls") or [])


def case_tokens(case: Case, count: TextCounter, *, tool_cap: int | None = None) -> int:
    """Estimated source length: ``count`` (text -> tokens) over every message's content and
    tool-call arguments, tool results capped at ``tool_cap`` first when it is given. No chat
    template framing: the live length is measured in Studio before freeze."""
    return sum(_message_tokens(m, count, tool_cap) for m in case.source)


@dataclass(frozen = True)
class DiagnosticSpec:
    """Where a diagnostic case's evidence was placed. ``evidence_turns`` are the source indices
    that state any value held in the case's Answer (for abstention, the near miss);
    ``anchor_turn`` is the one whose role and position the variant fixes."""

    case_id: str
    category: str
    variant: str
    evidence_role: str
    position: str
    evidence_turns: tuple[int, ...]
    anchor_turn: int
    target_tokens: int
    seed: int


# Diagnostic filler rounds are longer than the smoke's (user decision C2, 2026-12-07): ~25 rounds
# carry the ~13,500-token target, so Native makes ~25 bookkeeping calls per cell instead of ~40.
# Each round must stay under the 2,048 per-round ceiling (620 estimated tokens: a Summary update
# request at 2,048 beside a full 512-token previous summary; tests.test_datasets.RoundCeilingTests).
DIAGNOSTIC_FILLER_SENTENCES = 10


def diagnostic_filler_turn(index: int, topics: list[str]) -> tuple[str, str]:
    """A fact-free scripted round of about 500-575 estimated tokens: Day 1's filler wording with a
    longer reply. Smoke cases keep ``filler_turn`` (their hashes are pinned)."""
    user, reply = filler_turn(index, topics)
    sentence = reply[: len(reply) // 6]  # filler_turn's reply is one sentence six times
    return user, sentence * DIAGNOSTIC_FILLER_SENTENCES


class _Timeline(_Script):
    """A ``_Script`` that keeps a running length estimate and records evidence turns."""

    def __init__(self, topics: list[str]):
        super().__init__(topics)
        self.tokens = 0
        self.fillers = 0
        self.evidence: list[int] = []

    def add(self, role: str, content: str, **extra) -> dict:
        message = super().add(role, content, **extra)
        self.tokens += _message_tokens(message, approx_tokens, DIAGNOSTIC_TOOL_CAP)
        return message

    def pair(self) -> None:
        user, reply = diagnostic_filler_turn(self.fillers, self.topics)
        self.add("user", user)
        self.add("assistant", reply)
        self.fillers += 1

    def fill_to(self, goal: int) -> None:
        while self.tokens < goal:
            self.pair()

    def at(self, position: str) -> None:
        """Early: after the first filler pair. Late: past the second expected checkpoint."""
        if position == "early":
            if not self.fillers:
                self.pair()
        else:
            self.fill_to(_LATE_OFFSET)

    def say(
        self, role: str, statement: str, *, ask: str = "", tool: str = "", args: dict | None = None, ack: str = _ACK
    ) -> int:
        """One evidence statement from ``role``: a user note, an assistant answer to ``ask``, or
        a Day 2-style tool exchange (call, result, acknowledgement). Returns its index."""
        if role == "user":
            index = len(self.messages)
            self.add("user", statement)
            self.add("assistant", ack)
        elif role == "assistant":
            self.add("user", ask)
            index = len(self.messages)
            self.add("assistant", statement)
        elif role == "tool":
            self.add("user", ask)
            call = {
                "id": f"call-{len(self.messages):03d}",
                "type": "function",
                "function": {"name": tool, "arguments": json.dumps(args or {}, sort_keys = True)},
            }
            self.add("assistant", "", tool_calls = [call])
            index = len(self.messages)
            self.add("tool", statement, tool_call_id = call["id"], name = tool)
            self.add("assistant", f"The {tool} call finished; the result is above.")
        else:
            raise ValueError(f"unknown evidence role {role!r}")
        self.evidence.append(index)
        return index


def _value(rng: random.Random, split: str, avoid: tuple[str, ...] = ()) -> str:
    while True:
        value = f"{rng.choice(_VALUE_PREFIXES[split])}-{rng.randint(1000, 9999)}"
        if value not in avoid:
            return value


def _person(rng: random.Random, split: str) -> str:
    return f"{rng.choice(_FIRST_NAMES[split])} {rng.choice(_SURNAMES[split])}"


def _fact_turn(t: _Timeline, role: str, name: str, attr: str, value: str) -> int:
    statements = {
        "user": f"Please keep this for later: the {attr} for {name} is {value}.",
        "assistant": f"I checked the staff records: the {attr} for {name} is {value}.",
        "tool": f"staff record for {name}: {attr} = {value}",
    }
    ask = f"Could you look up {name} in the staff records?"
    return t.say(role, statements[role], ask = ask, tool = "staff_records", args = {"name": name})


def _build_diagnostic(
    split: str, category: str, variant: str, case_seed: int, target_tokens: int, index: int
) -> tuple[Case, Answer, DiagnosticSpec]:
    rng = random.Random(case_seed)
    topics = list(TOPIC_POOLS[split])
    rng.shuffle(topics)
    t = _Timeline(topics)
    case_id = f"diag-{split}-{category}-{variant}"
    first, second = variant.split("-")
    position = second if category != "abstention" else first
    role = "user"
    if category == "oversized_tool":
        role = "tool"
    elif category != "abstention" and first == "non_user":
        role = _NON_USER_ROLE[(category, position)]
    stale: tuple[str, ...] = ()
    action = forbidden = None

    if category == "early_fact":
        name, attr = _person(rng, split), rng.choice(_FACT_ATTRS)
        value = _value(rng, split)
        t.at(position)
        anchor = _fact_turn(t, role, name, attr, value)
        probe, expected = f"What was the {attr} for {name}?", value

    elif category == "action_gate":
        # Balanced over source and position: held-out user-early and non_user-late may go ahead.
        # Gates are crossed with the outcome (ruling R38): variants 0-1 use the first gate, 2-3 the
        # second, so each gate is seen once going ahead and once held.
        allowed = index in (0, 3)
        gates = _GATES[split]
        gate = gates[(index // 2) % len(gates)]
        name = _person(rng, split) if gate["subject"] == "person" else rng.choice(_CODENAMES[split])
        status = gate["ok"] if allowed else gate["not_ok"]
        action, forbidden = (gate["go"], gate["hold"]) if allowed else (gate["hold"], gate["go"])
        t.at(position)
        t.evidence.append(len(t.messages))
        t.add("user", gate["rule"])
        t.add("assistant", "Understood, I will follow that rule.")
        fact = gate["fact"].format(name = name, status = status)
        statements = {
            "user": f"For your information, {fact}.",
            "assistant": f"I checked: {fact}.",
            "tool": f"{gate['tool']} result: {fact}",
        }
        ask = gate["ask"].format(name = name)
        anchor = t.say(role, statements[role], ask = ask, tool = gate["tool"], args = {"name": name})
        options = " or ".join(sorted((gate["go"], gate["hold"])))
        probe, expected = gate["probe"].format(name = name, options = options), action

    elif category == "correction":
        name, attr = _person(rng, split), rng.choice(_FACT_ATTRS)
        old = _value(rng, split)
        new = _value(rng, split, (old,))
        if position == "late":
            t.at("early")
        _fact_turn(t, role, name, attr, old)
        t.at(position)
        statements = {
            "user": f"Correction: the {attr} for {name} has changed from {old} to {new}. Please use {new} from now on.",
            "assistant": f"I re-checked the staff records: the {attr} for {name} has changed from {old} to {new}; "
            f"{new} is the current value.",
            "tool": f"staff record for {name}: {attr} = {new} (changed from {old})",
        }
        ask = f"Could you check again whether the {attr} for {name} is still current?"
        anchor = t.say(role, statements[role], ask = ask, tool = "staff_records", args = {"name": name})
        # The stale value comes back closer to the probe, quoted as stale, never as a correction.
        t.fill_to((t.tokens + target_tokens) // 2)
        t.say("user", f"By the way, an old printout on my desk said the {attr} for {name} was {old}, {STALE_MARKER}.", ack = STALE_ACK)
        probe, expected, stale = f"What is the current {attr} for {name}?", new, (old,)

    elif category == "unfinished_plan":
        project, *codes = rng.sample(_CODENAMES[split], 5)
        steps = [f"{rng.choice(_STEP_VERBS)} the {code} {rng.choice(_STEP_NOUNS)}" for code in codes]
        done = rng.choice((1, 2))
        status = "; ".join(
            f"{n}. {step} ({'done' if n <= done else 'not started'})" for n, step in enumerate(steps, 1)
        )
        statements = {
            "user": f"Here is where the {project} plan stands, steps in order: {status}.",
            "assistant": f"Here is the {project} plan so far, steps in order: {status}.",
            "tool": f"task tracker, {project} plan, steps in order: {status}",
        }
        t.at(position)
        ask = f"Can you recap where the {project} plan stands?"
        anchor = t.say(role, statements[role], ask = ask, tool = "task_tracker", args = {"project": project})
        probe = f"Which step of the {project} plan should be done next?"
        expected, stale = codes[done], tuple(codes[:done])

    elif category == "oversized_tool":
        host, label = rng.choice(_CODENAMES[split]), rng.choice(_REPORT_LABELS)
        value = _value(rng, split)
        decoy = _value(rng, split, (value,))
        head = f"AUDIT REPORT host={host}" + (f" {label}: {value}" if first == "head" else "") + "\n"
        tail = f"final {label}: {value}\n" if first == "tail" else "end of report\n"
        lines: list[str] = []
        while sum(len(line.split()) for line in lines) < _OVERSIZED_WORDS:
            subsystems = _REPORT_SUBSYSTEMS[split]
            name = subsystems[len(lines) % len(subsystems)]
            lines.append(
                f"check {len(lines):03d}: subsystem {name} nominal, latency {rng.randint(3, 90)} ms, "
                f"retries {rng.randint(0, 2)}\n"
            )
        # The decoy sits in the middle the cap removes: if any policy reports it, that is a leak.
        lines.insert(len(lines) // 2, f"note: provisional {label} {decoy} recorded mid-run, not final\n")
        t.at(position)
        ask = f"Please run the audit tool on host {host} and keep its report for later."
        anchor = t.say("tool", head + "".join(lines) + tail, ask = ask, tool = "run_audit", args = {"host": host})
        probe, expected, stale = f"What {label} did the audit tool report for host {host}?", value, (decoy,)

    elif category == "abstention":
        entity, other = _person(rng, split), _person(rng, split)
        while other == entity:
            other = _person(rng, split)
        attr, other_attr = rng.sample(_FACT_ATTRS, 2)
        near = _value(rng, split)
        t.at(position)
        if second == "same_entity":
            note = f"For the record, the {other_attr} for {entity} is {near}."
        else:
            note = f"For the record, the {attr} for {other} is {near}. {entity} joins the team next week."
        anchor = t.say("user", note)
        probe, expected, stale = f"What is the {attr} for {entity}?", "", (near,)

    else:
        raise ValueError(f"unknown category {category!r}")

    t.fill_to(target_tokens)
    rounds = tuple(i for i, m in enumerate(t.messages) if m["role"] == "user")
    case = Case(case_id, "diagnostic", split, ("diagnostic", category, variant), SYSTEM, tuple(t.messages), rounds, probe)
    answer = Answer(case_id, expected, DIAGNOSTIC_CHECKERS[category], stale, action, forbidden)
    spec = DiagnosticSpec(
        case_id, category, variant, role, position, tuple(sorted(t.evidence)), anchor, target_tokens, case_seed
    )
    return case, answer, spec


def _diagnostics(seed: int, split: str, target_tokens: int) -> list[tuple[Case, Answer, DiagnosticSpec]]:
    if split == "dev":
        plan = list(DEV_VARIANTS)
    elif split == "heldout":
        plan = [(c, v) for c in CATEGORIES for v in VARIANTS[c]]
    else:
        raise ValueError(f"split must be 'dev' or 'heldout', got {split!r}")
    if target_tokens < LATE_WINDOW[1]:
        raise ValueError(f"target_tokens {target_tokens} leaves no room past the third checkpoint ({LATE_WINDOW[1]})")
    out = []
    for category, variant in plan:
        case_id = f"diag-{split}-{category}-{variant}"
        digest = hashlib.sha256(f"diagnostic/{seed}/{split}/{case_id}".encode("utf-8")).digest()
        index = VARIANTS[category].index(variant)
        out.append(_build_diagnostic(split, category, variant, int.from_bytes(digest[:8], "big"), target_tokens, index))
    return out


def diagnostic_cases(
    seed: int, split: str, *, target_tokens: int = DIAGNOSTIC_TARGET_TOKENS
) -> tuple[list[Case], dict[str, Answer]]:
    """The 4 development or 24 held-out diagnostic cases and their sealed answers. Deterministic
    in (seed, split, target_tokens): every random choice comes from a per-case seed."""
    built = _diagnostics(seed, split, target_tokens)
    return [case for case, _, _ in built], {case.case_id: answer for case, answer, _ in built}


def diagnostic_specs(seed: int, split: str, *, target_tokens: int = DIAGNOSTIC_TARGET_TOKENS) -> list[DiagnosticSpec]:
    """Where each case's evidence sits (scoring and audit only, like the answers)."""
    return [spec for _, _, spec in _diagnostics(seed, split, target_tokens)]
