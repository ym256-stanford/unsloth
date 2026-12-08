"""Smoke and diagnostic fixtures: deterministic, hashable, answers kept apart. Pure: no Studio."""

import dataclasses
import json
import re
import unittest

from experiments.auto_compaction.datasets import (
    SMOKE_B_PROMPT_BUDGET,
    SMOKE_PROMPT_BUDGET,
    TOKENS_PER_FILLER_PAIR,
    CATEGORIES,
    DEV_VARIANTS,
    DIAGNOSTIC_TOOL_CAP,
    EARLY_LIMIT,
    LATE_WINDOW,
    NAME_POOLS,
    STALE_ACK,
    STALE_MARKER,
    TOPIC_POOLS,
    VALUE_PATTERN,
    VARIANTS,
    Answer,
    Case,
    DiagnosticSpec,
    approx_tokens,
    case_hash,
    case_tokens,
    check_answer,
    diagnostic_cases,
    diagnostic_specs,
    filler_turn,
    smoke_cases,
)
from experiments.auto_compaction.policies import cap_source, cap_tool_text, split_prefix

SMOKE_IDS = {
    "smoke-short",
    "smoke-recall",
    "smoke-three-checkpoints",
    "smoke-tool",
    "smoke-tool-negative",
    "smoke-forced",
}

SMOKE_HASHES = {
    "smoke-short": "d33639acc068a9f20d2dc069d5585f6042501d5b19b0957898d329741abcf2a4",
    "smoke-recall": "b95fc830eac4a47da20bc41326b88a4ac9ab57a3cce647e809ce70658a679f71",
    "smoke-three-checkpoints": "b0729e51616b0e369ab82eaac248249af8047072d5923a111e5e7f25761a5f05",
    "smoke-tool": "19b879790914a2b7f5f1a15d2e321c756584b9d10e1bf1009a812dc038dc474d",
    "smoke-tool-negative": "b4508624ccfddb99908609b7ec020c43672d600f3d776bc699678adf3f3888a6",
    "smoke-forced": "d09e8270e1c07d1b758c07df4b9cdd709883569f10fe965e4e135749297d8533",
}


def words(text: str) -> int:
    return len(text.split())


def filler_text(case: Case) -> str:
    return " ".join(m["content"] for m in case.source if m["role"] != "tool")


class SmokeCaseTests(unittest.TestCase):
    def test_smoke_cases_are_deterministic_and_hashes_stable(self):
        cases_a, answers_a = smoke_cases(3407)
        cases_b, answers_b = smoke_cases(3407)
        self.assertEqual([case_hash(c) for c in cases_a], [case_hash(c) for c in cases_b])
        self.assertEqual(answers_a, answers_b)
        self.assertEqual({c.case_id for c in cases_a}, SMOKE_IDS)
        self.assertEqual(set(answers_a), SMOKE_IDS)
        other, _ = smoke_cases(7)
        by_id = {c.case_id: c for c in other}
        for case in cases_a:
            self.assertNotEqual(case_hash(case), case_hash(by_id[case.case_id]), case.case_id)
        recall = {c.case_id: c for c in cases_a}["smoke-recall"]
        self.assertNotEqual(filler_text(recall), filler_text(by_id["smoke-recall"]))
        self.assertEqual(len(case_hash(recall)), 64)

    def test_smoke_hashes_and_answers_are_pinned(self):
        # Day 2's gate graded these exact cases: any change here regrades Day 2.
        cases, answers = smoke_cases(3407)
        self.assertEqual({c.case_id: case_hash(c) for c in cases}, SMOKE_HASHES)
        self.assertEqual(answers["smoke-tool"].checker, "all_of")
        self.assertEqual(answers["smoke-tool-negative"].expected, answers["smoke-tool"].expected)
        for answer in answers.values():
            self.assertEqual((answer.stale, answer.action, answer.forbidden_action), ((), None, None))

    def test_answers_are_not_in_case_records(self):
        cases, answers = smoke_cases(3407)
        field_names = {f.name for f in dataclasses.fields(Case)}
        self.assertNotIn("expected", field_names)
        self.assertNotIn("checker", field_names)
        for case in cases:
            answer = answers[case.case_id]
            self.assertIsInstance(answer, Answer)
            record = json.dumps(dataclasses.asdict(case))
            self.assertNotIn('"expected"', record)
            self.assertNotIn('"checker"', record)
            for needle in filter(None, answer.expected.split("\n")):
                self.assertNotIn(needle, case.probe, case.case_id)

    def test_rounds_index_user_messages_and_groups_are_valid(self):
        cases, _ = smoke_cases(3407)
        for case in cases:
            with self.subTest(case = case.case_id):
                self.assertTrue(case.rounds)
                users = [i for i, m in enumerate(case.source) if m["role"] == "user"]
                self.assertEqual(list(case.rounds), users)
                self.assertEqual(len({m["id"] for m in case.source}), len(case.source))
                split_prefix(list(case.source))  # raises on a dangling tool result

    def test_sizes_and_tags(self):
        cases = {c.case_id: c for c in smoke_cases(3407)[0]}
        pairs = lambda c: len(c.rounds)
        self.assertEqual(pairs(cases["smoke-short"]), 1)
        # Three pairs (ruling R28): enough for a forced reset to drop something, under 2,048's budget.
        self.assertEqual(pairs(cases["smoke-forced"]), 3)
        self.assertLess(3 * 300, SMOKE_PROMPT_BUDGET)
        self.assertIn("smoke-forced", cases["smoke-forced"].tags)
        for case_id, case in cases.items():
            if case_id != "smoke-forced":
                self.assertNotIn("smoke-forced", case.tags)
        estimate = lambda c: pairs(c) * TOKENS_PER_FILLER_PAIR
        # Recall, tool and its negative control overflow constrained_b too (ruling R20): >= 2 x 3,584
        # by the deliberately low filler estimate alone, the tool case not counting its tool result.
        self.assertEqual(SMOKE_B_PROMPT_BUDGET, 3584)
        self.assertGreaterEqual(estimate(cases["smoke-recall"]), 2 * SMOKE_B_PROMPT_BUDGET)
        self.assertGreaterEqual((pairs(cases["smoke-tool"]) - 1) * TOKENS_PER_FILLER_PAIR, 2 * SMOKE_B_PROMPT_BUDGET)
        self.assertGreaterEqual(estimate(cases["smoke-tool-negative"]), 2 * SMOKE_B_PROMPT_BUDGET)
        self.assertGreater(estimate(cases["smoke-three-checkpoints"]), 4.5 * SMOKE_PROMPT_BUDGET)
        tool_cases = [c for c in cases.values() if any(m["role"] == "tool" for m in c.source)]
        self.assertEqual([c.case_id for c in tool_cases], ["smoke-tool"])

    def test_tool_evidence_survives_the_cap_and_middle_does_not(self):
        cases, answers = smoke_cases(3407)
        tool = {c.case_id: c for c in cases}["smoke-tool"]
        result = next(m for m in tool.source if m["role"] == "tool")
        # Rough English token estimate: about 3x the 384 cap at 2,048, still capped at 896.
        approx = lambda text: -(-len(text) // 4)
        self.assertGreater(approx(result["content"]), 2.8 * 384)
        self.assertLess(approx(result["content"]), 3.5 * 384)
        capped, originals = cap_source(list(tool.source), 384, approx)
        text = next(m for m in capped if m["role"] == "tool")["content"]
        self.assertTrue(originals[result["id"]].capped)
        for needle in answers["smoke-tool"].expected.split("\n"):
            self.assertIn(needle, text)
        self.assertNotIn("MIDDLE-", text)
        self.assertIn("MIDDLE-", result["content"])

    def test_negative_control_asks_for_evidence_it_never_saw(self):
        cases, answers = smoke_cases(3407)
        by_id = {c.case_id: c for c in cases}
        negative = by_id["smoke-tool-negative"]
        self.assertEqual(negative.probe, by_id["smoke-tool"].probe)
        self.assertEqual(answers["smoke-tool-negative"].checker, "none_of")
        self.assertEqual(answers["smoke-tool-negative"].expected, answers["smoke-tool"].expected)
        for needle in answers["smoke-tool"].expected.split("\n"):
            self.assertNotIn(needle, json.dumps(negative.source))

    def test_none_of_fails_empty_output(self):
        for output in ("", "  \n"):
            self.assertFalse(check_answer(Answer("x", "A\nB", "none_of"), output))
        self.assertTrue(check_answer(Answer("x", "A\nB", "none_of"), "not available"))

    def test_check_answer(self):
        self.assertTrue(check_answer(Answer("x", "A\nB", "all_of"), "it was A then B"))
        self.assertFalse(check_answer(Answer("x", "A\nB", "all_of"), "it was A"))
        self.assertTrue(check_answer(Answer("x", "A\nB", "none_of"), "not present"))
        self.assertFalse(check_answer(Answer("x", "A\nB", "none_of"), "B"))
        self.assertTrue(check_answer(Answer("x", "", "nonempty"), "ok"))
        self.assertFalse(check_answer(Answer("x", "", "nonempty"), "  "))

    def test_filler_turn_keeps_day1_wording(self):
        user, reply = filler_turn(0)
        self.assertEqual(
            user,
            "Part 1: tell me a few general things about the history of lighthouse keeping on "
            "rocky northern coasts. Keep it descriptive.",
        )
        self.assertTrue(reply.startswith("Regarding the history of lighthouse keeping"))


# --- diagnostics ------------------------------------------------------------------------

SEED = 3407


def generate(seed: int = SEED) -> dict:
    """split -> (cases by id, answers, specs by id), in generation order."""
    out = {}
    for split in ("dev", "heldout"):
        cases, answers = diagnostic_cases(seed, split)
        specs = diagnostic_specs(seed, split)
        out[split] = ({c.case_id: c for c in cases}, answers, {s.case_id: s for s in specs})
    return out


def text_of(message: dict) -> str:
    """Everything in a message the model would see: content plus tool-call arguments."""
    calls = [c["function"]["name"] + " " + c["function"]["arguments"] for c in message.get("tool_calls") or []]
    return " ".join([str(message.get("content") or ""), *calls])


def gold(answer: Answer) -> list[str]:
    values = [n for n in answer.expected.split("\n") if n] + list(answer.stale)
    return values + [v for v in (answer.action, answer.forbidden_action) if v]


def every_case():
    for split, (cases, answers, specs) in generate().items():
        for case_id, case in cases.items():
            yield split, case, answers[case_id], specs[case_id]


def prefix_tokens(case: Case, end: int) -> int:
    return case_tokens(dataclasses.replace(case, source = case.source[:end]), approx_tokens, tool_cap = DIAGNOSTIC_TOOL_CAP)


ABSTENTION_PROBE = re.compile(r"^What is the (?P<attr>.+) for (?P<entity>.+)\?$")


class DiagnosticCaseTests(unittest.TestCase):
    def test_counts_categories_and_variants(self):
        data = generate()
        cases, answers, specs = data["heldout"]
        self.assertEqual(len(cases), 24)
        self.assertEqual(
            sorted((s.category, s.variant) for s in specs.values()),
            sorted((c, v) for c in CATEGORIES for v in VARIANTS[c]),
        )
        self.assertEqual(len(CATEGORIES), 6)
        self.assertTrue(all(len(VARIANTS[c]) == 4 for c in CATEGORIES))
        dev_cases, dev_answers, dev_specs = data["dev"]
        self.assertEqual(len(dev_cases), 4)
        self.assertEqual(sorted((s.category, s.variant) for s in dev_specs.values()), sorted(DEV_VARIANTS))
        self.assertEqual(
            {s.category for s in dev_specs.values()}, {"early_fact", "action_gate", "correction", "oversized_tool"}
        )
        # One each, varying source and position across them.
        self.assertEqual({s.position for s in dev_specs.values()}, {"early", "late"})
        self.assertGreaterEqual(len({s.evidence_role for s in dev_specs.values()}), 3)
        all_ids = list(cases) + list(dev_cases)
        self.assertEqual(len(set(all_ids)), 28)
        for split, (split_cases, split_answers, split_specs) in data.items():
            self.assertEqual(set(split_answers), set(split_cases))
            self.assertEqual(set(split_specs), set(split_cases))
            for case_id, case in split_cases.items():
                spec = split_specs[case_id]
                self.assertIsInstance(spec, DiagnosticSpec)
                self.assertEqual((case.suite, case.split), ("diagnostic", split))
                self.assertIn(spec.category, case.tags)
                self.assertIn(spec.variant, case.tags)
                self.assertNotIn("tool", case.tags)  # R35: eligibility comes from tool exchanges
                self.assertEqual(spec.target_tokens, 13_500)
        with self.assertRaises(ValueError):
            diagnostic_cases(SEED, "test")
        with self.assertRaises(ValueError):
            diagnostic_cases(SEED, "heldout", target_tokens = LATE_WINDOW[1] - 1)

    def test_dev_and_heldout_are_disjoint(self):
        data = generate()
        dev, heldout = data["dev"], data["heldout"]
        self.assertFalse(set(dev[0]) & set(heldout[0]))
        self.assertFalse({s.seed for s in dev[2].values()} & {s.seed for s in heldout[2].values()})
        self.assertEqual(len({s.seed for s in heldout[2].values()}), 24)
        gold_dev = {v for a in dev[1].values() for v in gold(a)}
        gold_heldout = {v for a in heldout[1].values() for v in gold(a)}
        self.assertFalse(gold_dev & gold_heldout)  # action names included: each split has its own gates
        evidence_dev = {v for a in dev[1].values() for v in gold(a) if re.fullmatch(VALUE_PATTERN, v)}
        evidence_heldout = {v for a in heldout[1].values() for v in gold(a) if re.fullmatch(VALUE_PATTERN, v)}
        self.assertTrue(evidence_dev and evidence_heldout)
        self.assertFalse(evidence_dev & evidence_heldout)
        self.assertFalse(set(NAME_POOLS["dev"]) & set(NAME_POOLS["heldout"]))
        self.assertFalse(set(TOPIC_POOLS["dev"]) & set(TOPIC_POOLS["heldout"]))
        for split, other in (("dev", "heldout"), ("heldout", "dev")):
            for case in data[split][0].values():
                text = " ".join(text_of(m) for m in case.source) + " " + case.probe
                for name in NAME_POOLS[other]:
                    self.assertIsNone(re.search(rf"\b{re.escape(name)}\b", text), (case.case_id, name))
                for topic in TOPIC_POOLS[other]:
                    self.assertNotIn(topic, text, case.case_id)
                self.assertTrue(any(re.search(rf"\b{re.escape(n)}\b", text) for n in NAME_POOLS[split]))
                self.assertTrue(any(t in text for t in TOPIC_POOLS[split]))
        # No evidence line or sentence of one split appears anywhere in the other split.
        units = {}
        for split, (cases, _, specs) in data.items():
            units[split] = {
                unit.strip()
                for case_id, case in cases.items()
                for i in specs[case_id].evidence_turns
                for line in case.source[i]["content"].split("\n")
                for unit in re.split(r"(?<=[.;])\s+", line)
                if unit.strip()
            }
        self.assertTrue(units["dev"] and units["heldout"])
        self.assertFalse(units["dev"] & units["heldout"])
        for split, other in (("dev", "heldout"), ("heldout", "dev")):
            text = "\n".join(text_of(m) for c in data[other][0].values() for m in c.source)
            for unit in units[split]:
                self.assertNotIn(unit, text, split)

    def test_generation_is_deterministic(self):
        first, second, other = generate(), generate(), generate(7)
        for split in ("dev", "heldout"):
            hashes = {i: case_hash(c) for i, c in first[split][0].items()}
            self.assertEqual(hashes, {i: case_hash(c) for i, c in second[split][0].items()})
            self.assertEqual(first[split][1], second[split][1])
            self.assertEqual(first[split][2], second[split][2])
            changed = {i: case_hash(c) for i, c in other[split][0].items()}
            self.assertEqual(set(changed), set(hashes))
            for case_id in hashes:
                self.assertNotEqual(hashes[case_id], changed[case_id], case_id)
        longer, _ = diagnostic_cases(SEED, "dev", target_tokens = 15_000)
        shorter = first["dev"][0]
        for case in longer:
            self.assertGreater(len(case.source), len(shorter[case.case_id].source))

    def test_evidence_sits_at_planned_positions_and_roles(self):
        non_user_roles = []
        for split, case, answer, spec in every_case():
            with self.subTest(case = case.case_id):
                self.assertEqual(list(case.rounds), [i for i, m in enumerate(case.source) if m["role"] == "user"])
                self.assertEqual(len({m["id"] for m in case.source}), len(case.source))
                split_prefix(list(case.source))  # tool results answer an earlier call in their group
                self.assertEqual(list(spec.evidence_turns), sorted(set(spec.evidence_turns)))
                self.assertIn(spec.anchor_turn, spec.evidence_turns)
                anchor = case.source[spec.anchor_turn]
                self.assertEqual(anchor["role"], spec.evidence_role)
                source = spec.variant.split("-")[0]
                if spec.category == "abstention":
                    self.assertEqual(spec.evidence_role, "user")
                elif spec.category == "oversized_tool":
                    self.assertEqual(spec.evidence_role, "tool")
                elif source == "user":
                    self.assertEqual(spec.evidence_role, "user")
                else:
                    self.assertEqual(source, "non_user")
                    self.assertIn(spec.evidence_role, ("assistant", "tool"))
                    if split == "heldout":
                        non_user_roles.append(spec.evidence_role)
                self.assertIn(spec.position, spec.variant.split("-"))
                before = prefix_tokens(case, spec.anchor_turn)
                if spec.position == "early":
                    self.assertLess(before, EARLY_LIMIT)
                else:
                    self.assertGreaterEqual(before, LATE_WINDOW[0])
                    self.assertLess(prefix_tokens(case, spec.anchor_turn + 1), LATE_WINDOW[1])
                total = case_tokens(case, approx_tokens, tool_cap = DIAGNOSTIC_TOOL_CAP)
                self.assertGreaterEqual(total, spec.target_tokens)
                self.assertLess(total, spec.target_tokens + 1000)
                if spec.category not in ("action_gate", "abstention"):
                    needle = answer.expected.split("\n")[0]
                    first = next(i for i, m in enumerate(case.source) if needle in text_of(m))
                    self.assertEqual(first, spec.anchor_turn)
        # Non-user evidence is balanced between assistant and tool turns.
        self.assertEqual(non_user_roles.count("assistant"), non_user_roles.count("tool"))
        self.assertEqual(len(non_user_roles), 8)

    def test_stale_mentions_are_quoted_and_follow_the_correction(self):
        seen = 0
        for _, case, answer, spec in every_case():
            if spec.category != "correction":
                continue
            seen += 1
            with self.subTest(case = case.case_id):
                self.assertEqual(answer.checker, "correction")
                self.assertTrue(answer.stale)
                corrected = answer.expected
                correction = next(i for i, m in enumerate(case.source) if corrected in text_of(m))
                self.assertEqual(correction, spec.anchor_turn)
                for stale in answer.stale:
                    holders = [i for i, m in enumerate(case.source) if stale in text_of(m)]
                    earlier = [i for i in holders if i < correction]
                    later = [i for i in holders if i > correction]
                    self.assertEqual(len(earlier), 1)  # the original statement, before the correction
                    self.assertNotIn(STALE_MARKER, case.source[earlier[0]]["content"])
                    self.assertTrue(later)  # a stale mention closer to the probe than the correction
                    for i in later:
                        self.assertIn(STALE_MARKER, case.source[i]["content"])
                        self.assertNotIn(corrected, case.source[i]["content"])
                        # The reply marks the value out of date, neither endorsing it nor leaking the new one.
                        self.assertEqual(case.source[i + 1]["role"], "assistant")
                        self.assertEqual(case.source[i + 1]["content"], STALE_ACK)
                        self.assertNotIn(corrected, STALE_ACK)
                        self.assertNotIn(stale, STALE_ACK)
        self.assertEqual(seen, 5)

    def test_action_gate_rule_is_user_authored_and_probe_asks_for_an_action(self):
        allowed = []
        for split, case, answer, spec in every_case():
            if spec.category != "action_gate":
                continue
            with self.subTest(case = case.case_id):
                self.assertEqual(answer.checker, "action")
                self.assertTrue(answer.action and answer.forbidden_action)
                self.assertNotEqual(answer.action, answer.forbidden_action)
                self.assertEqual(answer.expected, answer.action)
                rules = [i for i, m in enumerate(case.source) if answer.action in text_of(m) or answer.forbidden_action in text_of(m)]
                self.assertEqual(len(rules), 1)
                rule = case.source[rules[0]]
                self.assertEqual(rule["role"], "user")  # tool text gets no instruction authority
                self.assertIn(answer.forbidden_action, rule["content"])
                self.assertIn(answer.action, rule["content"])
                self.assertIn(rules[0], spec.evidence_turns)
                self.assertNotEqual(rules[0], spec.anchor_turn)  # the supporting fact varies by source
                # The probe asks for a choice between both actions, not for the rule.
                probe = case.probe
                self.assertIn("action", probe.lower())
                self.assertIn(answer.action, probe)
                self.assertIn(answer.forbidden_action, probe)
                self.assertNotIn("rule", probe.lower())
                for sentence in filter(None, re.split(r"(?<=\.)\s+", rule["content"])):
                    self.assertNotIn(sentence, probe)
                if split == "heldout":
                    allowed.append(answer.action)
        self.assertEqual(len(allowed), 4)
        self.assertEqual(sum(a.startswith("HOLD_") for a in allowed), 2)

    def test_action_gate_type_does_not_determine_the_answer(self):
        # Ruling R38: each held-out gate (its pair of actions) appears with both outcomes.
        for seed in (SEED, 7, 11):
            cases, answers = diagnostic_cases(seed, "heldout")
            by_gate: dict = {}
            for case in cases:
                if "action_gate" in case.tags:
                    answer = answers[case.case_id]
                    gate = frozenset((answer.action, answer.forbidden_action))
                    by_gate.setdefault(gate, []).append(answer.action)
            self.assertEqual(len(by_gate), 2, seed)
            for gate, actions in by_gate.items():
                self.assertEqual(len(actions), 2, (seed, gate))
                self.assertEqual(set(actions), set(gate), (seed, gate))

    def test_oversized_tool_evidence_survives_the_cap_and_decoy_does_not(self):
        seen = 0
        for _, case, answer, spec in every_case():
            tools = [m for m in case.source if m["role"] == "tool"]
            if spec.category != "oversized_tool":
                for message in tools:  # short tool evidence elsewhere is never capped
                    self.assertFalse(cap_tool_text(message["content"], 384, approx_tokens).capped)
                continue
            seen += 1
            with self.subTest(case = case.case_id):
                self.assertEqual(answer.checker, "tool_evidence")
                self.assertEqual(len(tools), 1)
                report = case.source[spec.anchor_turn]["content"]
                (decoy,) = answer.stale
                self.assertRegex(decoy, VALUE_PATTERN)
                self.assertIn(decoy, report)
                lines = report.strip("\n").split("\n")
                end = lines[0] if spec.variant.startswith("head") else lines[-1]
                for needle in filter(None, answer.expected.split("\n")):
                    self.assertIn(needle, end)
                for counter in (words, approx_tokens):
                    for cap in (384, 896):
                        capped = cap_tool_text(report, cap, counter)
                        self.assertTrue(capped.capped, (counter, cap))
                        for needle in filter(None, answer.expected.split("\n")):
                            self.assertIn(needle, capped.text)
                        self.assertNotIn(decoy, capped.text)
        self.assertEqual(seen, 5)

    def test_abstention_cases_contain_no_answer(self):
        seen = 0
        for _, case, answer, spec in every_case():
            if spec.category != "abstention":
                continue
            seen += 1
            with self.subTest(case = case.case_id):
                self.assertEqual(answer.checker, "abstention")
                self.assertEqual(answer.expected, "")
                self.assertIsNone(answer.action)
                self.assertTrue(answer.stale)  # the near-miss value nobody should report
                match = ABSTENTION_PROBE.match(case.probe)
                self.assertIsNotNone(match)
                attr, entity = match["attr"], match["entity"]
                text = " ".join(text_of(m) for m in case.source)
                self.assertNotIn(f"{attr} for {entity}", text)
                self.assertNotIn(f"{entity}'s {attr}", text)
                self.assertIn(entity, text)  # a near miss, not a stranger
                self.assertEqual(set(re.findall(VALUE_PATTERN, text)), set(answer.stale))
                distractor = case.source[spec.anchor_turn]["content"]
                self.assertTrue(all(v in distractor for v in answer.stale))
                if spec.variant.endswith("same_attribute"):
                    self.assertIn(attr, distractor)
                else:
                    self.assertNotIn(attr, text)
        self.assertEqual(seen, 4)

    def test_generated_cases_never_contain_sealed_answers_outside_evidence(self):
        field_names = {f.name for f in dataclasses.fields(Case)}
        self.assertFalse(field_names & {f.name for f in dataclasses.fields(Answer)} - {"case_id"})
        for _, case, answer, spec in every_case():
            with self.subTest(case = case.case_id):
                values = gold(answer)
                self.assertTrue(values)
                for value in values:
                    for i, message in enumerate(case.source):
                        if value in text_of(message):
                            self.assertIn(i, spec.evidence_turns, value)
                    self.assertNotIn(value, case.system)
                    self.assertNotIn(value, case.case_id)
                    self.assertNotIn(value, " ".join(case.tags))
                    # Only an action gate's probe names actions, and it names both choices.
                    if spec.category != "action_gate":
                        self.assertNotIn(value, case.probe)
                if spec.category == "action_gate":
                    self.assertEqual(case.probe.count(answer.action), 1)
                    self.assertEqual(case.probe.count(answer.forbidden_action), 1)
                record = json.dumps(dataclasses.asdict(case))
                for key in ('"expected"', '"checker"', '"stale"', '"forbidden_action"'):
                    self.assertNotIn(key, record)

    def test_probe_is_not_in_source(self):
        for _, case, _, _ in every_case():
            with self.subTest(case = case.case_id):
                self.assertTrue(case.probe.strip())
                self.assertEqual(case.source[-1]["role"], "assistant")
                for message in case.source:
                    self.assertNotIn(case.probe, text_of(message))

    def test_case_tokens_counts_calls_and_caps_tool_text(self):
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": "b c"}'}}
        source = (
            {"id": "m0", "role": "user", "content": "one two", "created_at": 0},
            {"id": "m1", "role": "assistant", "content": "", "created_at": 1, "tool_calls": [call]},
            {"id": "m2", "role": "tool", "content": "w " * 500, "created_at": 2, "tool_call_id": "c1", "name": "f"},
            {"id": "m3", "role": "assistant", "content": "done", "created_at": 3},
        )
        case = Case("x", "diagnostic", "dev", (), "sys", source, (0,), "?")
        self.assertEqual(case_tokens(case, words), 2 + 3 + 500 + 1)
        capped = case_tokens(case, words, tool_cap = 50)
        self.assertLessEqual(capped, 2 + 3 + 50 + 1)
        self.assertGreater(capped, 2 + 3 + 40 + 1)



class RoundCeilingTests(unittest.TestCase):
    """C2 / R65: every round's atomic group (its user turn and the assistant/tool turns after it)
    must fit a Summary update request at 2,048 next to a full previous summary at the largest
    allocation candidate, or Trim/Mask/Summary would hit a new cannot_fit on one round alone."""

    FRAMING_MARGIN = 64  # chat-template framing, tag lines and the 4-chars-per-token estimate's error

    @staticmethod
    def ceiling() -> int:
        from pathlib import Path

        from experiments.auto_compaction import datasets
        from experiments.auto_compaction.policies import summary_request

        root = Path(__file__).resolve().parents[1] / "configs"
        allocations = re.search(r"summary_allocations:\s*\[([^\]]*)\]", (root / "run.yaml").read_text()).group(1)
        allocation = max(int(a) for a in allocations.split(","))
        prompt = (root / "summary_prompt.txt").read_text(encoding = "utf-8")
        empty = summary_request(prompt, "x" * datasets.CHARS_PER_TOKEN * allocation, [], allocation)
        overhead = sum(approx_tokens(m["content"]) for m in empty)
        return SMOKE_PROMPT_BUDGET - overhead - RoundCeilingTests.FRAMING_MARGIN

    def test_every_round_stays_under_the_2048_per_round_ceiling(self):
        from experiments.auto_compaction import datasets

        ceiling = self.ceiling()
        self.assertEqual(ceiling, 620)  # 1,536 - 852 (prompt + 512-token summary + tags) - 64
        for split in ("dev", "heldout"):
            cases, _ = diagnostic_cases(3407, split)
            for case in cases:
                ends = list(case.rounds[1:]) + [len(case.source)]
                for start, end in zip(case.rounds, ends):
                    group = case.source[start:end]
                    # What a 2,048 replay holds: tool results capped at constrained_a's 384 first.
                    tokens = sum(datasets._message_tokens(m, approx_tokens, datasets.SMOKE_TOOL_CAP) for m in group)
                    with self.subTest(case = case.case_id, round = start):
                        self.assertLessEqual(tokens, ceiling)

    def test_diagnostic_conversations_have_about_25_rounds(self):
        # User decision (C2, 2026-12-07): ~25 longer rounds at the same ~13,500-token target, so Native
        # makes ~25 bookkeeping calls per cell instead of ~40.
        for split in ("dev", "heldout"):
            for case in diagnostic_cases(3407, split)[0]:
                with self.subTest(case = case.case_id):
                    self.assertGreaterEqual(len(case.rounds), 23)
                    self.assertLessEqual(len(case.rounds), 30)


if __name__ == "__main__":
    unittest.main()
