"""Smoke fixtures: deterministic, hashable, answers kept apart. Pure: no Studio."""

import dataclasses
import json
import unittest

from experiments.auto_compaction.datasets import (
    SMOKE_B_PROMPT_BUDGET,
    SMOKE_PROMPT_BUDGET,
    TOKENS_PER_FILLER_PAIR,
    Answer,
    Case,
    case_hash,
    check_answer,
    filler_turn,
    smoke_cases,
)
from experiments.auto_compaction.policies import cap_source, split_prefix

SMOKE_IDS = {
    "smoke-short",
    "smoke-recall",
    "smoke-three-checkpoints",
    "smoke-tool",
    "smoke-tool-negative",
    "smoke-forced",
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


if __name__ == "__main__":
    unittest.main()
