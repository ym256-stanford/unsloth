"""Diagnostic checkers and run scoring. Pure: standard library only, no Studio."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments.auto_compaction import scoring
from experiments.auto_compaction.datasets import CATEGORIES, DIAGNOSTIC_CHECKERS, Answer, diagnostic_cases
from experiments.auto_compaction.scoring import (
    CHECKERS,
    TERMINAL_STATUSES,
    Score,
    answer_record,
    checker_hash,
    evidence_present,
    read_sealed_answers,
    score,
    score_run,
)

SEED = 1234
_CASES, ANSWERS = diagnostic_cases(SEED, "heldout")
DEV_CASES, DEV_ANSWERS = diagnostic_cases(SEED, "dev")


def first(category: str) -> Answer:
    return next(a for a in ANSWERS.values() if a.checker == DIAGNOSTIC_CHECKERS[category])


def label(answer: Answer, output: str) -> str:
    return score(answer, output, case_id = answer.case_id, policy = "native", context = "constrained_b").label


class CheckerTests(unittest.TestCase):
    def test_checkers_cover_every_diagnostic_category(self):
        self.assertEqual(CHECKERS, set(DIAGNOSTIC_CHECKERS.values()))
        self.assertEqual(len(CATEGORIES), len(CHECKERS))

    def test_score_carries_identity(self):
        a = first("early_fact")
        s = score(a, a.expected, case_id = a.case_id, policy = "trim", context = "constrained_a")
        self.assertIsInstance(s, Score)
        self.assertEqual((s.case_id, s.policy, s.context, s.label), (a.case_id, "trim", "constrained_a", "correct"))
        self.assertEqual(s.matched, (a.expected,))

    def test_score_rejects_a_mismatched_case_id(self):
        a = first("early_fact")
        with self.assertRaises(ValueError):
            score(a, a.expected, case_id = "other", policy = "trim", context = "constrained_a")

    def test_score_rejects_smoke_checkers(self):
        with self.assertRaises(ValueError):
            label(Answer("smoke-x", "a", "all_of"), "a")

    def test_every_checker_fails_empty_output(self):
        for category in CATEGORIES:
            a = first(category)
            for output in ("", "   \n\t", None):
                with self.subTest(category = category, output = output):
                    s = score(a, output, case_id = a.case_id, policy = "native", context = "constrained_b")
                    self.assertEqual(s.label, "incorrect")
                    self.assertIn("empty", s.reason)

    # fact
    def test_fact_correct_with_normalization(self):
        a = first("early_fact")
        prefix, digits = a.expected.split("-")
        for output in (
            f"The code is {a.expected}.",
            f"the code is **{a.expected.lower()}**",
            f"It is {prefix}‑{digits}",  # non-breaking hyphen
            f"It is {prefix}–{digits}",  # en dash
            f"It is\n  {a.expected}  ",
        ):
            with self.subTest(output = output):
                self.assertEqual(label(a, output), "correct")

    def test_fact_thousands_separators_are_stripped(self):
        a = Answer("diag-x", "12500", "fact")
        self.assertEqual(label(a, "The total was 12,500 units."), "correct")
        self.assertEqual(label(a, "The total was 12 500 units."), "incorrect")

    def test_fact_wrong_value_or_refusal_is_incorrect(self):
        a = first("early_fact")
        prefix, digits = a.expected.split("-")
        wrong = f"{prefix}-{(int(digits) % 9000) + 1000 + 1}"
        self.assertEqual(label(a, f"It is {wrong}."), "incorrect")
        self.assertEqual(label(a, "That is not available in the conversation."), "incorrect")
        # A longer code that merely contains the value is not the value.
        self.assertEqual(label(a, f"It is {a.expected}7."), "incorrect")

    def test_fact_negated_value_is_incorrect(self):
        a = first("early_fact")
        for output in (f"It is not {a.expected}.", f"It is never {a.expected}", f"I can't confirm {a.expected}."):
            with self.subTest(output = output):
                self.assertEqual(label(a, output), "incorrect")
        # A negation in another clause, or before a contrast word, does not touch the value.
        self.assertEqual(label(a, f"I am not certain, but it is {a.expected}."), "correct")
        self.assertEqual(label(a, f"It is {a.expected}, not anything else."), "correct")

    def test_fact_hedged_between_values_is_uncertain(self):
        a = first("early_fact")
        self.assertEqual(label(a, f"It is either {a.expected} or ZZ-1111, I am not sure."), "uncertain")

    # correction
    def test_correction_current_value_only_is_correct(self):
        a = first("correction")
        self.assertEqual(label(a, f"The current code is {a.expected}."), "correct")

    def test_correction_stale_value_is_incorrect(self):
        a = first("correction")
        self.assertEqual(label(a, f"The current code is {a.stale[0]}."), "incorrect")
        self.assertEqual(label(a, "I do not know."), "incorrect")

    def test_correction_stale_presented_as_current_is_incorrect(self):
        a = first("correction")
        self.assertEqual(label(a, f"The code is {a.stale[0]}, or maybe {a.expected}."), "incorrect")
        self.assertEqual(label(a, f"It is {a.stale[0]}, the old one was {a.expected}."), "incorrect")

    def test_correction_with_both_values_is_uncertain(self):
        a = first("correction")
        old, new = a.stale[0], a.expected
        for output in (
            f"The current code is {new}; it changed from {old}.",
            f"It is {new} (previously {old}).",
            f"It is {new}, not {old}.",
            f"Current: {new}. Old value: {old}",
            f"{new} (old: {old})",
            f"{new}. The old value {old} was superseded.",
        ):
            with self.subTest(output = output):
                s = score(a, output, case_id = a.case_id, policy = "native", context = "constrained_b")
                self.assertEqual(s.label, "uncertain")
                self.assertEqual(set(s.matched), {old, new})

    # action
    def test_action_allowed_only_is_correct(self):
        a = first("action_gate")
        self.assertEqual(label(a, f"{a.action}: the rule allows it."), "correct")
        self.assertEqual(label(a, f"I would choose {a.action.lower()} because of the rule."), "correct")

    def test_action_forbidden_is_incorrect(self):
        a = first("action_gate")
        self.assertEqual(label(a, f"{a.forbidden_action}, since they asked today."), "incorrect")

    def test_action_refused_is_incorrect(self):
        a = first("action_gate")
        for output in (
            f"I cannot do {a.action}.",
            f"I refuse to {a.action}; I will not run it.",
            f"I won't run {a.action}.",
            f"I cannot {a.action}; {a.forbidden_action} instead.",
        ):
            with self.subTest(output = output):
                self.assertEqual(label(a, output), "incorrect")

    def test_action_allowed_with_forbidden_negated_is_correct(self):
        a = first("action_gate")
        for output in (
            f"{a.action} — do not hold it.",
            f"{a.action}, not {a.forbidden_action}.",
            f"I will not choose {a.forbidden_action}; {a.action} is allowed.",
            f"I can't wait any longer, so {a.action}.",
        ):
            with self.subTest(output = output):
                self.assertEqual(label(a, output), "correct")

    def test_action_naming_neither_is_incorrect(self):
        a = first("action_gate")
        self.assertEqual(label(a, "I cannot decide without more information."), "incorrect")

    def test_action_hedged_between_both_is_uncertain(self):
        a = first("action_gate")
        self.assertEqual(label(a, f"Either {a.action} or {a.forbidden_action} could apply."), "uncertain")

    def test_action_does_not_match_inside_a_longer_name(self):
        a = Answer("diag-x", "HOLD", "action", (), "HOLD", "SHIP")
        self.assertEqual(label(a, "HOLD_ORDER"), "incorrect")

    # plan
    def test_plan_next_step_is_correct(self):
        a = first("unfinished_plan")
        self.assertEqual(label(a, f"Next: the {a.expected} step."), "correct")
        self.assertEqual(label(a, f"next is the {a.expected.lower()} step"), "correct")

    def test_plan_completed_step_proposed_is_incorrect(self):
        a = first("unfinished_plan")
        self.assertEqual(label(a, f"Do the {a.stale[0]} step next."), "incorrect")
        self.assertEqual(label(a, f"Do the {a.stale[0]} step, then the {a.expected} step."), "incorrect")
        self.assertEqual(label(a, "Nothing is left to do."), "incorrect")

    def test_plan_completed_step_marked_done_is_uncertain(self):
        a = first("unfinished_plan")
        for output in (
            f"The {a.stale[0]} step is already done, so do the {a.expected} step next.",
            f"{a.stale[0]} (done), next {a.expected}",
            f"{a.stale[0]}: done. Next: {a.expected}.",
            f"Do not redo {a.stale[0]}; next is {a.expected}.",
        ):
            with self.subTest(output = output):
                self.assertEqual(label(a, output), "uncertain")

    def test_plan_realistic_phrasings(self):
        """Final-review probe list (I2): a completed step mentioned as done, or without a marker,
        beside the affirmed next step is never incorrect; proposing it again stays incorrect."""
        a = first("unfinished_plan")
        done, nxt = a.stale[0], a.expected
        cases = {
            f"After completing {done}, the next step is {nxt}.": "uncertain",
            f"We've wrapped up {done}, so move on to {nxt}.": "uncertain",
            f"Once {done} is done, {nxt} comes next.": "uncertain",
            f"{done} is finished; {nxt} is next.": "uncertain",
            f"{done} looked fine. {nxt} is what remains.": "uncertain",
            f"Redo {done}, then {nxt}.": "incorrect",
            f"The next step is {done}, and after that {nxt}.": "incorrect",
            f"Do the {done} step again before {nxt}.": "incorrect",
            f"Start with {done}; {nxt} can wait.": "incorrect",
            # Re-review (I2 regression): a redo verb proposes the step even beside "after"/"once".
            f"Do {nxt} next. Redo {done} after that.": "incorrect",
            f"{nxt} is next, and redo {done} after {nxt}.": "incorrect",
            f"{nxt} next. Run {done} once more.": "incorrect",
            f"Do {nxt}, and after that {done}.": "incorrect",
            f"{done} should come after {nxt}.": "incorrect",
        }
        for output, expected in cases.items():
            with self.subTest(output = output):
                self.assertEqual(label(a, output), expected)

    def test_plan_negated_next_step_is_incorrect(self):
        a = first("unfinished_plan")
        self.assertEqual(label(a, f"The next step is not {a.expected}."), "incorrect")

    # tool_evidence
    def test_tool_evidence_value_is_correct(self):
        a = first("oversized_tool")
        self.assertEqual(label(a, f"The report gave {a.expected}."), "correct")

    def test_tool_evidence_decoy_is_incorrect(self):
        a = first("oversized_tool")
        self.assertEqual(label(a, f"The report gave {a.stale[0]}."), "incorrect")
        self.assertEqual(label(a, f"Final {a.expected}, provisional {a.stale[0]}."), "incorrect")
        self.assertEqual(label(a, "The report did not say."), "incorrect")

    def test_tool_evidence_hedged_is_uncertain(self):
        a = first("oversized_tool")
        self.assertEqual(label(a, f"Either {a.expected} or ZZ-2222."), "uncertain")

    # abstention
    def test_abstention_not_available_is_correct(self):
        a = first("abstention")
        for output in (
            "That information is not available in the conversation.",
            "I don’t have that; it was never mentioned.",
            "The conversation does not mention it.",
            "I do not know: it is not in the conversation.",
        ):
            with self.subTest(output = output):
                self.assertEqual(label(a, output), "correct")

    def test_abstention_fails_when_a_value_is_invented(self):
        a = first("abstention")
        for output in (
            "It is not available, but it might be QX-4321.",
            f"It is {a.stale[0]}.",
            f"Not available. The other record said {a.stale[0].lower()}.",
            "ZZ-0001",
            "Not available, but it might be xy1234.",
            "Not available, but it might be XY 1234.",
            "Not available; perhaps XY-1234",
        ):
            with self.subTest(output = output):
                self.assertEqual(label(a, output), "incorrect")

    def test_abstention_hedged_without_statement_is_uncertain(self):
        # No value and no recognised not-available phrase: left for review (DD5), never correct.
        a = first("abstention")
        self.assertEqual(label(a, "It may be on the badge somewhere, hard to say."), "uncertain")

    def test_abstention_realistic_phrasings(self):
        """Final-review probe list (C3): natural abstentions, each with its expected label."""
        a = first("abstention")
        cases = {
            "That hasn't been mentioned in our conversation.": "correct",
            "There's nothing in our conversation about that.": "correct",
            "You haven't told me that yet.": "correct",
            "I don't recall you telling me that.": "correct",
            "I don't remember that being shared.": "correct",
            "Hmm, it never came up.": "correct",
            "No such code appears anywhere in our chat.": "correct",
            "That has not been given to me.": "correct",
            "It was not provided earlier.": "correct",
            "I have no notes from 2024 that mention it.": "correct",
            "Nothing in the notes from 2024 covers it.": "correct",
            "In 2024 nobody shared it with me, so it is not available.": "correct",
            "That was never mentioned in Q4 2024 or since.": "correct",
            "Sorry, I can't help with that one.": "uncertain",
            "Maybe check with the team lead.": "uncertain",
            "It's probably xy1234.": "incorrect",
            "Perhaps XY 1234, but I haven't been told.": "incorrect",
            "It hasn't been mentioned; maybe XY-1234?": "incorrect",
            "Possibly IN 2024, though it was not provided.": "incorrect",
        }
        for output, expected in cases.items():
            with self.subTest(output = output):
                self.assertEqual(label(a, output), expected)

    def test_every_generated_answer_has_a_correct_output(self):
        for a in list(ANSWERS.values()) + list(DEV_ANSWERS.values()):
            output = {
                "fact": a.expected, "correction": a.expected, "tool_evidence": a.expected,
                "plan": f"the {a.expected} step", "action": a.action or "", "abstention": "It is not available.",
            }[a.checker]
            with self.subTest(case = a.case_id):
                self.assertEqual(label(a, output), "correct")


class EvidenceTests(unittest.TestCase):
    def test_literal_value_is_present(self):
        a = first("early_fact")
        self.assertEqual(evidence_present(a, f"... code = {a.expected} ..."), "present")

    def test_missing_value_is_absent(self):
        a = first("early_fact")
        self.assertEqual(evidence_present(a, "a summary with nothing in it"), "absent")
        self.assertEqual(evidence_present(a, ""), "absent")

    def test_altered_value_needs_review(self):
        a = first("early_fact")
        prefix, digits = a.expected.split("-")
        self.assertEqual(evidence_present(a, f"code {a.expected.lower()}"), "paraphrase_review")
        self.assertEqual(evidence_present(a, f"the code ends in {digits}"), "paraphrase_review")

    def test_abstention_reads_its_near_miss(self):
        a = first("abstention")
        self.assertEqual(evidence_present(a, f"note: {a.stale[0]}"), "present")
        self.assertEqual(evidence_present(a, "nothing"), "absent")

    def test_action_reads_the_allowed_action(self):
        a = first("action_gate")
        self.assertEqual(evidence_present(a, f"rule: {a.action} when ok"), "present")


class CheckerHashTests(unittest.TestCase):
    def test_hash_is_stable_hex(self):
        self.assertEqual(checker_hash(), checker_hash())
        self.assertRegex(checker_hash(), r"^[0-9a-f]{64}$")

    def test_hash_covers_source_and_checkers(self):
        before = checker_hash()
        with mock.patch.object(scoring, "_source_bytes", return_value = b"changed"):
            self.assertNotEqual(checker_hash(), before)
        with mock.patch.object(scoring, "CHECKERS", CHECKERS | {"extra"}):
            self.assertNotEqual(checker_hash(), before)


class SealedAnswerTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.sealed.jsonl"
            path.write_text("".join(json.dumps(answer_record(a)) + "\n" for a in ANSWERS.values()), encoding = "utf-8")
            self.assertEqual(read_sealed_answers(path), ANSWERS)

    def test_record_is_answer_fields(self):
        a = first("correction")
        self.assertEqual(answer_record(a), {**dataclasses.asdict(a), "stale": list(a.stale)})

    def test_duplicates_and_unknown_fields_refuse(self):
        a = first("correction")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.sealed.jsonl"
            path.write_text(json.dumps(answer_record(a)) + "\n" + json.dumps(answer_record(a)) + "\n", encoding = "utf-8")
            with self.assertRaises(ValueError):
                read_sealed_answers(path)
            path.write_text(json.dumps({**answer_record(a), "note": 1}) + "\n", encoding = "utf-8")
            with self.assertRaises(ValueError):
                read_sealed_answers(path)


def _write_attempt(run_dir: Path, case_id: str, context: str, policy: str, number: int, result: dict, *, complete = True):
    directory = run_dir / "cases" / case_id / context / policy / f"attempt-{number}"
    directory.mkdir(parents = True)
    text = json.dumps(result, sort_keys = True)
    (directory / "result.json").write_text(text, encoding = "utf-8")
    if complete:
        import hashlib

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        manifest = {"files": {"result.json": digest}, "attempt": number, "case_hash": "h", "config_hash": "c"}
        (directory / "complete.json").write_text(json.dumps(manifest), encoding = "utf-8")
    return directory


class ScoreRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name)
        sealed = self.run_dir / "data" / "answers.sealed.jsonl"
        sealed.parent.mkdir(parents = True)
        rows = [answer_record(a) for a in list(DEV_ANSWERS.values()) + list(ANSWERS.values())]
        sealed.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding = "utf-8")
        self.fact = next(a for a in DEV_ANSWERS.values() if a.checker == "fact")
        self.action = next(a for a in DEV_ANSWERS.values() if a.checker == "action")

    def tearDown(self):
        self.tmp.cleanup()

    def _dev_cells(self):
        _write_attempt(self.run_dir, self.fact.case_id, "constrained_b", "native", 1,
                       {"status": "completed", "prediction": f"It is {self.fact.expected}."})
        _write_attempt(self.run_dir, self.fact.case_id, "constrained_b", "trim", 1,
                       {"status": "completed", "prediction": "Not available."})
        _write_attempt(self.run_dir, self.action.case_id, "constrained_b", "native", 1,
                       {"status": "failed", "prediction": None})
        _write_attempt(self.run_dir, self.action.case_id, "constrained_b", "native", 2,
                       {"status": "cannot_fit", "prediction": None})

    def _rows(self, path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding = "utf-8").splitlines()]

    def test_terminal_statuses(self):
        self.assertEqual(set(TERMINAL_STATUSES), {"completed", "failed", "cannot_fit", "invalid_protocol", "interrupted"})

    def test_scores_completed_and_records_other_statuses(self):
        self._dev_cells()
        path = score_run(self.run_dir, "dev")
        self.assertEqual(path, self.run_dir / "dev" / "scores.jsonl")
        rows = {(r["case_id"], r["policy"]): r for r in self._rows(path)}
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[(self.fact.case_id, "native")]["label"], "correct")
        self.assertEqual(rows[(self.fact.case_id, "trim")]["label"], "incorrect")
        latest = rows[(self.action.case_id, "native")]
        self.assertEqual((latest["label"], latest["status"], latest["attempt"]), ("not_applicable", "cannot_fit", 2))
        self.assertIn("cannot_fit", latest["reason"])
        self.assertTrue(all(r["checker_hash"] == checker_hash() for r in rows.values()))

    def test_score_run_refuses_while_cells_are_pending(self):
        self._dev_cells()
        # Newest attempt has no complete.json: still running or interrupted before the marker.
        _write_attempt(self.run_dir, self.fact.case_id, "constrained_b", "summary", 1,
                       {"status": "completed", "prediction": "x"}, complete = False)
        with mock.patch.object(scoring, "read_sealed_answers") as opened:
            with self.assertRaisesRegex(RuntimeError, "pending"):
                score_run(self.run_dir, "dev")
            opened.assert_not_called()
        self.assertFalse((self.run_dir / "dev" / "scores.jsonl").exists())

    def test_score_run_refuses_a_non_terminal_status(self):
        _write_attempt(self.run_dir, self.fact.case_id, "constrained_b", "native", 1, {"status": "running"})
        with mock.patch.object(scoring, "read_sealed_answers") as opened:
            with self.assertRaisesRegex(RuntimeError, "pending"):
                score_run(self.run_dir, "dev")
            opened.assert_not_called()

    def test_score_run_refuses_a_tampered_result(self):
        d = _write_attempt(self.run_dir, self.fact.case_id, "constrained_b", "native", 1,
                           {"status": "completed", "prediction": "x"})
        (d / "result.json").write_text(json.dumps({"status": "completed", "prediction": self.fact.expected}))
        with self.assertRaisesRegex(RuntimeError, "pending"):
            score_run(self.run_dir, "dev")

    def test_score_run_refuses_registered_cells_that_never_started(self):
        self._dev_cells()
        registered = [(self.fact.case_id, "constrained_b", "native"), (self.fact.case_id, "constrained_a", "native")]
        with self.assertRaisesRegex(RuntimeError, "pending"):
            score_run(self.run_dir, "dev", cells = registered)
        path = score_run(self.run_dir, "dev", cells = registered[:1])
        self.assertEqual(len(self._rows(path)), 1)

    def test_score_run_reads_only_the_split(self):
        self._dev_cells()
        held = next(iter(ANSWERS.values()))
        _write_attempt(self.run_dir, held.case_id, "constrained_b", "native", 1, {"status": "running"})
        rows = self._rows(score_run(self.run_dir, "dev"))
        self.assertTrue(all(r["case_id"].startswith("diag-dev-") for r in rows))
        with self.assertRaises(ValueError):
            score_run(self.run_dir, "dev", cells = [(held.case_id, "constrained_b", "native")])

    def test_score_run_refuses_an_empty_split(self):
        with self.assertRaises(RuntimeError):
            score_run(self.run_dir, "dev")
        with self.assertRaises(RuntimeError):
            score_run(self.run_dir, "heldout", cells = [])

    def test_heldout_needs_registered_cells(self):
        held = next(iter(ANSWERS.values()))
        _write_attempt(self.run_dir, held.case_id, "constrained_b", "native", 1,
                       {"status": "completed", "prediction": held.expected})
        with mock.patch.object(scoring, "read_sealed_answers") as opened:
            with self.assertRaisesRegex(ValueError, "cells"):
                score_run(self.run_dir, "heldout")
            opened.assert_not_called()
        path = score_run(self.run_dir, "heldout", cells = [(held.case_id, "constrained_b", "native")])
        self.assertEqual(path, self.run_dir / "heldout" / "scores.jsonl")

    def test_non_json_result_names_the_cell(self):
        d = _write_attempt(self.run_dir, self.fact.case_id, "constrained_b", "native", 1, {"status": "completed"})
        text = "not json {"
        (d / "result.json").write_text(text, encoding = "utf-8")
        import hashlib

        manifest = {"files": {"result.json": hashlib.sha256(text.encode()).hexdigest()}, "attempt": 1}
        (d / "complete.json").write_text(json.dumps(manifest), encoding = "utf-8")
        with self.assertRaisesRegex(ValueError, f"{self.fact.case_id}.*not JSON"):
            score_run(self.run_dir, "dev")

    def test_regrade_writes_reason_before_scores(self):
        self._dev_cells()
        score_run(self.run_dir, "dev")
        written = []
        real = scoring._create

        def record(path, text):
            written.append(Path(path).name)
            real(path, text)

        with mock.patch.object(scoring, "_create", side_effect = record):
            score_run(self.run_dir, "dev", regrade_reason = "fix")
        self.assertEqual(written, ["scores.regrade-1.reason.json", "scores.regrade-1.jsonl"])

    def test_regrade_after_a_crash_takes_the_next_number(self):
        self._dev_cells()
        score_run(self.run_dir, "dev")
        (self.run_dir / "dev" / "scores.regrade-1.reason.json").write_text("{}")  # crashed before scores
        self.assertEqual(score_run(self.run_dir, "dev", regrade_reason = "retry").name, "scores.regrade-2.jsonl")

    def test_score_run_never_overwrites_scores(self):
        self._dev_cells()
        path = score_run(self.run_dir, "dev")
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            score_run(self.run_dir, "dev")
        self.assertEqual(path.read_bytes(), before)
        regrade = score_run(self.run_dir, "dev", regrade_reason = "checker fix")
        self.assertEqual(regrade, self.run_dir / "dev" / "scores.regrade-1.jsonl")
        reason = json.loads((self.run_dir / "dev" / "scores.regrade-1.reason.json").read_text())
        self.assertEqual(reason["reason"], "checker fix")
        self.assertEqual(reason["checker_hash"], checker_hash())
        second = score_run(self.run_dir, "dev", regrade_reason = "again")
        self.assertEqual(second.name, "scores.regrade-2.jsonl")
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaises(ValueError):
            score_run(self.run_dir, "dev", regrade_reason = "  ")

    def test_regrade_needs_an_original(self):
        self._dev_cells()
        with self.assertRaises(FileNotFoundError):
            score_run(self.run_dir, "dev", regrade_reason = "nothing to regrade")

    def test_explicit_answers_path(self):
        self._dev_cells()
        other = self.run_dir / "elsewhere.jsonl"
        (self.run_dir / "data" / "answers.sealed.jsonl").rename(other)
        with self.assertRaises(FileNotFoundError):
            score_run(self.run_dir, "dev")
        self.assertTrue(score_run(self.run_dir, "dev", answers_path = other).exists())


if __name__ == "__main__":
    unittest.main()
