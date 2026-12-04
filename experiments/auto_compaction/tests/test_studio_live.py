"""Day 1 and Day 2 gates against a real Studio and model. Colab only.

Needs, in the environment:
  AUTO_COMPACTION_LIVE=1
  AUTO_COMPACTION_CONFIG=<path to configs/run.yaml>
  AUTO_COMPACTION_CAPTURE_LOG=<JSONL written by studio_server.install_capture_hook>
and a Studio started by studio_server.launch with the model already loaded at one of the
constrained sizes (preflight does that). Run with:

  python -m pytest experiments/auto_compaction/tests/test_studio_live.py -m live -x -v

Gate (plan, Day 1): a natural checkpoint, archived evidence recalled from the right thread
only, and follow-up turns that keep the epoch instead of regrowing or resetting again.
Everything a test sees is also written under <experiment_dir>/day1_gate/ for the record.

Day 2 (``Day2SmokeTests``): the ``smoke`` command has already run for constrained_a,
constrained_b and full; these tests read <experiment_dir>/smoke/gate.json (from the config in
AUTO_COMPACTION_CONFIG) and require every entry to pass. They need no model loaded:

  python -m pytest experiments/auto_compaction/tests/test_studio_live.py -m live -k Day2SmokeTests -v
"""

import json
import os
import time
import unittest
import uuid
from pathlib import Path

from experiments.auto_compaction import studio_adapter as sa
from experiments.auto_compaction.datasets import filler_turn
from experiments.auto_compaction.runner import load_config

try:  # register as live for `-m "not live"`; plain unittest just skips without the env var
    import pytest

    pytestmark = pytest.mark.live
except ImportError:  # pragma: no cover
    pass

LIVE = os.environ.get("AUTO_COMPACTION_LIVE") == "1"
SECRET = "ORCHID-7341"


def captured_since(log: Path, start: int) -> list[dict]:
    if not log.exists():
        return []
    lines = log.read_text(encoding = "utf-8").splitlines()
    return [json.loads(line) for line in lines[start:]]


def capture_length(log: Path) -> int:
    return len(log.read_text(encoding = "utf-8").splitlines()) if log.exists() else 0


def payload_text(record: dict) -> str:
    return json.dumps(record.get("payload"), ensure_ascii = False)


@unittest.skipUnless(LIVE, "set AUTO_COMPACTION_LIVE=1 in Colab with Studio running")
class Day1GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(os.environ["AUTO_COMPACTION_CONFIG"])
        cls.capture_log = Path(os.environ["AUTO_COMPACTION_CAPTURE_LOG"])
        cls.out = cls.config.experiment_dir / "day1_gate"
        cls.out.mkdir(parents = True, exist_ok = True)
        cls.client = sa.StudioClient(f"http://{cls.config.studio.host}:{cls.config.studio.port}")
        cls.client.login_from_home(cls.config.studio.home)
        status = cls.client.status()
        loaded = status.get("context_length")
        matches = [c for c in cls.config.contexts.values() if c.context_length == loaded]
        if not matches:
            raise AssertionError(f"loaded context {loaded} is not a constrained size; run preflight first")
        cls.ctx = matches[0]
        cls.clock = int(time.time() * 1000)

    # helpers

    def tick(self) -> int:
        type(self).clock += 1000
        return type(self).clock

    def record(self, name: str, data) -> None:
        (self.out / f"{self.ctx.name}-{name}.json").write_text(
            json.dumps(data, indent = 2, default = str, ensure_ascii = False), encoding = "utf-8"
        )

    def new_thread(self, title: str) -> str:
        thread_id = f"ace-{uuid.uuid4().hex[:12]}"
        self.client.create_thread(
            thread_id, model_id = self.config.model.repo, gguf_variant = self.config.model.gguf_variant, title = title
        )
        return thread_id

    def scripted_rows(self, thread_id: str, pairs: int, *, plant_secret: bool) -> list[dict]:
        rows, parent = [], None
        for index in range(pairs):
            user, reply = filler_turn(index)
            if plant_secret and index == 0:
                user = "Please look up the vault code for the archive room and tell me what it is."
                reply = f"I checked the records: the vault code for the archive room is {SECRET}. " + reply
            u = sa.stored_row(thread_id, f"{thread_id}-u{index}", "user", user, parent_id = parent, created_at = self.tick())
            a = sa.stored_row(thread_id, f"{thread_id}-a{index}", "assistant", reply, parent_id = u["id"], created_at = self.tick())
            rows += [u, a]
            parent = a["id"]
        return rows

    def pairs_to_overflow(self) -> int:
        # ~300 tokens per pair; aim for about twice the prompt budget so the overflow is natural.
        return max(6, (2 * self.ctx.prompt_budget) // 300 + 1)

    def native_turn(self, thread_id: str, rows: list[dict], question: str, previous=None):
        """Save the new user row, send the whole branch, save the reply with its fit metadata."""
        parent = rows[-1]["id"] if rows else None
        user = sa.stored_row(thread_id, f"{thread_id}-q{len(rows)}", "user", question, parent_id = parent, created_at = self.tick())
        rows = rows + [user]
        self.client.put_messages(thread_id, rows)
        before = capture_length(self.capture_log)
        payload = sa.native_completion_payload(
            sa.wire_messages(rows),
            thread_id = thread_id,
            user_message_id = user["id"],
            max_tokens = self.ctx.max_output_tokens,
            seed = self.config.runtime.seed,
            temperature = self.config.runtime.temperature,
        )
        result = self.client.stream_completion(payload)
        captured = captured_since(self.capture_log, before)
        self.assertIsNone(result.error, f"completion failed: {result.error}")
        reply, carried = sa.assistant_row(
            thread_id,
            f"{thread_id}-r{len(rows)}",
            result.text,
            parent_id = user["id"],
            created_at = self.tick(),
            truncation = result.context_truncation,
            previous = previous,
        )
        rows = rows + [reply]
        self.client.put_messages(thread_id, rows)
        saved = reply["metadata"]["custom"].get("contextTruncation")
        return rows, result, captured, saved, carried

    def count_prompt(self, thread_id: str, rows: list[dict]) -> int:
        reply = self.client.count_tokens(
            {
                "messages": sa.wire_messages(rows),
                "max_tokens": self.ctx.max_output_tokens,
                "thread_id": thread_id,
                "enable_thinking": False,
            }
        )
        return int(reply["input_tokens"])

    # gate

    def test_1_short_control_has_no_checkpoint(self):
        thread_id = self.new_thread("day1 short control")
        rows = self.scripted_rows(thread_id, 1, plant_secret = False)
        rows, result, captured, saved, _ = self.native_turn(thread_id, rows, "Thanks. One sentence summary please.")
        self.record("short_control", {"result": result.__dict__, "captured": len(captured)})
        truncation = result.context_truncation or {}
        self.assertFalse(truncation.get("checkpoint_started"), truncation)
        self.assertEqual(int(truncation.get("dropped_messages") or 0), 0, truncation)
        self.assertGreaterEqual(len(captured), 1, "capture hook saw no llama-server payload")

    def test_2_checkpoint_archive_recall_and_stable_epoch(self):
        thread_id = self.new_thread("day1 checkpoint gate")
        rows = self.scripted_rows(thread_id, self.pairs_to_overflow(), plant_secret = True)
        self.client.put_messages(thread_id, rows)
        source_tokens = self.count_prompt(thread_id, rows)
        self.assertGreater(source_tokens, self.ctx.prompt_budget, "history does not overflow; overflow would not be natural")

        # Turn A: natural overflow -> new checkpoint, archive, recall of the planted fact.
        rows, result, captured, saved, carried = self.native_turn(
            thread_id, rows, "What was the vault code for the archive room that you found earlier?"
        )
        evidence = {
            "source_tokens": source_tokens,
            "truncation": result.context_truncation,
            "answer": result.text,
            "usage": result.usage,
            "captured_payloads": len(captured),
            "secret_in_captured": [SECRET in payload_text(r) for r in captured],
        }
        self.record("turn_a", {**evidence, "captured": captured})
        truncation = result.context_truncation or {}
        self.assertTrue(truncation.get("fits"), truncation)
        self.assertIs(truncation.get("checkpoint_started"), True, f"no new checkpoint: {truncation}")
        self.assertGreater(int(truncation.get("archived_messages") or 0), 0, f"nothing archived: {truncation}")
        self.assertGreater(int(truncation.get("recalled_chunks") or 0), 0, f"nothing recalled: {truncation}")
        self.assertTrue(any(evidence["secret_in_captured"]), "recalled evidence never reached llama-server")
        self.assertFalse(carried)

        # Round trip: what Studio stored is what we saved.
        stored = {row["id"]: row for row in self.client.get_messages(thread_id)}
        stored_fit = stored[rows[-1]["id"]]["metadata"]["custom"]["contextTruncation"]
        self.assertEqual(stored_fit, saved)
        self.assertEqual(stored[rows[-1]["id"]]["parentId"], rows[-2]["id"])

        # Turns B and C: short follow-ups keep the epoch: no new reset, no evicted filler back in view.
        evicted_marker = filler_turn(1)[1][:80]
        previous = saved
        for label in ("turn_b", "turn_c"):
            rows, result, captured, saved, carried = self.native_turn(
                thread_id, rows, "Thanks. Reply with one short sentence.", previous = previous
            )
            final_payload = payload_text(captured[-1]) if captured else ""
            self.record(
                label,
                {
                    "truncation_reported_by_studio": result.context_truncation,
                    "saved": saved,
                    "carried_by_harness": carried,
                    "evicted_filler_in_prompt": evicted_marker in final_payload,
                    "captured": captured,
                },
            )
            self.assertTrue(captured, "no payload captured")
            self.assertNotIn(evicted_marker, final_payload, f"{label}: evicted turns came back")
            reported = result.context_truncation or {}
            self.assertIsNot(reported.get("checkpoint_started"), True, f"{label}: reset again: {reported}")
            self.assertIsNotNone(saved, f"{label}: epoch was not saved")
            previous = saved

    def test_3_other_thread_cannot_recall_the_secret(self):
        thread_id = self.new_thread("day1 negative control")
        rows = self.scripted_rows(thread_id, self.pairs_to_overflow(), plant_secret = False)
        rows, result, captured, _, _ = self.native_turn(
            thread_id, rows, "What was the vault code for the archive room that you found earlier?"
        )
        self.record("negative_control", {"truncation": result.context_truncation, "answer": result.text, "captured": captured})
        self.assertNotIn(SECRET, result.text)
        for record in captured:
            self.assertNotIn(SECRET, payload_text(record), "another thread's archive leaked into this one")



@unittest.skipUnless(LIVE, "set AUTO_COMPACTION_LIVE=1 in Colab after the three smoke runs")
class Day2SmokeTests(unittest.TestCase):
    """The Day 2 gate is gate.json itself: every check reads saved evidence, so the test only
    has to insist that the file is complete and that nothing in it failed."""

    @classmethod
    def setUpClass(cls):
        from experiments.auto_compaction.runner import SMOKE_SCOPES

        cls.config = load_config(os.environ["AUTO_COMPACTION_CONFIG"])
        cls.path = cls.config.experiment_dir / "smoke" / "gate.json"
        if not cls.path.exists():
            raise AssertionError(f"{cls.path} is missing: run smoke for {', '.join(SMOKE_SCOPES)} first")
        cls.gate = json.loads(cls.path.read_text(encoding = "utf-8"))
        cls.scopes = SMOKE_SCOPES

    def test_gate_belongs_to_this_config(self):
        from experiments.auto_compaction.runner import config_hash

        self.assertEqual(self.gate["experiment"], self.config.experiment_id)
        self.assertEqual(self.gate["config_hash"], config_hash(self.config), "gate.json was built under another config")

    def test_every_scope_ran(self):
        ran = {entry["scope"] for entry in self.gate["entries"] if entry["check"] != "context_ran"}
        self.assertEqual(ran, set(self.scopes), f"scopes without a smoke run: {set(self.scopes) - ran}")

    def test_every_entry_passes(self):
        self.assertTrue(self.gate["entries"], "gate.json has no entries")
        for entry in self.gate["entries"]:
            with self.subTest(check = entry["check"], scope = entry["scope"]):
                self.assertTrue(
                    entry["passed"],
                    json.dumps({"evidence": entry["evidence"], "detail": entry["detail"]}, indent = 1, default = str)[:4000],
                )
        self.assertTrue(self.gate["passed"], self.gate["failed"])

    def test_forced_case_is_tagged_and_not_a_natural_checkpoint(self):
        forced = [e for e in self.gate["entries"] if e["check"] == "8_forced_compaction" and e.get("forced")]
        self.assertTrue(forced, "no gate entry carries forced: true")
        for entry in forced:
            self.assertIs(entry["detail"]["counted_under_check_1"], False)


if __name__ == "__main__":
    unittest.main()
