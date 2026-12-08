"""Day 1 and Day 2 gates against a real Studio and model. Colab only.

Needs, in the environment:
  AUTO_COMPACTION_LIVE=1
  AUTO_COMPACTION_CONFIG=<path to configs/run.yaml>
  AUTO_COMPACTION_CAPTURE_LOG=<JSONL written by studio_server's capture hooks (launch installs both)>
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

Day 3 (``Day3Tests``): the held-out run has finished (``run --split heldout`` for both sizes and
Full) and the notebook's summary cell wrote heldout/summary.json. They read only saved artifacts
and check the plan's Task 7 gate: the freeze was completed before the first held-out call, every
held-out cell is terminal, every cell's validity.json passes or the cell is reported as
invalid_protocol with its failed checks, and every Native cell recorded its observed checkpoints.
A given-up (interrupted) cell fails gates 3 and 4 (ruling R61). No model needs to be loaded:

  python -m pytest experiments/auto_compaction/tests/test_studio_live.py -m live -k Day3Tests -v
"""

import json
import os
import time
import unittest
import uuid
from pathlib import Path

from experiments.auto_compaction import studio_adapter as sa
from experiments.auto_compaction.datasets import filler_turn
from experiments.auto_compaction.studio_server import generation_records
from experiments.auto_compaction.runner import load_config

try:  # register as live for `-m "not live"`; plain unittest just skips without the env var
    import pytest

    pytestmark = pytest.mark.live
except ImportError:  # pragma: no cover
    pass

LIVE = os.environ.get("AUTO_COMPACTION_LIVE") == "1"
SECRET = "ORCHID-7341"
TOOL_SECRET = "KESTREL-5508"
TOOL_QUESTION = "What seal number did the shipping manifest lookup return for crate 12?"


def captured_since(log: Path, start: int) -> list[dict]:
    """Generation sends only, from Studio's own path and the passthrough alike."""
    if not log.exists():
        return []
    lines = log.read_text(encoding = "utf-8").splitlines()
    return generation_records([json.loads(line) for line in lines[start:]])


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
        failed = sa.preflight_record_problems(cls.config.experiment_dir, cls.ctx.name)
        if failed:
            raise AssertionError("preflight did not pass; refusing to run the gate: " + "; ".join(failed))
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

    def scripted_rows(self, thread_id: str, pairs: int, *, plant_secret: bool = False, plant_tool: bool = False) -> list[dict]:
        rows, parent = [], None
        for index in range(pairs):
            user, reply = filler_turn(index)
            if plant_secret and index == 0:
                user = "Please look up the vault code for the archive room and tell me what it is."
                reply = f"I checked the records: the vault code for the archive room is {SECRET}. " + reply
            u = sa.stored_row(thread_id, f"{thread_id}-u{index}", "user", user, parent_id = parent, created_at = self.tick())
            if plant_tool and index == 0:
                u["content"] = [{"type": "text", "text": "Please check the shipping manifest for crate 12."}]
                # The secret lives only in the inert tool result, never in visible assistant text.
                a = sa.tool_exchange_row(
                    thread_id,
                    f"{thread_id}-a{index}",
                    parent_id = u["id"],
                    created_at = self.tick(),
                    call_id = f"call_{thread_id[-6:]}",
                    tool_name = "lookup_record",
                    args = {"record": "manifest", "crate": 12},
                    result = f"Manifest entry for crate 12: sealed, seal number {TOOL_SECRET}, 14 kg.",
                    text = "I looked up the manifest entry for crate 12. " + reply,
                )
            else:
                a = sa.stored_row(thread_id, f"{thread_id}-a{index}", "assistant", reply, parent_id = u["id"], created_at = self.tick())
            rows += [u, a]
            parent = a["id"]
        return rows

    def pairs_to_overflow(self) -> int:
        # ~300 tokens per pair; aim for about twice the prompt budget so the overflow is natural.
        return max(6, (2 * self.ctx.prompt_budget) // 300 + 1)

    def log_call(self, label: str, result) -> None:
        """One line per completion in <ctx>-calls.jsonl, read by the notebook's measurement record."""
        truncation = result.context_truncation or {}
        line = {
            "run_id": os.environ.get("AUTO_COMPACTION_RUN_ID"),
            "context": self.ctx.name,
            "label": label,
            "wall_time": time.time(),
            "checkpoint_started": truncation.get("checkpoint_started") is True,
            "error": result.error is not None,
            **sa.turn_measurement(result),
        }
        with (self.out / f"{self.ctx.name}-calls.jsonl").open("a", encoding = "utf-8") as handle:
            handle.write(json.dumps(line) + "\n")

    def native_turn(
        self, thread_id: str, rows: list[dict], question: str, previous=None, *, label: str, studio_tool_history: bool = False, allow_error: bool = False
    ):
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
            studio_tool_history = studio_tool_history,
        )
        result = self.client.stream_completion(payload)
        self.log_call(label, result)
        captured = captured_since(self.capture_log, before)
        self.assertEqual(sa.thinking_problems(captured, result), [], f"{label}: thinking was not off")
        if result.error and allow_error:
            return rows, result, captured, None, False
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

    def count_prompt(self, thread_id: str, rows: list[dict], *, studio_tool_history: bool = False) -> int:
        body = {
            "messages": sa.wire_messages(rows),
            "max_tokens": self.ctx.max_output_tokens,
            "thread_id": thread_id,
            "enable_thinking": False,
        }
        if studio_tool_history:
            body["studio_tool_history"] = True
        reply = self.client.count_tokens(body)
        return int(reply["input_tokens"])

    # gate

    def test_1_short_control_has_no_checkpoint(self):
        thread_id = self.new_thread("day1 short control")
        rows = self.scripted_rows(thread_id, 1, plant_secret = False)
        rows, result, captured, saved, _ = self.native_turn(thread_id, rows, "Thanks. One sentence summary please.", label = "short_control")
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
            thread_id, rows, "What was the vault code for the archive room that you found earlier?", label = "turn_a"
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
                thread_id, rows, "Thanks. Reply with one short sentence.", previous = previous, label = label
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
            thread_id, rows, "What was the vault code for the archive room that you found earlier?", label = "negative_control"
        )
        self.record("negative_control", {"truncation": result.context_truncation, "answer": result.text, "captured": captured})
        self.assertEqual(sa.negative_control_problems(result.context_truncation), [], "the control tested nothing")
        self.assertNotIn(SECRET, result.text)
        for record in captured:
            self.assertNotIn(SECRET, payload_text(record), "another thread's archive leaked into this one")


    # inert recorded tool history (plan: Day 1 gate, integration test 6)

    def tool_evidence(self, captured: list[dict]) -> dict:
        finals = [record.get("payload") or {} for record in captured]
        return {
            "payloads": len(finals),
            "transports": [record.get("transport") for record in captured],
            "tool_messages": [sum(1 for m in p.get("messages") or [] if m.get("role") == "tool") for p in finals],
            "assistant_tool_calls": [
                sum(len(m.get("tool_calls") or []) for m in p.get("messages") or []) for p in finals
            ],
            "offered_tools": [[t.get("function", {}).get("name") for t in p.get("tools") or []] for p in finals],
            "structure_problems": [sa.tool_history_problems(p.get("messages") or []) for p in finals],
            "tool_secret_in_payload": [TOOL_SECRET in json.dumps(p, ensure_ascii = False) for p in finals],
        }

    def test_4_tool_history_short_reaches_llama_server_intact(self):
        thread_id = self.new_thread("day1 tool history short")
        rows = self.scripted_rows(thread_id, 1, plant_tool = True)
        self.assertEqual(sa.tool_history_problems(sa.wire_messages(rows)), [])
        rows, result, captured, _, _ = self.native_turn(
            thread_id, rows, "Thanks. Reply with one short sentence.", studio_tool_history = True, label = "tool_short"
        )
        evidence = self.tool_evidence(captured)
        self.record("tool_short", {"truncation": result.context_truncation, "answer": result.text, **evidence, "captured": captured})
        self.assertTrue(captured, "no payload captured")
        self.assertEqual(evidence["structure_problems"][-1], [], "tool history arrived malformed")
        self.assertGreaterEqual(evidence["tool_messages"][-1], 1, "the recorded tool result never reached llama-server")
        self.assertGreaterEqual(evidence["assistant_tool_calls"][-1], 1, "the recorded tool call never reached llama-server")
        self.assertNotIn("lookup_record", evidence["offered_tools"][-1], "the inert tool was offered as callable")

    def test_5_tool_history_overflow_stays_on_native_path(self):
        thread_id = self.new_thread("day1 tool history overflow")
        rows = self.scripted_rows(thread_id, self.pairs_to_overflow(), plant_tool = True)
        self.client.put_messages(thread_id, rows)
        source_tokens = self.count_prompt(thread_id, rows, studio_tool_history = True)
        self.assertGreater(source_tokens, self.ctx.prompt_budget, "history does not overflow")
        rows, result, captured, _, _ = self.native_turn(
            thread_id, rows, TOOL_QUESTION, studio_tool_history = True, label = "tool_overflow"
        )
        evidence = self.tool_evidence(captured)
        recalled = any(
            "<recalled_conversation>" in json.dumps(p.get("payload"), ensure_ascii = False) and secret
            for p, secret in zip(captured, evidence["tool_secret_in_payload"])
        )
        self.record(
            "tool_overflow",
            {
                "source_tokens": source_tokens,
                "truncation": result.context_truncation,
                "answer": result.text,
                "tool_result_recalled": recalled,
                "answer_has_tool_secret": TOOL_SECRET in result.text,
                **evidence,
                "captured": captured,
            },
        )
        truncation = result.context_truncation or {}
        self.assertTrue(truncation.get("fits"), truncation)
        self.assertIs(truncation.get("checkpoint_started"), True, f"tool history left Native's checkpoint path: {truncation}")
        self.assertGreater(int(truncation.get("archived_messages") or 0), 0, truncation)
        for problems in evidence["structure_problems"]:
            self.assertEqual(problems, [], "a compacted prompt split a tool call from its result")
        # Whether a tool-only fact is recallable is recorded, not asserted: it is a finding for
        # Day 3's old-tool-result category, not a validity gate.

    def test_6_unflagged_tool_history_is_not_native(self):
        """Routing control: the same history without studio_tool_history reads as a client tool
        contract. Recorded so the harness never sends tool history unflagged by accident."""
        thread_id = self.new_thread("day1 tool history unflagged")
        rows = self.scripted_rows(thread_id, self.pairs_to_overflow(), plant_tool = True)
        rows, result, captured, _, _ = self.native_turn(
            thread_id, rows, TOOL_QUESTION, studio_tool_history = False, allow_error = True, label = "tool_unflagged"
        )
        self.record(
            "tool_unflagged",
            {"truncation": result.context_truncation, "error": result.error, "answer": result.text, **self.tool_evidence(captured), "captured": captured},
        )
        truncation = result.context_truncation or {}
        self.assertIsNot(
            truncation.get("checkpoint_started"), True, "unflagged tool history still took the checkpoint path"
        )
        if result.error is None:
            # The passthrough posts to llama-server itself; the upstream hook must still see it.
            self.assertTrue(captured, "the passthrough payload was not captured")
            self.assertTrue(
                all(str(r.get("transport", "")).startswith("upstream_") for r in captured),
                f"unflagged tool history did not take the passthrough: {[r.get('transport') for r in captured]}",
            )

    def test_7_other_thread_cannot_recall_the_tool_result(self):
        overflow = self.out / f"{self.ctx.name}-tool_overflow.json"
        recalled = overflow.is_file() and json.loads(overflow.read_text(encoding = "utf-8")).get("tool_result_recalled") is True
        if not recalled:
            self.skipTest("test_5 did not recall the tool result here, so a 'cannot recall' control would prove nothing")
        thread_id = self.new_thread("day1 tool negative control")
        rows = self.scripted_rows(thread_id, self.pairs_to_overflow())
        rows, result, captured, _, _ = self.native_turn(
            thread_id, rows, TOOL_QUESTION, studio_tool_history = True, label = "tool_negative_control"
        )
        self.record("tool_negative_control", {"truncation": result.context_truncation, "answer": result.text, "captured": captured})
        self.assertEqual(sa.negative_control_problems(result.context_truncation), [], "the control tested nothing")
        self.assertNotIn(TOOL_SECRET, result.text)
        for record in captured:
            self.assertNotIn(TOOL_SECRET, payload_text(record), "another thread's tool result leaked into this one")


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


@unittest.skipUnless(LIVE, "set AUTO_COMPACTION_LIVE=1 in Colab after the held-out run")
class Day3Tests(unittest.TestCase):
    """The plan's Task 7 gate, from the saved held-out artifacts of the config in
    AUTO_COMPACTION_CONFIG (the frozen matrix, read from freeze.json as the run read it)."""

    @classmethod
    def setUpClass(cls):
        from experiments.auto_compaction import runner

        cls.runner = runner
        cls.config = load_config(os.environ["AUTO_COMPACTION_CONFIG"])
        cls.frozen, cls.done = runner.read_frozen(cls.config)
        scope = runner.frozen_heldout_scope(cls.frozen)
        cases = runner.read_diagnostic_cases(cls.config, "heldout")
        cls.cells = runner.heldout_cells(cases, policies = scope["policies"], mask_cases = scope["mask_cases"])
        cls.store = runner.heldout_store(cls.config)
        path = cls.config.experiment_dir / runner.HELDOUT_SUMMARY_NAME
        if not path.exists():
            raise AssertionError(f"{path} is missing: run the held-out summary cell first")
        cls.summary = json.loads(path.read_text(encoding = "utf-8"))

    def latest(self, cell):
        from experiments.auto_compaction import scoring

        return scoring._terminal_result(self.store._cell(*cell))

    def test_summary_belongs_to_this_config_and_freeze(self):
        from experiments.auto_compaction.runner import config_hash

        self.assertEqual(self.summary["experiment_id"], self.config.experiment_id)
        self.assertEqual(self.summary["config_hash"], config_hash(self.config))
        self.assertEqual(self.summary["registered_cells"], len(self.cells))
        self.assertEqual(self.summary["freeze"]["frozen_at"], self.done.get("frozen_at"))

    def test_1_freeze_was_complete_before_the_first_heldout_call(self):
        frozen_at = self.done.get("frozen_at")
        self.assertIsInstance(frozen_at, (int, float), "freeze/complete.json has no frozen_at")
        first, untimed = None, []
        for cell in self.cells:
            for _, path in self.store._attempts(*cell):
                log = path / "calls.jsonl"
                for line in (log.read_text(encoding = "utf-8").splitlines() if log.exists() else []):
                    row = json.loads(line)
                    if not isinstance(row.get("logged_at"), (int, float)):
                        untimed.append(f"{path}:{row.get('call_id')}")
                        continue
                    start = row["logged_at"] - float(row.get("elapsed_s") or 0.0)
                    first = start if first is None else min(first, start)
        self.assertEqual(untimed[:5], [], "held-out calls without a timestamp")
        self.assertIsNotNone(first, "no held-out call was logged")
        self.assertLess(frozen_at, first, f"freeze completed at {frozen_at}, first held-out call at {first}")
        self.assertIs(self.summary["freeze"]["freeze_before_first_call"], True)

    def test_2_every_heldout_cell_is_terminal(self):
        pending = []
        for cell in self.cells:
            _, result, why = self.latest(cell)
            if result is None:
                pending.append(f"{'/'.join(cell)}: {why}")
        self.assertEqual(pending, [], f"{len(pending)} held-out cell(s) not terminal; rerun with --resume")
        self.assertTrue(self.summary["all_terminal"], self.summary["pending"][:10])

    def test_3_every_validity_passes_or_the_cell_is_reported(self):
        """Passes, or is invalid_protocol with its failed checks. Not widened (ruling R61): an
        interrupted (given-up) cell, a pending one, or any other unpassed validity fails the gate."""
        failing = []
        for cell in self.cells:
            key = "/".join(cell)
            number, result, why = self.latest(cell)
            if result is None:
                failing.append(f"{key}: not terminal ({why})")
                continue
            validity = json.loads((self.store._cell(*cell) / f"attempt-{number}" / self.runner.VALIDITY_NAME)
                                  .read_text(encoding = "utf-8"))
            if result["status"] == "invalid_protocol":
                if not validity.get("failed"):
                    failing.append(f"{key}: invalid_protocol without a failed check")
            elif result["status"] == "interrupted":
                reason = (result.get("gave_up") or {}).get("reason") or result.get("reuse_failure")
                failing.append(f"{key}: interrupted ({reason})")
            elif validity.get("passed") is not True:
                failing.append(f"{key}: status {result['status']}, validity failed {validity.get('failed')}")
        self.assertEqual(failing, [], f"{len(failing)} held-out cell(s) fail gate 3:\n" + "\n".join(failing))
        self.assertTrue(self.summary["gates"]["3_validity_passes_or_invalid_protocol_reported"]["met"])

    def test_4_every_native_cell_recorded_its_checkpoints(self):
        """An integer observed checkpoint count on every Native cell; an interrupted or pending
        Native cell has none and fails the gate (ruling R61)."""
        natives = [c for c in self.cells if c[2] == "native"]
        self.assertTrue(natives)
        failing = []
        for cell in natives:
            key = "/".join(cell)
            _, result, why = self.latest(cell)
            if result is None:
                failing.append(f"{key}: not terminal ({why})")
            elif not isinstance(result.get("natural_checkpoints"), int) or isinstance(result.get("natural_checkpoints"), bool):
                failing.append(f"{key}: no checkpoint count recorded (status {result['status']})")
            elif f"{cell[0]}/{cell[1]}" not in self.summary["native_checkpoints"]:
                failing.append(f"{key}: missing from heldout/summary.json")
        self.assertEqual(failing, [], f"{len(failing)} Native cell(s) fail gate 4:\n" + "\n".join(failing))
        self.assertTrue(self.summary["gates"]["4_native_checkpoints_recorded"]["met"])


if __name__ == "__main__":
    unittest.main()
