"""Request builders, SSE parsing and saved-row metadata. Pure: no server, no network."""

import copy
import json
import unittest

from experiments.auto_compaction.studio_adapter import (
    AdapterError,
    assistant_row,
    baseline_completion_payload,
    has_tool_history,
    llama_server_flag_problems,
    load_payload,
    merge_context_truncation,
    native_completion_payload,
    parse_sse_lines,
    stored_row,
    stored_rows,
    unload_payloads,
    verify_loaded_status,
    wire_messages,
)


def sse(*chunks) -> list[str]:
    lines = []
    for chunk in chunks:
        lines.append("data: " + (chunk if isinstance(chunk, str) else json.dumps(chunk)))
        lines.append("")
    return lines


class LoadPayloadTests(unittest.TestCase):
    def test_load_payload_pins_context_slots_and_speculation(self):
        payload = load_payload("unsloth/Qwen3.8-27B-GGUF", "UD-Q4_K_XL", context_length = 2048)
        self.assertEqual(payload["model_path"], "unsloth/Qwen3.8-27B-GGUF")
        self.assertEqual(payload["gguf_variant"], "UD-Q4_K_XL")
        self.assertEqual(payload["max_seq_length"], 2048)
        self.assertEqual(payload["speculative_type"], "off")
        self.assertEqual(payload["n_parallel"], 1)
        self.assertTrue(payload["force_reload"])
        self.assertNotIn("hf_token", payload)

    def test_load_payload_refuses_backend_chosen_context(self):
        for bad in (0, -1, True, "auto"):
            with self.subTest(value = bad):
                with self.assertRaises(AdapterError):
                    load_payload("repo", "Q4", context_length = bad)


class UnloadPayloadTests(unittest.TestCase):
    def test_unloads_every_serving_checkpoint_by_its_id(self):
        status = {"serving_checkpoints": ["/root/.cache/x.gguf", "unsloth/other"], "active_model": "x"}
        self.assertEqual(
            unload_payloads(status, fallback = "unsloth/Qwen3.8-27B-GGUF"),
            [{"model_path": "/root/.cache/x.gguf"}, {"model_path": "unsloth/other"}],
        )

    def test_falls_back_to_the_config_repo_when_status_lists_none(self):
        self.assertEqual(
            unload_payloads({"serving_checkpoints": []}, fallback = "unsloth/Qwen3.8-27B-GGUF"),
            [{"model_path": "unsloth/Qwen3.8-27B-GGUF"}],
        )
        self.assertEqual(unload_payloads({}, fallback = "repo"), [{"model_path": "repo"}])


class VerifyStatusTests(unittest.TestCase):
    def good_status(self) -> dict:
        return {
            "is_gguf": True,
            "context_length": 2048,
            "requested_context_length": 2048,
            "speculative_type": "off",
            "parallel_slots": 1,
            "resident_on_gpu": True,
            "supports_tools": True,
        }

    def test_accepts_exact_status(self):
        self.assertEqual(verify_loaded_status(self.good_status(), context_length = 2048), [])

    def test_reports_every_mismatch_and_missing_field(self):
        status = self.good_status()
        status["context_length"] = 4096
        status["speculative_type"] = "ngram"
        del status["resident_on_gpu"]
        problems = verify_loaded_status(status, context_length = 2048)
        joined = "\n".join(problems)
        self.assertIn("context_length", joined)
        self.assertIn("speculative_type", joined)
        self.assertIn("resident_on_gpu", joined)

    def test_missing_slot_count_is_a_problem_not_a_pass(self):
        status = self.good_status()
        del status["parallel_slots"]
        self.assertTrue(any("parallel_slots" in p for p in verify_loaded_status(status, context_length = 2048)))


class LlamaServerFlagTests(unittest.TestCase):
    def test_accepts_one_slot_exact_context_and_no_shift(self):
        cmd = ["llama-server", "-m", "x.gguf", "--parallel", "1", "--no-context-shift", "-c", "2048"]
        self.assertEqual(llama_server_flag_problems(cmd, context_length = 2048), [])

    def test_accepts_long_flag_spellings(self):
        cmd = ["llama-server", "-np", "1", "--no-context-shift", "--ctx-size", "4096"]
        self.assertEqual(llama_server_flag_problems(cmd, context_length = 4096), [])

    def test_reports_shift_slots_and_context_problems(self):
        cmd = ["llama-server", "--parallel", "4", "--context-shift", "-c", "8192"]
        joined = "\n".join(llama_server_flag_problems(cmd, context_length = 2048))
        self.assertIn("context shift", joined)
        self.assertIn("parallel", joined)
        self.assertIn("-c", joined)

    def test_missing_flags_are_problems(self):
        problems = llama_server_flag_problems(["llama-server", "-m", "x.gguf"], context_length = 2048)
        self.assertEqual(len(problems), 3)


class CompletionPayloadTests(unittest.TestCase):
    messages = [{"role": "user", "content": "hi"}]

    def test_native_payload_uses_checkpoint_policy_on_a_saved_thread(self):
        payload = native_completion_payload(
            self.messages, thread_id = "t1", user_message_id = "u1", max_tokens = 512, seed = 7
        )
        self.assertEqual(payload["context_overflow"], "truncate_oldest")
        self.assertEqual(payload["context_policy"], "checkpoint")
        self.assertEqual(payload["thread_id"], "t1")
        self.assertEqual(payload["session_id"], "t1")
        self.assertEqual(payload["user_message_id"], "u1")
        self.assertTrue(payload["stream"])
        self.assertIs(payload["enable_thinking"], False)
        self.assertEqual(payload["max_tokens"], 512)
        self.assertEqual(payload["seed"], 7)
        self.assertNotIn("compact_context", payload)
        self.assertNotIn("tools", payload)
        self.assertNotIn("compaction_headroom_ratio", payload)

    def test_forced_compaction_needs_an_explicit_smoke_tag(self):
        with self.assertRaises(AdapterError):
            native_completion_payload(self.messages, thread_id = "t1", force_compaction = True)
        payload = native_completion_payload(
            self.messages, thread_id = "t1", force_compaction = True, smoke_tag = "forced-smoke"
        )
        self.assertIs(payload["compact_context"], True)

    def test_native_payload_requires_a_thread(self):
        with self.assertRaises(AdapterError):
            native_completion_payload(self.messages, thread_id = "")

    def test_baseline_payload_fails_closed_with_no_native_state(self):
        payload = baseline_completion_payload(self.messages, max_tokens = 512, seed = 7)
        self.assertEqual(payload["context_overflow"], "error")
        self.assertIs(payload["enable_tools"], False)
        for key in ("thread_id", "session_id", "context_policy", "compact_context", "rag_scope"):
            self.assertNotIn(key, payload)


class MergeContextTruncationTests(unittest.TestCase):
    """Port of studio/frontend/src/features/chat/utils/context-truncation.ts mergeContextTruncation."""

    def test_first_chunk_is_taken_as_is(self):
        incoming = {"fits": True, "dropped_messages": 3}
        self.assertEqual(merge_context_truncation(None, incoming), incoming)

    def test_merge_accumulates_and_keeps_checkpoint_sticky(self):
        first = {
            "fits": True,
            "dropped_messages": 4,
            "checkpoint_started": True,
            "prompt_tokens_before": 3000,
            "prompt_tokens_after": 900,
            "archived_messages": 4,
            "boundary_messages": 4,
        }
        second = {
            "fits": True,
            "dropped_messages": 1,
            "checkpoint_started": False,
            "prompt_tokens_before": 1200,
            "prompt_tokens_after": 1000,
            "recalled_chunks": 2,
            "boundary_messages": 5,
        }
        merged = merge_context_truncation(first, second)
        self.assertEqual(merged["dropped_messages"], 5)
        self.assertIs(merged["checkpoint_started"], True)
        self.assertEqual(merged["prompt_tokens_before"], 3000)
        self.assertEqual(merged["prompt_tokens_after"], 1000)
        self.assertEqual(merged["archived_messages"], 4)
        self.assertEqual(merged["recalled_chunks"], 2)
        self.assertEqual(merged["boundary_messages"], 5)

    def test_successful_fit_drops_failed_fit_diagnosis(self):
        failed = {"fits": False, "dropped_messages": 0, "irreducible_tokens": 9000, "latest_turn_tokens": 8000}
        merged = merge_context_truncation(failed, {"fits": True, "dropped_messages": 2})
        self.assertNotIn("irreducible_tokens", merged)
        self.assertNotIn("latest_turn_tokens", merged)

    def test_inputs_are_not_mutated(self):
        first = {"fits": True, "dropped_messages": 1}
        merge_context_truncation(first, {"fits": True, "dropped_messages": 1})
        self.assertEqual(first, {"fits": True, "dropped_messages": 1})


class ParseSseTests(unittest.TestCase):
    def test_collects_text_truncation_and_final_usage_once(self):
        lines = sse(
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"context_truncated": {"fits": True, "dropped_messages": 4, "checkpoint_started": True}},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}], "usage": {"prompt_tokens": 900, "completion_tokens": 1}},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 900, "completion_tokens": 2}},
            "[DONE]",
        )
        result = parse_sse_lines(lines)
        self.assertEqual(result.text, "Hello")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.usage, {"prompt_tokens": 900, "completion_tokens": 2})
        self.assertTrue(result.done)
        self.assertEqual(result.context_truncation["dropped_messages"], 4)
        self.assertIs(result.context_truncation["checkpoint_started"], True)
        self.assertEqual(len(result.events), 5)

    def test_keeps_reasoning_out_of_answer_text(self):
        lines = sse(
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
            {"choices": [{"delta": {"content": "answer"}}]},
            "[DONE]",
        )
        result = parse_sse_lines(lines)
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.reasoning, "thinking")

    def test_error_payload_is_surfaced(self):
        lines = sse({"error": {"message": "context_length_exceeded", "code": "context_length_exceeded"}})
        result = parse_sse_lines(lines)
        self.assertEqual(result.error["code"], "context_length_exceeded")
        self.assertFalse(result.done)

    def test_ignores_comments_and_event_lines(self):
        lines = [": keepalive", "event: message", *sse({"choices": [{"delta": {"content": "x"}}]}, "[DONE]")]
        self.assertEqual(parse_sse_lines(lines).text, "x")

    def test_malformed_json_raises(self):
        with self.assertRaises(AdapterError):
            parse_sse_lines(["data: {not json"])


class StoredRowTests(unittest.TestCase):
    def test_user_row_round_trips_ids_parent_and_timestamp(self):
        row = stored_row("t1", "m2", "user", "hello", parent_id = "m1", created_at = 1700000000000)
        self.assertEqual(
            row,
            {
                "id": "m2",
                "threadId": "t1",
                "parentId": "m1",
                "role": "user",
                "content": [{"type": "text", "text": "hello"}],
                "metadata": None,
                "createdAt": 1700000000000,
            },
        )

    def test_rejects_unsupported_roles(self):
        with self.assertRaises(AdapterError):
            stored_row("t1", "m1", "tool", "x", parent_id = None, created_at = 1)

    def test_assistant_row_saves_new_fit_under_custom(self):
        fit = {"fits": True, "dropped_messages": 4, "boundary_messages": 4, "checkpoint_started": True}
        row, carried = assistant_row(
            "t1", "a1", "reply", parent_id = "u1", created_at = 2, truncation = fit, previous = None
        )
        custom = row["metadata"]["custom"]
        self.assertEqual(custom["contextTruncation"], fit)
        self.assertEqual(custom["generationStatus"], "completed")
        self.assertFalse(carried)

    def test_assistant_row_without_new_fit_carries_previous_epoch(self):
        previous = {"fits": True, "dropped_messages": 4, "boundary_messages": 4, "checkpoint_started": True, "manual": False}
        row, carried = assistant_row(
            "t1", "a2", "reply", parent_id = "u2", created_at = 3, truncation = None, previous = previous
        )
        saved = row["metadata"]["custom"]["contextTruncation"]
        self.assertTrue(carried)
        self.assertEqual(saved["boundary_messages"], 4)
        self.assertIs(saved["checkpoint_started"], False)
        self.assertIs(saved["fits"], True)
        self.assertNotIn("manual", saved)
        # The previous record itself is untouched.
        self.assertIs(previous["checkpoint_started"], True)

    def test_assistant_row_with_no_epoch_has_no_truncation(self):
        row, carried = assistant_row(
            "t1", "a1", "reply", parent_id = "u1", created_at = 2, truncation = None, previous = None
        )
        self.assertNotIn("contextTruncation", row["metadata"]["custom"])
        self.assertFalse(carried)

    def test_failed_fit_is_saved_but_never_carried(self):
        failed = {"fits": False, "dropped_messages": 0}
        row, _ = assistant_row("t1", "a1", "r", parent_id = "u1", created_at = 2, truncation = failed, previous = None)
        self.assertEqual(row["metadata"]["custom"]["contextTruncation"], failed)
        row, carried = assistant_row("t1", "a2", "r", parent_id = "u2", created_at = 3, truncation = None, previous = failed)
        self.assertFalse(carried)
        self.assertNotIn("contextTruncation", row["metadata"]["custom"])


def tool_exchange() -> list[dict]:
    """Canonical messages: a plain turn, then a two-step local tool loop ending in text."""
    call = lambda cid, name, args: {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }
    return [
        {"id": "s", "role": "system", "content": "be brief", "created_at": 1},
        {"id": "u0", "role": "user", "content": "hi", "created_at": 2},
        {"id": "a0", "role": "assistant", "content": "hello", "created_at": 3},
        {"id": "u1", "role": "user", "content": "check the build", "created_at": 4},
        {"id": "a1", "role": "assistant", "content": "", "tool_calls": [call("c1", "diag", {"host": "b7"})], "created_at": 5},
        {"id": "t1", "role": "tool", "tool_call_id": "c1", "name": "diag", "content": "BUILD-1 ... CHK-9", "created_at": 6},
        {"id": "a2", "role": "assistant", "content": "one more look", "tool_calls": [call("c2", "logs", {"n": 3})], "created_at": 7},
        {"id": "t2", "role": "tool", "tool_call_id": "c2", "name": "logs", "content": "ok", "created_at": 8},
        {"id": "a3", "role": "assistant", "content": "All good.", "created_at": 9},
        {"id": "u2", "role": "user", "content": "thanks", "created_at": 10},
    ]


def as_wire(messages: list[dict]) -> list[dict]:
    return [{k: v for k, v in m.items() if k not in ("id", "created_at")} for m in messages]


class StoredRowsTests(unittest.TestCase):
    def test_stored_rows_round_trip_tool_exchange_through_wire_messages(self):
        messages = tool_exchange()
        rows = stored_rows("t1", messages)
        # The whole tool loop is one assistant row; parents follow row order.
        self.assertEqual([r["role"] for r in rows], ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual([r["parentId"] for r in rows], [None] + [r["id"] for r in rows[:-1]])
        loop = rows[4]
        self.assertEqual(loop["id"], "t1-a1")
        self.assertEqual(loop["createdAt"], 5)
        self.assertEqual(
            [p["type"] for p in loop["content"]], ["tool-call", "text", "tool-call", "text"]
        )
        self.assertEqual(wire_messages(rows), as_wire(messages))
        # Prefixes cut at user messages give the same rows, so rounds can save incrementally.
        self.assertEqual(stored_rows("t1", messages[:4]), rows[:4])
        tail = stored_rows("t1", messages[4:], parent_id = rows[3]["id"])
        self.assertEqual(rows[:4] + tail, rows)
        self.assertEqual(messages, tool_exchange())

    def test_stored_tool_parts_are_marked_local(self):
        rows = stored_rows("t1", tool_exchange())
        first = rows[4]["content"][0]
        self.assertEqual(
            first,
            {
                "type": "tool-call",
                "toolCallId": "c1",
                "toolName": "diag",
                "args": {"host": "b7"},
                "argsText": json.dumps({"host": "b7"}),
                "result": "BUILD-1 ... CHK-9",
                "provenance": {"source": "local"},
            },
        )
        for part in rows[4]["content"]:
            if part["type"] == "tool-call":
                self.assertEqual(part["provenance"], {"source": "local"})

    def test_stored_rows_refuses_shapes_studio_would_replay_differently(self):
        messages = tool_exchange()
        two_calls = copy.deepcopy(messages)
        two_calls[4]["tool_calls"].append(two_calls[6]["tool_calls"][0])
        missing_result = messages[:5] + messages[9:]
        for bad in (two_calls, missing_result):
            with self.subTest(bad = len(bad)):
                with self.assertRaises(AdapterError):
                    stored_rows("t1", bad)

    def test_has_tool_history(self):
        messages = tool_exchange()
        self.assertTrue(has_tool_history(messages))
        self.assertTrue(has_tool_history(as_wire(messages)))
        self.assertFalse(has_tool_history(messages[:4]))


class ToolHistoryFlagTests(unittest.TestCase):
    def test_studio_tool_history_flag_only_when_requested(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertNotIn("studio_tool_history", native_completion_payload(msgs, thread_id = "t"))
        self.assertNotIn("studio_tool_history", baseline_completion_payload(msgs))
        native = native_completion_payload(msgs, thread_id = "t", studio_tool_history = True)
        baseline = baseline_completion_payload(msgs, studio_tool_history = True)
        self.assertIs(native["studio_tool_history"], True)
        self.assertIs(baseline["studio_tool_history"], True)
        self.assertEqual(baseline["context_overflow"], "error")
        self.assertIs(baseline["enable_tools"], False)
        self.assertNotIn("thread_id", baseline)


if __name__ == "__main__":
    unittest.main()
