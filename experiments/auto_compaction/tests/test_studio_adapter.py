"""Request builders, SSE parsing and saved-row metadata. Pure: no server, no network."""

import json
import unittest

from experiments.auto_compaction.studio_adapter import (
    AdapterError,
    assistant_row,
    baseline_completion_payload,
    gpu_pin_problems,
    llama_cpp_pins,
    parse_nvidia_smi,
    llama_server_flag_problems,
    load_payload,
    merge_context_truncation,
    native_completion_payload,
    parse_sse_lines,
    stored_row,
    tool_exchange_row,
    tool_history_problems,
    wire_messages,
    unload_payloads,
    verify_loaded_status,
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


class LlamaCppPinsTests(unittest.TestCase):
    release = "b12858-mix-86f7dbf"
    status = {
        "llama_cpp_installed_tag": "b12858",
        "llama_cpp_latest_tag": "b12966-mix-e49c75f",
        "llama_cpp_prebuilt_stale": False,
    }
    marker = {
        "tag": "b12858",
        "release_tag": "b12858-mix-86f7dbf",
        "binary_release_tag": "b12858-mix-86f7dbf",
        "source_commit": "35002c6ef6f78c1014f06f26ee2bd7c20d2389d1",
        "installed_at_utc": "2026-12-03T23:50:00Z",
        "runtime_files": {"llama-server": {"sha256": "ab"}},
    }

    def test_matching_release_is_recorded_without_problems(self):
        pins = llama_cpp_pins(self.status, self.marker, release = self.release)
        self.assertEqual(pins["pinned_release"], self.release)
        self.assertEqual(pins["installed_tag"], "b12858")
        self.assertEqual(pins["latest_tag"], "b12966-mix-e49c75f")
        self.assertEqual(pins["prebuilt_info"]["runtime_files"], {"llama-server": {"sha256": "ab"}})
        self.assertEqual(pins["problems"], [])

    def test_stale_is_recorded_but_expected_once_pinned(self):
        # Studio flags any build >= 3 days behind the newest release; a pin gets there by design.
        pins = llama_cpp_pins({**self.status, "llama_cpp_prebuilt_stale": True}, self.marker, release = self.release)
        self.assertIs(pins["prebuilt_stale"], True)
        self.assertEqual(pins["problems"], [])

    def test_a_different_installed_release_is_a_problem(self):
        newer = {**self.marker, "tag": "b12966", "release_tag": "b12966-mix-e49c75f", "binary_release_tag": "b12966-mix-e49c75f"}
        pins = llama_cpp_pins({**self.status, "llama_cpp_installed_tag": "b12966"}, newer, release = self.release)
        joined = "\n".join(pins["problems"])
        self.assertIn("b12966-mix-e49c75f", joined)
        self.assertIn(self.release, joined)
        self.assertIn("llama_cpp_installed_tag", joined)

    def test_a_mismatched_binary_release_is_a_problem(self):
        mixed = {**self.marker, "binary_release_tag": "b12966-mix-e49c75f"}
        pins = llama_cpp_pins(self.status, mixed, release = self.release)
        self.assertTrue(any("binary_release_tag" in p for p in pins["problems"]))

    def test_missing_marker_or_tag_is_a_problem(self):
        pins = llama_cpp_pins({}, None, release = self.release)
        self.assertIsNone(pins["installed_tag"])
        self.assertIsNone(pins["prebuilt_info"])
        joined = "\n".join(pins["problems"])
        self.assertIn("llama_cpp_installed_tag", joined)
        self.assertIn("UNSLOTH_PREBUILT_INFO.json", joined)


NVIDIA_SMI_A100 = "NVIDIA A100-SXM4-40GB, 8.0, 40960 MiB, 580.82.07\n"
NVIDIA_SMI_L4 = "NVIDIA L4, 8.9, 23034 MiB, 580.82.07\n"


class GpuPinTests(unittest.TestCase):
    def test_parses_nvidia_smi_csv(self):
        self.assertEqual(
            parse_nvidia_smi(NVIDIA_SMI_A100),
            [{"name": "NVIDIA A100-SXM4-40GB", "compute_capability": "8.0", "memory_total": "40960 MiB", "driver_version": "580.82.07"}],
        )
        self.assertEqual(parse_nvidia_smi("\n"), [])

    def test_one_matching_gpu_passes(self):
        gpus = parse_nvidia_smi(NVIDIA_SMI_A100)
        self.assertEqual(gpu_pin_problems(gpus, name = "A100", compute_capability = "8.0"), [])

    def test_a_different_gpu_is_refused(self):
        problems = gpu_pin_problems(parse_nvidia_smi(NVIDIA_SMI_L4), name = "A100", compute_capability = "8.0")
        joined = "\n".join(problems)
        self.assertIn("NVIDIA L4", joined)
        self.assertIn("8.9", joined)

    def test_same_name_different_capability_is_refused(self):
        odd = parse_nvidia_smi("NVIDIA A100 MIG, 9.0, 1 MiB, 1\n")
        self.assertTrue(gpu_pin_problems(odd, name = "A100", compute_capability = "8.0"))

    def test_needs_exactly_one_gpu(self):
        self.assertTrue(gpu_pin_problems([], name = "A100", compute_capability = "8.0"))
        two = parse_nvidia_smi(NVIDIA_SMI_A100 * 2)
        self.assertTrue(any("exactly one" in p for p in gpu_pin_problems(two, name = "A100", compute_capability = "8.0")))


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


class ToolHistoryTests(unittest.TestCase):
    def row(self):
        return tool_exchange_row(
            "t1",
            "a1",
            parent_id = "u1",
            created_at = 5,
            call_id = "call_1",
            tool_name = "lookup_record",
            args = {"record": "crate-12"},
            result = "Crate 12 seal: KESTREL-5508",
            text = "I looked it up.",
        )

    def test_stored_row_uses_studio_tool_call_parts(self):
        row = self.row()
        self.assertEqual(row["role"], "assistant")
        self.assertEqual(
            row["content"],
            [
                {
                    "type": "tool-call",
                    "toolCallId": "call_1",
                    "toolName": "lookup_record",
                    "args": {"record": "crate-12"},
                    "argsText": '{"record": "crate-12"}',
                    "result": "Crate 12 seal: KESTREL-5508",
                },
                {"type": "text", "text": "I looked it up."},
            ],
        )
        self.assertEqual(row["metadata"], {"custom": {"generationStatus": "completed"}})

    def test_wire_form_matches_the_frontend_split(self):
        user = stored_row("t1", "u1", "user", "check crate 12", parent_id = None, created_at = 4)
        wire = wire_messages([user, self.row()])
        self.assertEqual(
            wire,
            [
                {"role": "user", "content": "check crate 12"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup_record", "arguments": '{"record": "crate-12"}'},
                        }
                    ],
                },
                {"role": "tool", "content": "Crate 12 seal: KESTREL-5508", "tool_call_id": "call_1", "name": "lookup_record"},
                {"role": "assistant", "content": "I looked it up."},
            ],
        )
        self.assertEqual(tool_history_problems(wire), [])

    def test_exchange_without_text_has_no_trailing_assistant(self):
        row = tool_exchange_row(
            "t1", "a1", parent_id = None, created_at = 1, call_id = "c", tool_name = "x", args = {}, result = "r", text = ""
        )
        self.assertEqual([m["role"] for m in wire_messages([row])], ["assistant", "tool"])

    def test_structure_problems_are_reported(self):
        orphan_result = [{"role": "tool", "tool_call_id": "zzz", "content": "r"}]
        self.assertTrue(any("zzz" in p for p in tool_history_problems(orphan_result)))
        unanswered = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
            {"role": "user", "content": "next"},
        ]
        self.assertTrue(any("c1" in p for p in tool_history_problems(unanswered)))
        bad_args = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "x", "arguments": "{nope"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "r"},
        ]
        self.assertTrue(any("arguments" in p for p in tool_history_problems(bad_args)))

    def test_native_payload_can_mark_studio_tool_history(self):
        payload = native_completion_payload([{"role": "user", "content": "x"}], thread_id = "t", studio_tool_history = True)
        self.assertIs(payload["studio_tool_history"], True)
        self.assertNotIn("tools", payload)
        self.assertNotIn("studio_tool_history", native_completion_payload([{"role": "user", "content": "x"}], thread_id = "t"))


if __name__ == "__main__":
    unittest.main()
