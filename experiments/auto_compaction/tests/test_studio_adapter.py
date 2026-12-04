"""Request builders, SSE parsing and saved-row metadata. Pure: no server, no network."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiments.auto_compaction.studio_adapter import (
    AdapterError,
    StreamResult,
    GpuMemorySampler,
    assistant_row,
    baseline_completion_payload,
    gpu_pin_problems,
    has_tool_history,
    llama_cpp_pins,
    parse_nvidia_smi,
    llama_server_flag_problems,
    load_payload,
    merge_context_truncation,
    model_revision_problems,
    negative_control_problems,
    native_completion_payload,
    parse_memory_used,
    parse_sse_lines,
    preflight_record_problems,
    stored_row,
    stored_rows,
    summarize_measurements,
    thinking_problems,
    tool_exchange_row,
    tool_history_problems,
    turn_measurement,
    wire_messages,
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

    def test_name_matches_a_whole_model_not_a_prefix(self):
        # "L4" must not accept an L40S: same compute capability 8.9, different GPU.
        l40s = parse_nvidia_smi("NVIDIA L40S, 8.9, 46068 MiB, 580.82.07\n")
        self.assertTrue(gpu_pin_problems(l40s, name = "L4", compute_capability = "8.9"))
        self.assertEqual(gpu_pin_problems(parse_nvidia_smi(NVIDIA_SMI_L4), name = "L4", compute_capability = "8.9"), [])
        self.assertEqual(gpu_pin_problems(parse_nvidia_smi(NVIDIA_SMI_A100), name = "A100", compute_capability = "8.0"), [])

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



TIMINGS = {"prompt_n": 321, "prompt_ms": 880.0, "prompt_per_second": 364.8, "predicted_n": 36, "predicted_ms": 2457.6, "predicted_per_second": 14.2}


class FakeClock:
    """Each call advances by the next step; the parse reads it once per data line it acts on."""

    def __init__(self, *times):
        self.times = list(times)

    def __call__(self):
        return self.times.pop(0)


class StreamTimingTests(unittest.TestCase):
    def test_keeps_the_last_llama_cpp_timings(self):
        lines = sse(
            {"choices": [{"delta": {"content": "a"}}], "timings": {"prompt_n": 1}},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 321}, "timings": TIMINGS},
            "[DONE]",
        )
        self.assertEqual(parse_sse_lines(lines).timings, TIMINGS)

    def test_records_time_to_first_token_and_elapsed_from_the_start(self):
        lines = sse(
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "Hi"}}]},
            {"choices": [{"delta": {"content": " there"}}]},
            "[DONE]",
        )
        # start 10.0; first content at 11.5; end of stream at 13.0
        result = parse_sse_lines(lines, clock = FakeClock(11.5, 13.0), started = 10.0)
        self.assertAlmostEqual(result.first_token_seconds, 1.5)
        self.assertAlmostEqual(result.elapsed_seconds, 3.0)

    def test_without_a_clock_nothing_is_timed(self):
        result = parse_sse_lines(sse({"choices": [{"delta": {"content": "x"}}]}, "[DONE]"))
        self.assertIsNone(result.first_token_seconds)
        self.assertIsNone(result.elapsed_seconds)

    def test_reasoning_counts_as_the_first_token(self):
        lines = sse({"choices": [{"delta": {"reasoning_content": "hm"}}]}, "[DONE]")
        result = parse_sse_lines(lines, clock = FakeClock(2.0, 3.0), started = 1.0)
        self.assertAlmostEqual(result.first_token_seconds, 1.0)


class TurnMeasurementTests(unittest.TestCase):
    def test_combines_client_timing_usage_and_llama_cpp_rates(self):
        lines = sse(
            {"choices": [{"delta": {"content": "x"}}]},
            {"choices": [], "usage": {"prompt_tokens": 321, "completion_tokens": 36}, "timings": TIMINGS},
            "[DONE]",
        )
        m = turn_measurement(parse_sse_lines(lines, clock = FakeClock(12.0, 14.5), started = 10.0))
        self.assertEqual(m["prompt_tokens"], 321)
        self.assertEqual(m["completion_tokens"], 36)
        self.assertEqual(m["prompt_per_second"], 364.8)
        self.assertEqual(m["predicted_per_second"], 14.2)
        self.assertAlmostEqual(m["first_token_seconds"], 2.0)
        self.assertAlmostEqual(m["elapsed_seconds"], 4.5)
        # 2.0 s to the first token, 0.88 s of it llama.cpp prompt processing: the rest is Studio
        # (token counting, archive embedding, recall) plus transport.
        self.assertAlmostEqual(m["studio_overhead_seconds"], 1.12)

    def test_missing_pieces_stay_none(self):
        m = turn_measurement(parse_sse_lines(sse({"choices": [{"delta": {"content": "x"}}]}, "[DONE]")))
        self.assertIsNone(m["studio_overhead_seconds"])
        self.assertIsNone(m["prompt_per_second"])
        self.assertIsNone(m["prompt_tokens"])


class GpuMemoryTests(unittest.TestCase):
    def test_parses_memory_used(self):
        self.assertEqual(parse_memory_used("15934\n"), [15934])
        self.assertEqual(parse_memory_used("100\n200\n"), [100, 200])

    def test_keeps_the_peak_per_gpu_and_counts_failures(self):
        readings = iter([[1000], RuntimeError("nvidia-smi gone"), [16000], [9000]])

        def read():
            value = next(readings)
            if isinstance(value, Exception):
                raise value
            return value

        sampler = GpuMemorySampler(read, interval = 60)
        for _ in range(4):
            sampler.sample_once()
        self.assertEqual(sampler.peak_mib, [16000])
        self.assertEqual(sampler.samples, 3)
        self.assertEqual(sampler.errors, 1)

    def test_context_manager_samples_on_entry_and_exit(self):
        calls = []

        def read():
            calls.append(1)
            return [500 * len(calls)]

        with GpuMemorySampler(read, interval = 60) as sampler:
            pass
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(sampler.peak_mib, [500 * len(calls)])

    def test_start_and_stop_span_notebook_cells(self):
        calls = []

        def read():
            calls.append(1)
            return [700]

        sampler = GpuMemorySampler(read, interval = 60)
        self.assertIs(sampler.start(), sampler)
        sampler.stop()
        sampler.stop()  # a second stop (re-run cell) is harmless
        self.assertEqual(sampler.peak_mib, [700])
        self.assertGreaterEqual(sampler.samples, 2)


def call(context, label, wall, *, checkpoint = False, prompt_rate = 300.0, decode_rate = 30.0, overhead = 0.2):
    return {
        "context": context,
        "label": label,
        "wall_time": wall,
        "checkpoint_started": checkpoint,
        "prompt_per_second": prompt_rate,
        "predicted_per_second": decode_rate,
        "first_token_seconds": overhead + 0.5,
        "studio_overhead_seconds": overhead,
    }


class SummarizeMeasurementsTests(unittest.TestCase):
    def setUp(self):
        self.calls = [
            call("constrained_b", "short_control", 200, prompt_rate = 900, decode_rate = 33),
            call("constrained_a", "turn_a", 101, checkpoint = True, overhead = 9.0),
            call("constrained_a", "short_control", 100, prompt_rate = 100, decode_rate = 20),
            call("constrained_a", "turn_b", 102, prompt_rate = 400, decode_rate = 31),
            call("constrained_b", "turn_a", 201, checkpoint = True, overhead = 1.0),
            call("constrained_b", "turn_b", 202, prompt_rate = 1000, decode_rate = 34),
            call("constrained_a", "turn_c", 103, prompt_rate = 500, decode_rate = 32),
        ]
        self.summary = summarize_measurements(
            [{**c, "run_id": "r"} for c in self.calls],
            run_id = "r",
            expected_contexts = ["constrained_a", "constrained_b"],
            preflight = {"constrained_a": {"load_seconds": 194.8}, "constrained_b": {"load_seconds": 40.2}},
            gpu_peak_mib = [17100],
            startup = {"setup_seconds": 600.0, "launch_seconds": 12.5},
            session = {"started": 0.0, "now": 5400.0, "ceiling_hours": 2.0},
        )

    def test_first_call_per_context_is_the_cold_one(self):
        a = self.summary["contexts"]["constrained_a"]
        self.assertEqual(a["load_seconds"], 194.8)
        self.assertEqual(a["first_call"]["label"], "short_control")
        self.assertEqual(a["first_call"]["predicted_per_second"], 20)

    def test_warm_rates_are_medians_of_the_later_calls(self):
        a = self.summary["contexts"]["constrained_a"]["warm"]
        self.assertEqual(a["calls"], 3)
        self.assertEqual(a["median_prompt_per_second"], 400)
        self.assertEqual(a["median_predicted_per_second"], 31)

    def test_first_checkpoint_in_the_process_is_reported_apart(self):
        overhead = self.summary["checkpoint_overhead"]
        self.assertEqual(overhead["first_in_process"]["context"], "constrained_a")
        self.assertEqual(overhead["first_in_process"]["studio_overhead_seconds"], 9.0)
        self.assertEqual(overhead["later"], [{"context": "constrained_b", "label": "turn_a", "studio_overhead_seconds": 1.0}])

    def test_memory_startup_and_session_are_recorded(self):
        self.assertEqual(self.summary["gpu_peak_mib"], [17100])
        self.assertEqual(self.summary["startup"], {"setup_seconds": 600.0, "launch_seconds": 12.5})
        self.assertEqual(self.summary["session"], {"hours": 1.5, "ceiling_hours": 2.0, "within_ceiling": True})
        self.assertIn("full_longest_input", self.summary["deferred"])

    def test_over_the_ceiling_is_flagged(self):
        over = summarize_measurements(
            [], run_id = "r", expected_contexts = ["constrained_a"], preflight = {}, gpu_peak_mib = None, startup = {},
            session = {"started": 0.0, "now": 9000.0, "ceiling_hours": 2.0},
        )
        self.assertIs(over["session"]["within_ceiling"], False)
        self.assertEqual(over["contexts"], {})
        self.assertTrue(over["problems"], "an empty record must not look complete")

    def test_calls_without_rates_are_left_out_of_medians(self):
        calls = [call("constrained_a", "first", 1), {**call("constrained_a", "x", 2), "predicted_per_second": None, "prompt_per_second": None}, call("constrained_a", "y", 3, decode_rate = 40, prompt_rate = 700)]
        calls = [{**c, "run_id": "r"} for c in calls]
        warm = summarize_measurements(calls, run_id = "r", expected_contexts = ["constrained_a"], preflight = {}, gpu_peak_mib = None, startup = {}, session = {"started": 0, "now": 0, "ceiling_hours": 1})["contexts"]["constrained_a"]["warm"]
        self.assertEqual(warm["calls"], 1)  # "x" has no rates; "first" is the cold call
        self.assertEqual(warm["median_predicted_per_second"], 40)


REV = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"
SNAP = f"/root/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/{REV}"


class PreflightRecordTests(unittest.TestCase):
    def write(self, tmp, name, record):
        (Path(tmp) / "preflight").mkdir(exist_ok = True)
        (Path(tmp) / "preflight" / f"{name}.json").write_text(json.dumps(record), encoding = "utf-8")

    def test_a_clean_record_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "constrained_a", {"problems": []})
            self.assertEqual(preflight_record_problems(Path(tmp), "constrained_a"), [])

    def test_recorded_problems_are_returned(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "constrained_a", {"problems": ["installed release_tag is b12966-mix-e49c75f"]})
            problems = preflight_record_problems(Path(tmp), "constrained_a")
            self.assertEqual(len(problems), 1)
            self.assertIn("b12966", problems[0])

    def test_a_missing_or_broken_record_is_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("preflight", preflight_record_problems(Path(tmp), "constrained_b")[0])
            (Path(tmp) / "preflight").mkdir()
            (Path(tmp) / "preflight" / "constrained_b.json").write_text("{", encoding = "utf-8")
            self.assertTrue(preflight_record_problems(Path(tmp), "constrained_b"))
            self.write(tmp, "constrained_b", {"no_problems_key": True})
            self.assertTrue(preflight_record_problems(Path(tmp), "constrained_b"))


class ModelRevisionTests(unittest.TestCase):
    def cmd(self, snapshot = SNAP, mmproj = True):
        cmd = ["llama-server", "-m", f"{snapshot}/Qwen3.8-27B-UD-Q4_K_XL.gguf", "-c", "2048"]
        if mmproj:
            cmd += ["--mmproj", f"{snapshot}/mmproj-F16.gguf"]
        return cmd

    def test_the_pinned_snapshot_passes(self):
        self.assertEqual(model_revision_problems(self.cmd(), revision = REV), [])

    def test_another_snapshot_is_refused(self):
        other = SNAP.replace(REV, "0" * 40)
        problems = model_revision_problems(self.cmd(other), revision = REV)
        self.assertTrue(any("0" * 40 in p for p in problems))
        mixed = self.cmd()[:-1] + [f"{other}/mmproj-F16.gguf"]
        self.assertTrue(any("--mmproj" in p for p in model_revision_problems(mixed, revision = REV)))

    def test_unpinned_or_missing_model_is_refused(self):
        self.assertTrue(model_revision_problems(self.cmd(), revision = None))
        self.assertTrue(model_revision_problems(["llama-server", "-c", "2048"], revision = REV))
        self.assertEqual(model_revision_problems(self.cmd(mmproj = False), revision = REV), [])


class NegativeControlTests(unittest.TestCase):
    def test_a_control_that_checkpointed_and_recalled_counts(self):
        self.assertEqual(negative_control_problems({"checkpoint_started": True, "recalled_chunks": 2}), [])

    def test_a_control_without_a_search_proves_nothing(self):
        self.assertTrue(negative_control_problems({"checkpoint_started": True, "recalled_chunks": 0}))
        self.assertTrue(negative_control_problems({"checkpoint_started": False, "recalled_chunks": 2}))
        self.assertTrue(negative_control_problems(None))


class ThinkingTests(unittest.TestCase):
    def payload(self, enable = False):
        return {"payload": {"messages": [], "chat_template_kwargs": {"enable_thinking": enable, "preserve_thinking": True}}}

    def result(self, reasoning = "", reasoning_tokens = 0):
        usage = {"completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}
        return StreamResult(text = "ok", reasoning = reasoning, usage = usage)

    def test_thinking_off_everywhere_passes(self):
        self.assertEqual(thinking_problems([self.payload(), self.payload()], self.result()), [])

    def test_a_payload_that_allows_thinking_is_refused(self):
        self.assertTrue(thinking_problems([self.payload(), self.payload(enable = True)], self.result()))
        self.assertTrue(thinking_problems([{"payload": {"messages": []}}], self.result()))

    def test_reasoning_output_is_refused(self):
        self.assertTrue(thinking_problems([self.payload()], self.result(reasoning = "hmm")))
        self.assertTrue(thinking_problems([self.payload()], self.result(reasoning_tokens = 12)))


class MeasurementRunTests(unittest.TestCase):
    def summarize(self, calls, **kwargs):
        return summarize_measurements(
            calls,
            run_id = kwargs.pop("run_id", "run-2"),
            expected_contexts = kwargs.pop("expected_contexts", ["constrained_a", "constrained_b"]),
            preflight = {},
            gpu_peak_mib = [1],
            startup = {},
            session = {"started": 0, "now": 0, "ceiling_hours": 1},
        )

    def test_calls_from_another_run_are_ignored(self):
        calls = [
            {**call("constrained_a", "short_control", 1, decode_rate = 11), "run_id": "run-1"},
            {**call("constrained_a", "short_control", 2, decode_rate = 22), "run_id": "run-2"},
        ]
        summary = self.summarize(calls)
        self.assertEqual(summary["contexts"]["constrained_a"]["first_call"]["predicted_per_second"], 22)
        self.assertEqual(summary["calls_used"], 1)

    def test_a_complete_run_has_no_problems(self):
        calls = [
            {**call(ctx, label, wall, checkpoint = label == "turn_a"), "run_id": "run-2"}
            for ctx, base in (("constrained_a", 0), ("constrained_b", 10))
            for label, wall in (("short_control", base + 1), ("turn_a", base + 2), ("turn_b", base + 3))
        ]
        self.assertEqual(self.summarize(calls)["problems"], [])

    def test_missing_contexts_checkpoints_and_timings_are_problems(self):
        calls = [{**call("constrained_a", "short_control", 1, prompt_rate = None, decode_rate = None), "run_id": "run-2"}]
        problems = "\n".join(self.summarize(calls)["problems"])
        self.assertIn("constrained_b", problems)
        self.assertIn("checkpoint", problems)
        self.assertIn("timings", problems)

    def test_an_empty_record_says_so(self):
        problems = self.summarize([])["problems"]
        self.assertTrue(any("no calls" in p for p in problems))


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
