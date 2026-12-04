"""Turn groups and the shared tool-result cap. Pure: no Studio, model or network."""

import copy
import unittest

from experiments.auto_compaction.policies import (
    OMISSION_MARKER,
    CannotFit,
    cap_source,
    cap_tool_text,
    split_prefix,
)


def words(text: str) -> int:
    return len(text.split())


def msg(role: str, content: str, mid: str, **extra) -> dict:
    return {"role": role, "content": content, "id": mid, "created_at": 0, **extra}


class GroupTests(unittest.TestCase):
    def test_groups_start_at_each_user_message(self):
        messages = [
            msg("system", "s", "m0"),
            msg("user", "u1", "m1"),
            msg("assistant", "a1", "m2"),
            msg("user", "u2", "m3"),
            msg("assistant", "", "m4", tool_calls = [{"id": "t1", "type": "function"}]),
            msg("tool", "result", "m5", tool_call_id = "t1", name = "f"),
            msg("assistant", "a2b", "m6"),
        ]
        prefix, groups = split_prefix(messages)
        self.assertEqual([m["id"] for m in prefix], ["m0"])
        self.assertEqual(len(groups), 2)
        self.assertEqual([g.index for g in groups], [0, 1])
        self.assertEqual(len(groups[0].messages), 2)
        self.assertEqual(len(groups[1].messages), 4)

    def test_tool_result_without_call_is_rejected(self):
        messages = [
            msg("user", "u1", "m1"),
            msg("tool", "result", "m2", tool_call_id = "t9", name = "f"),
        ]
        with self.assertRaises(ValueError):
            split_prefix(messages)

    def test_tool_call_in_earlier_group_does_not_match(self):
        messages = [
            msg("user", "u1", "m1"),
            msg("assistant", "", "m2", tool_calls = [{"id": "t1"}]),
            msg("user", "u2", "m3"),
            msg("tool", "result", "m4", tool_call_id = "t1", name = "f"),
        ]
        with self.assertRaises(ValueError):
            split_prefix(messages)


class CapTests(unittest.TestCase):
    def test_cap_passes_short_text_through(self):
        text = " ".join(f"w{i}" for i in range(10))
        out = cap_tool_text(text, 20, words)
        self.assertFalse(out.capped)
        self.assertEqual(out.text, text)
        self.assertEqual(out.omitted_chars, 0)
        self.assertEqual(out.original_tokens, 10)
        self.assertEqual(out.final_tokens, 10)

    def test_cap_keeps_head_tail_and_marker_within_cap(self):
        text = " ".join(f"w{i}" for i in range(500))
        out = cap_tool_text(text, 60, words)
        self.assertTrue(out.capped)
        self.assertLessEqual(out.final_tokens, 60)
        self.assertEqual(out.final_tokens, words(out.text))
        self.assertEqual(out.original_tokens, 500)
        self.assertTrue(out.text.startswith("w0 "))
        self.assertTrue(out.text.endswith("w499"))
        self.assertIn(OMISSION_MARKER.format(omitted = out.omitted_chars), out.text)
        self.assertEqual(len(out.text), len(text) - out.omitted_chars + len(OMISSION_MARKER.format(omitted = out.omitted_chars)))

    def test_cap_handles_unicode_and_exact_boundary(self):
        exact = " ".join(f"w{i}" for i in range(20))
        self.assertEqual(cap_tool_text(exact, 20, words).text, exact)
        text = "é漢🙂" * 100
        cap = 150
        out = cap_tool_text(text, cap, len)
        self.assertTrue(out.capped)
        self.assertLessEqual(out.final_tokens, cap)
        marker = OMISSION_MARKER.format(omitted = out.omitted_chars)
        head, tail = out.text.split(marker)
        self.assertTrue(text.startswith(head))
        self.assertTrue(text.endswith(tail))
        self.assertEqual(len(head) + len(tail) + out.omitted_chars, len(text))

    def test_cap_too_small_for_marker_raises(self):
        with self.assertRaises(CannotFit) as ctx:
            cap_tool_text("x" * 1000, 5, len)
        self.assertIn("reason", ctx.exception.detail)

    def test_cap_source_caps_only_tool_messages_and_leaves_input_untouched(self):
        long = " ".join(f"w{i}" for i in range(500))
        messages = [
            msg("user", long, "m1"),
            msg("assistant", "", "m2", tool_calls = [{"id": "t1"}]),
            msg("tool", long, "m3", tool_call_id = "t1", name = "f"),
            msg("tool", "short", "m4", tool_call_id = "t1", name = "f"),
        ]
        before = copy.deepcopy(messages)
        out, capped = cap_source(messages, 60, words)
        self.assertEqual(messages, before)
        self.assertEqual(out[0]["content"], long)
        self.assertLessEqual(words(out[2]["content"]), 60)
        self.assertEqual(out[3]["content"], "short")
        self.assertEqual(set(capped), {"m3", "m4"})
        self.assertTrue(capped["m3"].capped)
        self.assertFalse(capped["m4"].capped)

    def test_cap_source_rejects_non_string_tool_content(self):
        messages = [msg("tool", "x", "m1", tool_call_id = "t1", name = "f")]
        messages[0]["content"] = [{"type": "text", "text": "x"}]
        with self.assertRaises(ValueError):
            cap_source(messages, 60, words)


if __name__ == "__main__":
    unittest.main()
