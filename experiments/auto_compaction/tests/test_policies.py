"""Turn groups and the shared tool-result cap. Pure: no Studio, model or network."""

import copy
import unittest

from experiments.auto_compaction.policies import (
    OMISSION_MARKER,
    CannotFit,
    cap_source,
    cap_tool_text,
    split_prefix,
    MASK_PLACEHOLDER,
    MaskState,
    TrimState,
    mask_fit,
    trim_fit,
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


def count_words(messages: list[dict]) -> int:
    return sum(len((m.get("content") or "").split()) for m in messages)


def plain_transcript(n: int, per_message: int = 5, prefix_words: int = 2):
    """System prompt plus n groups of (user, assistant), each message ``per_message`` words."""
    body = " ".join(["w"] * per_message)
    messages = [msg("system", " ".join(["s"] * prefix_words), "sys")]
    for i in range(n):
        messages.append(msg("user", body, f"u{i}"))
        messages.append(msg("assistant", body, f"a{i}"))
    return split_prefix(messages)


def tool_transcript(n: int, tool_words: int = 20):
    """System prompt plus n groups of user, assistant tool call, tool result, assistant text."""
    messages = [msg("system", "sys prompt", "sys")]
    for i in range(n):
        messages += [
            msg("user", "ask", f"u{i}"),
            msg("assistant", "calling", f"c{i}", tool_calls = [{"id": f"t{i}"}]),
            msg("tool", " ".join(["r"] * tool_words), f"r{i}", tool_call_id = f"t{i}", name = "f"),
            msg("assistant", "done", f"a{i}"),
        ]
    return split_prefix(messages)


def ids(messages: list[dict]) -> list[str]:
    return [m["id"] for m in messages]


class TrimTests(unittest.TestCase):
    def test_trim_keeps_prefix_and_newest_group_and_evicts_oldest_first(self):
        prefix, groups = plain_transcript(5)  # 2 + 5 * 10 = 52
        state = TrimState()
        out = trim_fit(prefix, groups, state, budget = 32, count = count_words, k_mode = "one_group")
        self.assertEqual(ids(out), ["sys", "u2", "a2", "u3", "a3", "u4", "a4"])
        self.assertEqual(state.evicted_groups, 2)
        out = trim_fit(prefix, groups, TrimState(), budget = 12, count = count_words, k_mode = "one_group")
        self.assertEqual(ids(out), ["sys", "u4", "a4"])

    def test_trim_does_not_mutate_inputs(self):
        prefix, groups = plain_transcript(4)
        before = copy.deepcopy((prefix, [g.messages for g in groups]))
        trim_fit(prefix, groups, TrimState(), budget = 22, count = count_words, k_mode = "one_group")
        self.assertEqual(before, (prefix, [g.messages for g in groups]))

    def test_trim_is_persistent_and_never_restores_evicted_groups(self):
        prefix, groups = plain_transcript(5)
        state = TrimState()
        trim_fit(prefix, groups, state, budget = 32, count = count_words, k_mode = "one_group")
        out = trim_fit(prefix, groups, state, budget = 10_000, count = count_words, k_mode = "one_group")
        self.assertEqual(ids(out), ["sys", "u2", "a2", "u3", "a3", "u4", "a4"])
        self.assertEqual(state.evicted_groups, 2)

    def test_k_modes_differ(self):
        prefix, groups = plain_transcript(6)  # 2 + 60 = 62, budget one group lower
        one, half = TrimState(), TrimState()
        trim_fit(prefix, groups, one, budget = 52, count = count_words, k_mode = "one_group")
        trim_fit(prefix, groups, half, budget = 52, count = count_words, k_mode = "half_evictable")
        self.assertEqual(one.evicted_groups, 1)
        self.assertEqual(half.evicted_groups, 3)

    def test_unknown_k_mode_is_rejected(self):
        prefix, groups = plain_transcript(3)
        with self.assertRaises(ValueError):
            trim_fit(prefix, groups, TrimState(), budget = 1, count = count_words, k_mode = "nope")

    def test_trim_never_separates_a_call_from_its_result(self):
        prefix, groups = tool_transcript(5)
        state = TrimState()
        for budget in (60, 40, 30):
            out = trim_fit(prefix, groups, state, budget = budget, count = count_words, k_mode = "one_group")
            calls = {c["id"] for m in out for c in m.get("tool_calls") or []}
            for m in out:
                if m["role"] == "tool":
                    self.assertIn(m["tool_call_id"], calls)

    def test_trim_cannot_fit_newest_group_raises(self):
        prefix, groups = plain_transcript(3)
        state = TrimState()
        with self.assertRaises(CannotFit) as ctx:
            trim_fit(prefix, groups, state, budget = 11, count = count_words, k_mode = "one_group")
        self.assertEqual(
            ctx.exception.detail,
            {"reason": "newest_group_over_budget", "group_index": 2, "tokens": 12, "budget": 11},
        )
        self.assertEqual(state.evicted_groups, 0)


class MaskTests(unittest.TestCase):
    def test_mask_changes_only_old_tool_bodies_then_falls_back_to_trim(self):
        prefix, groups = tool_transcript(4)
        source = copy.deepcopy([g.messages for g in groups])
        full = count_words(prefix + [m for g in groups for m in g.messages])
        state = MaskState(masked_ids = set(), trim = TrimState())
        # Enough budget for all three eligible tool bodies masked, not for everything.
        placeholder = len(MASK_PLACEHOLDER.split())
        budget = full - 3 * (20 - placeholder)
        out = mask_fit(
            prefix, groups, state, budget = budget, count = count_words, keep_recent = 1, k_mode = "one_group"
        )
        self.assertEqual(state.trim.evicted_groups, 0)
        self.assertEqual(state.masked_ids, {"r0", "r1", "r2"})
        self.assertEqual(ids(out), ids(prefix + [m for g in groups for m in g.messages]))
        by_id = {m["id"]: m for m in out}
        for g in source:
            for original in g:
                got = by_id[original["id"]]
                if original["id"] in state.masked_ids:
                    self.assertEqual(got["content"], MASK_PLACEHOLDER)
                    self.assertEqual({**got, "content": None}, {**original, "content": None})
                else:
                    self.assertEqual(got, original)
        # Inputs are never mutated.
        self.assertEqual([g.messages for g in groups], source)
        # One word tighter: nothing eligible is left, so Trim takes over and masks stay.
        out = mask_fit(
            prefix, groups, state, budget = budget - 1, count = count_words, keep_recent = 1, k_mode = "one_group"
        )
        self.assertEqual(state.trim.evicted_groups, 1)
        self.assertEqual(ids(out)[:2], ["sys", "u1"])
        self.assertEqual({m["id"]: m for m in out}["r1"]["content"], MASK_PLACEHOLDER)

    def test_mask_stops_as_soon_as_it_fits(self):
        prefix, groups = tool_transcript(4)
        full = count_words(prefix + [m for g in groups for m in g.messages])
        state = MaskState(masked_ids = set(), trim = TrimState())
        mask_fit(prefix, groups, state, budget = full - 1, count = count_words, keep_recent = 1, k_mode = "one_group")
        self.assertEqual(state.masked_ids, {"r0"})

    def test_mask_persists_across_calls(self):
        prefix, groups = tool_transcript(4)
        state = MaskState(masked_ids = set(), trim = TrimState())
        mask_fit(prefix, groups, state, budget = 60, count = count_words, keep_recent = 1, k_mode = "one_group")
        masked = set(state.masked_ids)
        self.assertTrue(masked)
        out = mask_fit(prefix, groups, state, budget = 10_000, count = count_words, keep_recent = 1, k_mode = "one_group")
        self.assertEqual(state.masked_ids, masked)
        for m in out:
            if m["id"] in masked:
                self.assertEqual(m["content"], MASK_PLACEHOLDER)

    def test_mask_keep_recent_counts_groups_not_yet_evicted(self):
        prefix, groups = tool_transcript(4)
        state = MaskState(masked_ids = set(), trim = TrimState(evicted_groups = 2))
        with self.assertRaises(CannotFit):
            mask_fit(prefix, groups, state, budget = 1, count = count_words, keep_recent = 1, k_mode = "one_group")
        self.assertEqual(state.masked_ids, {"r2"})

    def test_mask_without_tool_messages_behaves_like_trim(self):
        prefix, groups = plain_transcript(5)
        state = MaskState(masked_ids = set(), trim = TrimState())
        out = mask_fit(prefix, groups, state, budget = 32, count = count_words, keep_recent = 1, k_mode = "one_group")
        expected = trim_fit(prefix, groups, TrimState(), budget = 32, count = count_words, k_mode = "one_group")
        self.assertEqual(out, expected)
        self.assertEqual(state.masked_ids, set())
        self.assertEqual(state.trim.evicted_groups, 2)


if __name__ == "__main__":
    unittest.main()
