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
    SummaryState,
    TrimState,
    mask_fit,
    shorten_request,
    summary_fit,
    summary_request,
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


TEMPLATE = "T1 T2 {allocation}"  # three words once the allocation is filled in
SHORTEN_TEMPLATE = "Shorten to {allocation} tokens, {words} words."


def uniq_transcript(n: int):
    """System prompt plus n groups of (user, assistant) with unique leading words."""
    messages = [msg("system", "s s", "sys")]
    for i in range(n):
        messages.append(msg("user", f"q{i} a a a a", f"u{i}"))
        messages.append(msg("assistant", f"r{i} b b b b", f"a{i}"))
    return split_prefix(messages)


class FakeSummarizer:
    """``text`` answers update requests; ``shortened`` answers shorten requests (default: ``text``)."""

    def __init__(self, text = None, shortened = None):
        self.requests: list[list[dict]] = []
        self.allocations: list[int] = []
        self.steps: list[str] = []
        self.text = text
        self.shortened = shortened

    def __call__(self, request, allocation, *, step):
        self.requests.append(request)
        self.allocations.append(allocation)
        self.steps.append(step)
        if step == "shorten" and self.shortened is not None:
            return self.shortened, {"n": len(self.requests), "step": step}
        text = self.text if self.text is not None else "S" + str(len(self.requests))
        return text, {"n": len(self.requests), "step": step}

    def group_ids(self, i: int) -> list[int]:
        import re

        return [int(x) for x in re.findall(r"user: q(\d+)", self.requests[i][1]["content"])]


def run_summary(prefix, groups, state, summarize, *, budget = 60, threshold = 0.8, recent = 2, allocation = 8):
    return summary_fit(
        prefix,
        groups,
        state,
        budget = budget,
        count = count_words,
        count_text = words,
        summarize = summarize,
        prompt_template = TEMPLATE,
        shorten_template = SHORTEN_TEMPLATE,
        allocation = allocation,
        threshold = threshold,
        recent = recent,
    )


class SummaryTests(unittest.TestCase):
    def test_summary_not_called_under_threshold(self):
        prefix, groups = uniq_transcript(2)
        fake = FakeSummarizer()
        state = SummaryState()
        out = run_summary(prefix, groups, state, fake)
        self.assertEqual(fake.requests, [])
        self.assertEqual(ids(out), ["sys", "u0", "a0", "u1", "a1"])
        self.assertEqual(state.consumed_groups, 0)

    def test_each_evicted_group_is_summarized_exactly_once_across_rounds(self):
        fake = FakeSummarizer()
        state = SummaryState()
        for n in (6, 10, 14):
            prefix, groups = uniq_transcript(n)
            out = run_summary(prefix, groups, state, fake)
            self.assertLessEqual(count_words(out), 60)
        seen = [g for i in range(len(fake.requests)) for g in fake.group_ids(i)]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(sorted(seen), list(range(12)))
        self.assertEqual(state.consumed_groups, 12)
        self.assertEqual(len(state.calls), 3)
        self.assertEqual([m.get("id") for m in out[2:]], ["u12", "a12", "u13", "a13"])
        self.assertEqual(out[1]["content"], "Summary of earlier conversation:\nS3")

    def test_summary_never_sees_forgotten_source(self):
        fake = FakeSummarizer()
        state = SummaryState()
        for n in (6, 10):
            prefix, groups = uniq_transcript(n)
            run_summary(prefix, groups, state, fake)
        second = fake.requests[1][1]["content"]
        self.assertIn("S1", second)
        self.assertNotIn("q0", second)
        self.assertNotIn("r3", second)

    def test_summary_request_fits_budget_and_chunks_are_chronological(self):
        prefix, groups = uniq_transcript(5)
        fake = FakeSummarizer()
        state = SummaryState()
        run_summary(prefix, groups, state, fake, budget = 33, threshold = 0.5, recent = 1)
        self.assertEqual(len(fake.requests), 2)
        for request in fake.requests:
            self.assertLessEqual(count_words(request), 33)
        self.assertEqual(fake.group_ids(0), [0, 1])
        self.assertEqual(fake.group_ids(1), [2, 3])
        self.assertEqual(fake.allocations, [8, 8])
        self.assertEqual(state.consumed_groups, 4)

    def test_summary_still_over_allocation_after_shortening_is_cannot_fit(self):
        prefix, groups = uniq_transcript(6)
        fake = FakeSummarizer(text = "word " * 20, shortened = "word " * 9)
        state = SummaryState()
        with self.assertRaises(CannotFit) as caught:
            run_summary(prefix, groups, state, fake, allocation = 5)
        self.assertEqual(caught.exception.detail["reason"], "summary_over_allocation")
        self.assertEqual(caught.exception.detail["allocation"], 5)
        self.assertEqual(caught.exception.detail["tokens"], 9)
        self.assertEqual(caught.exception.detail["before_shorten"], 20)
        self.assertEqual(fake.steps, ["update", "shorten"])
        self.assertEqual(len(state.calls), 2)

    def test_summary_over_allocation_is_shortened_once_and_kept_when_it_fits(self):
        # Day 2 smoke: each rolling update carried the previous summary forward and grew past its
        # allocation (99, 136, 171, 200 words against 128). One shorten request rewrites it.
        prefix, groups = uniq_transcript(6)
        fake = FakeSummarizer(text = "long " * 20, shortened = "short summary")
        state = SummaryState()
        out = run_summary(prefix, groups, state, fake, allocation = 5)
        self.assertEqual(fake.steps, ["update", "shorten"])
        self.assertEqual(state.text, "short summary")
        self.assertEqual(out[1]["content"], "Summary of earlier conversation:\nshort summary")
        self.assertEqual([c["step"] for c in state.calls], ["update", "shorten"])
        shorten = fake.requests[1]
        self.assertEqual(shorten[0]["content"], "Shorten to 5 tokens, 2 words.")
        self.assertEqual(shorten[1]["content"], "<summary>\n" + "long " * 20 + "\n</summary>")

    def test_shorten_request_is_counted_within_the_budget_before_it_goes(self):
        prefix, groups = uniq_transcript(6)
        counted: list[list[dict]] = []
        fake = FakeSummarizer(text = "long " * 20, shortened = "ok")
        summary_fit(
            prefix, groups, SummaryState(), budget = 60,
            count = lambda m: counted.append(m) or count_words(m), count_text = words, summarize = fake,
            prompt_template = TEMPLATE, shorten_template = SHORTEN_TEMPLATE, allocation = 5,
            threshold = 0.8, recent = 2,
        )
        self.assertIn(fake.requests[1], counted)

    def test_shorten_request_over_budget_is_cannot_fit_without_a_call(self):
        prefix, groups = uniq_transcript(6)
        fake = FakeSummarizer(text = "long " * 70)
        with self.assertRaises(CannotFit) as caught:
            run_summary(prefix, groups, SummaryState(), fake, allocation = 5)
        self.assertEqual(caught.exception.detail["reason"], "summary_over_allocation")
        self.assertGreater(caught.exception.detail["shorten_request_tokens"], 60)
        self.assertEqual(fake.steps, ["update"])

    def test_summary_within_allocation_is_not_shortened(self):
        prefix, groups = uniq_transcript(6)
        fake = FakeSummarizer()
        run_summary(prefix, groups, SummaryState(), fake, allocation = 8)
        self.assertTrue(fake.steps)
        self.assertEqual(set(fake.steps), {"update"})

    def test_summary_cut_at_max_tokens_is_over_allocation(self):
        prefix, groups = uniq_transcript(6)
        fake = FakeSummarizer(text = "short")
        fake_call = fake.__call__
        cut = lambda request, allocation, *, step: (fake_call(request, allocation, step = step)[0], {"finish_reason": "length"})
        state = SummaryState()
        with self.assertRaises(CannotFit) as caught:
            run_summary(prefix, groups, state, cut, allocation = 5)
        self.assertEqual(caught.exception.detail["reason"], "summary_over_allocation")
        self.assertEqual(caught.exception.detail["finish_reason"], "length")
        # A cut summary has lost its end: shortening it would drop that silently, so no retry.
        self.assertEqual(fake.steps, ["update"])

    def test_unfit_atomic_group_for_summary_is_cannot_fit(self):
        messages = [msg("system", "s", "sys")]
        for i in range(3):
            messages += [msg("user", f"q{i} " + "a " * 40, f"u{i}"), msg("assistant", "ok", f"a{i}")]
        prefix, groups = split_prefix(messages)
        fake = FakeSummarizer()
        state = SummaryState()
        with self.assertRaises(CannotFit) as caught:
            run_summary(prefix, groups, state, fake, budget = 30, threshold = 0.5, recent = 1)
        detail = caught.exception.detail
        self.assertEqual(detail["reason"], "group_too_large_for_summary")
        self.assertEqual(detail["group_index"], 0)
        self.assertEqual(detail["budget"], 30)
        self.assertGreater(detail["tokens"], 30)
        self.assertEqual(fake.requests, [])
        self.assertEqual(state.consumed_groups, 0)

    def test_over_budget_after_summary_evicts_more_then_newest_group_cannot_fit(self):
        prefix, groups = uniq_transcript(4)
        fake = FakeSummarizer()
        state = SummaryState()
        out = run_summary(prefix, groups, state, fake, budget = 30, threshold = 1.0, recent = 3)
        self.assertLessEqual(count_words(out), 30)
        self.assertGreater(state.consumed_groups, 1)
        messages = [msg("system", "s s", "sys")]
        for i in range(2):
            messages += [msg("user", f"q{i} a a a a", f"u{i}"), msg("assistant", "r b", f"a{i}")]
        messages += [msg("user", "q2 " + "a " * 40, "u2"), msg("assistant", "ok", "a2")]
        prefix, groups = split_prefix(messages)
        with self.assertRaises(CannotFit) as caught:
            run_summary(prefix, groups, SummaryState(), FakeSummarizer(), budget = 30, threshold = 0.1, recent = 1)
        self.assertEqual(caught.exception.detail["reason"], "newest_group_over_budget")
        self.assertEqual(caught.exception.detail["group_index"], 2)

    def test_summary_does_not_mutate_inputs(self):
        prefix, groups = uniq_transcript(6)
        before = copy.deepcopy((prefix, groups))
        run_summary(prefix, groups, SummaryState(), FakeSummarizer())
        self.assertEqual((prefix, groups), before)

    def test_summary_request_renders_tool_calls_and_results(self):
        chunk = [
            msg("user", "hi", "u"),
            msg(
                "assistant",
                "",
                "c",
                tool_calls = [{"id": "t1", "function": {"name": "f", "arguments": "{\"x\": 1}"}}],
            ),
            msg("tool", "out", "r", tool_call_id = "t1", name = "f"),
            msg("assistant", "done", "a"),
        ]
        request = summary_request("PROMPT {allocation}", "", chunk, 256)
        self.assertEqual(request[0], {"role": "system", "content": "PROMPT 256"})
        self.assertEqual(request[1]["role"], "user")
        body = request[1]["content"]
        self.assertIn("<previous_summary>\n\n</previous_summary>", body)
        self.assertIn(
            "<new_turns>\nuser: hi\ntool_call f({\"x\": 1})\ntool_result f: out\nassistant: done\n</new_turns>",
            body,
        )

    def test_summary_request_states_the_allocation_in_tokens_and_words(self):
        # Day 2 smoke: a prompt that only said "within the token allocation" got 260-332-token
        # summaries against 256. Summaries ran 1.4-1.8 tokens per word, so the word limit is half.
        request = summary_request("Fit in {allocation} tokens, at most {words} words.", "", [], 256)
        self.assertEqual(request[0]["content"], "Fit in 256 tokens, at most 128 words.")
        self.assertEqual(summary_request("{allocation}/{words}", "", [], 512)[0]["content"], "512/256")

    def test_summary_request_refuses_a_prompt_without_the_allocation(self):
        with self.assertRaises(ValueError):
            summary_request("Stay within the token allocation.", "", [], 256)

    def test_shorten_request_states_the_allocation_in_tokens_and_words(self):
        request = shorten_request("Shorten to {allocation} tokens, {words} words.", "the summary", 256)
        self.assertEqual(request, [
            {"role": "system", "content": "Shorten to 256 tokens, 128 words."},
            {"role": "user", "content": "<summary>\nthe summary\n</summary>"},
        ])

    def test_shorten_request_refuses_a_prompt_without_the_allocation(self):
        with self.assertRaises(ValueError):
            shorten_request("Make it shorter.", "the summary", 256)

    def test_summary_fit_tells_the_model_its_allocation(self):
        prefix, groups = uniq_transcript(6)
        fake = FakeSummarizer()
        run_summary(prefix, groups, SummaryState(), fake, allocation = 8)
        self.assertTrue(fake.requests)
        self.assertEqual({r[0]["content"] for r in fake.requests}, {"T1 T2 8"})


if __name__ == "__main__":
    unittest.main()
