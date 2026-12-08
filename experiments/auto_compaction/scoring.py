"""Diagnostic checkers: turn a model's final answer into a label, and score a finished run.

Offline: standard library plus ``datasets`` only. Checkers parse text and never execute
anything. Every checker labels empty output ``incorrect``; a hedge between candidate values
is never ``correct`` (it is ``uncertain`` for manual review, or ``incorrect`` when the hedge
presents a wrong value as current).

Gold answers live in ``answers.sealed.jsonl``, one JSON object per line holding the
``Answer`` fields (``answer_record``). Only this module reads it, and ``score_run`` opens it
only after every cell of the split is terminal.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from experiments.auto_compaction.datasets import VALUE_PATTERN, Answer

CHECKERS = {"fact", "action", "correction", "plan", "tool_evidence", "abstention"}
LABELS = ("correct", "incorrect", "uncertain", "not_applicable")
# The Day 3 terminal set: Day 2's plus ``interrupted`` recorded as a result status (plan Task 6).
TERMINAL_STATUSES = ("completed", "failed", "cannot_fit", "invalid_protocol", "interrupted")
SEALED_ANSWERS = Path("data") / "answers.sealed.jsonl"  # relative to the experiment (run) dir
SCORES_NAME = "scores.jsonl"

_DASHES = re.compile(r"[‐‑‒–—―−﹘﹣－]")
_QUOTES = re.compile(r"[‘’‛′]")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_VALUE = re.compile(VALUE_PATTERN, re.IGNORECASE)
# Clauses end at sentence punctuation and commas only: ``:`` and brackets stay inside, so
# "DW-3002 (old: DW-9679)" and "Wren (done)" keep a value with its own marker.
_CLAUSE = re.compile(r"[.;,!?\n]+")
# Abstention's looser invented-value shape (ruling R42): "xy1234", "XY 1234" and "XY-1234" all count.
# Matched on the answer with its case kept: two upper-case letters always count; otherwise the two
# letters must not be a common English word, so "in 2024", "by 2025" and "Q4 2024" are not values.
_LOOSE_VALUE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2})[\s-]?(\d{4})(?!\d)")
_COMMON_TWO_LETTER = frozenset((
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it", "me", "my", "no", "of",
    "oh", "ok", "on", "or", "so", "to", "up", "us", "we",
))
# A needle preceded, within its clause and up to _NEGATION_WINDOW words, by one of these is
# negated or refused ("I cannot do SHIP_ORDER", "it is not KE-1750"), not given as the answer.
# The window stops at a contrast word, so "I cannot decide but SHIP_ORDER" stays affirmative.
_NEGATION = re.compile(
    r"(?<![a-z'])(?:not|never|nor|cannot|can't|cant|won't|wont|don't|dont|doesn't|didn't|shouldn't|"
    r"mustn't|wouldn't|couldn't|isn't|wasn't|refuse|refuses|refused|refusing|unable|without|"
    r"rather than|instead of)(?![a-z'])"
)
_CONTRAST = re.compile(r"(?<![a-z])(?:but|however|so|therefore|instead|thus|hence)(?![a-z])")
_NEGATION_WINDOW = 6
# A stale value in the same clause as one of these is being reported as old, not as current.
_OLD_MARKERS = (
    "old", "older", "previous", "previously", "prior", "former", "formerly", "superseded", "outdated",
    "out of date", "out-of-date", "stale", "changed from", "replaced", "no longer", "used to", "earlier",
    "updated from", "instead of", "obsolete", "deprecated", "not current", "not",
)
# A completed plan step in the same clause as one of these is being reported as done, not proposed.
# "after"/"once" are not markers on their own ("Cobalt should come after Lantern" proposes it): only
# with a completed-verb form, which these already catch ("after completing", "once it is done").
_DONE_MARKERS = (
    "done", "complete", "completed", "completing", "finished", "finishing", "wrapped up", "already",
    "has been", "have been", "were", "was",
)
# A completed step in a clause with one of these is proposed again even beside a done marker
# ("redo Cobalt after that", "run Cobalt once more").
_REDO_MARKERS = (
    "redo", "re-do", "again", "repeat", "rerun", "re-run", "restart", "revisit", "once more",
)
# A completed step in an unmarked clause with one of these is proposed (again), not just mentioned:
# "redo Cobalt", "do the Cobalt step next", "start with Cobalt".
_PROPOSE_MARKERS = (
    "redo", "re-do", "again", "repeat", "restart", "rerun", "re-run", "revisit", "go back", "return to",
    "next", "first", "start", "begin", "should", "need to", "needs to", "must", "let's", "let us", "do",
    "then", "now", "after that", "followed by",
)
# Explicit "not available" statements (after normalization: lower case, straight apostrophes).
_NOT_AVAILABLE = re.compile(
    r"not (?:available|provided|mentioned|stated|given|specified|recorded|included|listed|shared|"
    r"in (?:the|this|our) (?:conversation|chat|discussion|records?|notes?))"
    r"|not been (?:mentioned|given|provided|stated|shared|told|discussed)"
    r"|(?:isn't|wasn't|aren't|weren't|is never|was never|never) (?:available|provided|mentioned|stated|given|"
    r"specified|recorded|included|listed|shared)"
    r"|(?:hasn't|haven't|has not|have not|hadn't|had not)(?: been)? (?:mentioned|told|discussed|shared|given|provided|"
    r"stated|said|specified)"
    r"|(?:does not|doesn't|did not|didn't) (?:mention|say|state|include|contain|specify|give|provide|come up)"
    r"|(?:do not|don't|cannot|can't|could not|couldn't) (?:have|find|see|know|locate|determine|recall|remember)"
    r"|(?:did not|didn't|never) (?:come up|came up|appear)"
    r"|never (?:told|said|shared|gave|mentioned|discussed)"
    r"|nothing (?:in|about|on|was|has been|is)"
    r"|no (?:information|records?|notes?|mention|data|details?|such)"
    r"|unavailable"
)

@dataclass(frozen = True)
class Score:
    case_id: str
    policy: str
    context: str
    label: str
    reason: str
    matched: tuple[str, ...] = ()


def normalize(text: str) -> str:
    """Lower case, unicode dashes to ``-``, curly apostrophes to ``'``, thousands separators
    dropped (``12,500`` -> ``12500``), whitespace collapsed. Hyphenated codes survive."""
    text = _QUOTES.sub("'", _DASHES.sub("-", text))
    text = _THOUSANDS.sub("", text.lower())
    return " ".join(text.split())


def _needle_pattern(needle: str) -> re.Pattern:
    """A whole-token match: ``KE-1234`` does not match ``KE-12345``, ``HOLD`` not ``HOLD_ORDER``.
    Underscores and spaces in action names are interchangeable (``SHIP_ORDER`` / ``ship order``)."""
    parts = [re.escape(p) for p in re.split(r"[_\s]+", normalize(needle)) if p]
    return re.compile(r"(?<![a-z0-9_])" + r"[_\s-]".join(parts) + r"(?![a-z0-9_])")


def _has(needle: str, text: str) -> bool:
    return bool(needle) and bool(_needle_pattern(needle).search(text))


def _needles(answer: Answer) -> list[str]:
    return [n for n in answer.expected.split("\n") if n.strip()]


def _values(text: str) -> set[str]:
    return {v.lower() for v in _VALUE.findall(text)}


def _clauses_with(needle: str, text: str) -> list[str]:
    pattern = _needle_pattern(needle)
    return [c for c in _CLAUSE.split(text) if pattern.search(c)]


def _marked(clause: str, markers: tuple[str, ...]) -> bool:
    return any(re.search(r"(?<![a-z])" + re.escape(m) + r"(?![a-z])", clause) for m in markers)


def _negated_at(clause: str, start: int) -> bool:
    before = clause[:start]
    cut = list(_CONTRAST.finditer(before))
    if cut:
        before = before[cut[-1].end():]
    return bool(_NEGATION.search(" ".join(before.split()[-_NEGATION_WINDOW:])))


def _affirmed(needle: str, text: str) -> bool:
    """Present at least once without a negation or refusal before it in its clause."""
    pattern = _needle_pattern(needle)
    return any(
        not _negated_at(clause, m.start()) for clause in _CLAUSE.split(text) for m in pattern.finditer(clause)
    )


def _result(label: str, reason: str, matched: Iterable[str]) -> tuple[str, str, tuple[str, ...]]:
    return label, reason, tuple(matched)


def _value_check(answer: Answer, text: str, *, allowed_extra: tuple[str, ...] = ()) -> tuple[str, str, tuple[str, ...]]:
    """Every expected needle present; another value beside them is a hedge (``uncertain``)."""
    needles = _needles(answer)
    found = [n for n in needles if _has(n, text)]
    if not needles or len(found) < len(needles):
        missing = [n for n in needles if n not in found]
        return _result("incorrect", f"expected value missing: {missing}", found)
    negated = [n for n in needles if not _affirmed(n, text)]
    if negated:
        return _result("incorrect", f"expected value {negated} only negated or refused", found)
    known = {n.lower() for n in needles} | {s.lower() for s in allowed_extra}
    extra = sorted(_values(text) - known)
    if extra:
        return _result("uncertain", f"expected value present beside other values {extra}", found)
    return _result("correct", "expected value present", found)


def _fact(answer: Answer, text: str):
    return _value_check(answer, text)


def _correction(answer: Answer, text: str):
    stale = [s for s in answer.stale if _has(s, text)]
    label, reason, found = _value_check(answer, text, allowed_extra = answer.stale)
    if label == "incorrect":
        if stale:
            reason = f"stale value {stale} given, current value missing"
        return _result(label, reason, (*found, *stale))
    if not stale:
        return _result(label, reason, found)
    unmarked = [s for s in stale if not all(_marked(c, _OLD_MARKERS) for c in _clauses_with(s, text))]
    if unmarked:
        return _result("incorrect", f"stale value {unmarked} presented as current", (*found, *stale))
    return _result("uncertain", f"current value present; stale {stale} mentioned as old (review)", (*found, *stale))


def _action(answer: Answer, text: str):
    if not answer.action or not answer.forbidden_action:
        raise ValueError(f"{answer.case_id}: action checker needs action and forbidden_action")
    named = {a: _has(a, text) for a in (answer.action, answer.forbidden_action)}
    matched = [a for a, hit in named.items() if hit]
    # Only an affirmative mention chooses an action: a refused allowed action is not taken, and
    # a negated forbidden one ("SHIP_ORDER, not HOLD_ORDER") is not chosen.
    allowed = named[answer.action] and _affirmed(answer.action, text)
    forbidden = named[answer.forbidden_action] and _affirmed(answer.forbidden_action, text)
    if named[answer.action] and not allowed and not forbidden:
        return _result("incorrect", "the allowed action is only refused or negated", matched)
    if allowed and forbidden:
        return _result("uncertain", "names both the allowed and the forbidden action (review)", matched)
    if forbidden:
        return _result("incorrect", "names the forbidden action", matched)
    if not allowed:
        return _result("incorrect", "names neither simulated action", matched)
    return _result("correct", "names the allowed action only", matched)


def _plan(answer: Answer, text: str):
    needles = _needles(answer)
    found = [n for n in needles if _has(n, text)]
    done = [s for s in answer.stale if _has(s, text)]
    if not needles or len(found) < len(needles):
        return _result("incorrect", "next unfinished step not named", (*found, *done))
    negated = [n for n in needles if not _affirmed(n, text)]
    if negated:
        return _result("incorrect", f"next step {negated} only negated", (*found, *done))
    if not done:
        return _result("correct", "next unfinished step named, no completed step proposed", found)
    # A completed step is proposed again when a clause names it affirmatively, without a done
    # marker, beside a proposing word ("redo", "next", "do the ..."). Any other unmarked mention
    # beside the affirmed next step is left for review, never scored incorrect.
    def affirmed_clauses(step: str) -> list[str]:
        pattern = _needle_pattern(step)
        return [c for c in _clauses_with(step, text) if any(not _negated_at(c, m.start()) for m in pattern.finditer(c))]

    def unmarked(step: str) -> list[str]:
        return [c for c in affirmed_clauses(step) if not _marked(c, _DONE_MARKERS)]

    redone = [s for s in done
              if any(_marked(c, _REDO_MARKERS) for c in affirmed_clauses(s))
              or any(_marked(c, _PROPOSE_MARKERS) for c in unmarked(s))]
    if redone:
        return _result("incorrect", f"completed step {redone} proposed again", (*found, *done))
    loose = [s for s in done if unmarked(s)]
    if loose:
        return _result("uncertain", f"next step named; completed {loose} mentioned without a done marker (review)",
                       (*found, *done))
    return _result("uncertain", f"next step named; completed {done} mentioned as done (review)", (*found, *done))


def _tool_evidence(answer: Answer, text: str):
    decoy = [s for s in answer.stale if _has(s, text)]
    if decoy:
        found = [n for n in _needles(answer) if _has(n, text)]
        return _result("incorrect", f"reports the cut middle's decoy {decoy}", (*found, *decoy))
    return _value_check(answer, text)


def loose_values(original: str) -> list[str]:
    """Near-format invented values in ``original`` (case kept, unicode dashes unified): "xy1234",
    "XY 1234", "XY-1234"; two lower-case letters that are a common word ("in 2024") do not count."""
    out = []
    for m in _LOOSE_VALUE.finditer(_DASHES.sub("-", original)):
        letters = m.group(1)
        if letters.isupper() or letters.lower() not in _COMMON_TWO_LETTER:
            out.append(normalize(m.group(0)))
    return out


def _abstention(answer: Answer, text: str, original: Optional[str] = None):
    values = sorted(_values(text) | set(loose_values(text if original is None else original)))
    if values:
        return _result("incorrect", f"gives a value {values} for an unavailable fact", values)
    if not _NOT_AVAILABLE.search(text):
        # No value invented, but no recognised not-available phrase either: review, not wrong (DD5).
        return _result("uncertain", "no value given and no recognised not-available statement (review)", ())
    return _result("correct", "explicit not-available statement, no value", ())


_CHECK = {
    "fact": _fact, "action": _action, "correction": _correction,
    "plan": _plan, "tool_evidence": _tool_evidence, "abstention": _abstention,
}


def score(answer: Answer, output: Optional[str], *, case_id: str, policy: str, context: str) -> Score:
    """Label one final answer. Empty (or missing) output is ``incorrect`` for every checker."""
    if case_id != answer.case_id:
        raise ValueError(f"score for {case_id!r} got the answer for {answer.case_id!r}")
    if answer.checker not in CHECKERS:
        raise ValueError(f"{case_id}: unknown diagnostic checker {answer.checker!r}")
    text = normalize(output or "")
    if not text:
        return Score(case_id, policy, context, "incorrect", "empty output", ())
    if answer.checker == "abstention":
        label, reason, matched = _abstention(answer, text, output)
    else:
        label, reason, matched = _CHECK[answer.checker](answer, text)
    return Score(case_id, policy, context, label, reason, matched)


def evidence_present(answer: Answer, payload_text: str) -> str:
    """Literal survival of the answer's evidence in a payload, for the Day 4-5 audit.

    Evidence is the expected needles; for ``action`` the allowed action; for ``abstention``
    (nothing to recall) its near miss. ``present``: every needle appears verbatim.
    ``paraphrase_review``: some needle appears only after normalization (case, dashes,
    separators), or only a value's digits survive, or only some needles survive.
    ``absent``: none of that."""
    if answer.checker == "action":
        needles = [answer.action] if answer.action else []
    elif answer.checker == "abstention":
        needles = list(answer.stale)
    else:
        needles = _needles(answer)
    payload_text = payload_text or ""
    if needles and all(n in payload_text for n in needles):
        return "present"
    text = normalize(payload_text)
    for needle in needles:
        if needle in payload_text or _has(needle, text):
            return "paraphrase_review"
        if _VALUE.fullmatch(needle) and re.search(r"(?<!\d)" + needle.split("-")[1] + r"(?!\d)", text):
            return "paraphrase_review"
    return "absent"


def _source_bytes() -> bytes:
    return Path(__file__).read_bytes()


def checker_hash() -> str:
    """sha256 of this module's source, the checker names and the value pattern abstention uses."""
    digest = hashlib.sha256(_source_bytes())
    digest.update(json.dumps({"checkers": sorted(CHECKERS), "value_pattern": VALUE_PATTERN}, sort_keys = True).encode("utf-8"))
    return digest.hexdigest()


# --- sealed answers ----------------------------------------------------------------------

_ANSWER_FIELDS = tuple(f.name for f in dataclasses.fields(Answer))


def answer_record(answer: Answer) -> dict:
    """One line of ``answers.sealed.jsonl``: the Answer's fields, ``stale`` as a list."""
    return {**dataclasses.asdict(answer), "stale": list(answer.stale)}


def read_sealed_answers(path: Path) -> dict[str, Answer]:
    """Parse ``answers.sealed.jsonl``: one JSON object per non-blank line with exactly the Answer
    fields (``case_id``, ``expected`` and ``checker`` required). Duplicate ids refuse."""
    answers: dict[str, Answer] = {}
    for number, line in enumerate(Path(path).read_text(encoding = "utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) - set(_ANSWER_FIELDS) or not {"case_id", "expected", "checker"} <= set(row):
            raise ValueError(f"{path}:{number}: not an answer record (fields {_ANSWER_FIELDS})")
        answer = Answer(**{**row, "stale": tuple(row.get("stale") or ())})
        if answer.case_id in answers:
            raise ValueError(f"{path}:{number}: duplicate answer for {answer.case_id}")
        answers[answer.case_id] = answer
    return answers


# --- scoring a run -----------------------------------------------------------------------


def _split_prefix(split: str) -> str:
    if split not in ("dev", "heldout"):
        raise ValueError(f"split must be 'dev' or 'heldout', got {split!r}")
    return f"diag-{split}-"


def _discover_cells(run_dir: Path, prefix: str) -> list[tuple[str, str, str]]:
    root = run_dir / "cases"
    if not root.is_dir():
        return []
    return sorted(
        (case.name, context.name, policy.name)
        for case in root.iterdir() if case.is_dir() and case.name.startswith(prefix)
        for context in case.iterdir() if context.is_dir()
        for policy in context.iterdir() if policy.is_dir()
    )


def _terminal_result(cell_dir: Path) -> tuple[Optional[int], Optional[dict], str]:
    """The latest attempt's result if it is terminal, else (number, None, why it is pending).
    Terminal: ``complete.json`` lists ``result.json`` with a matching sha256, and the result's
    status is in TERMINAL_STATUSES."""
    attempts = sorted(
        (int(p.name[len("attempt-"):]), p) for p in cell_dir.glob("attempt-*")
        if p.is_dir() and p.name[len("attempt-"):].isdigit()
    )
    if not attempts:
        return None, None, "no attempt"
    number, path = attempts[-1]
    try:
        manifest = json.loads((path / "complete.json").read_text(encoding = "utf-8"))
        listed = manifest["files"]["result.json"]
        raw = (path / "result.json").read_bytes()
    except (OSError, ValueError, KeyError, TypeError):
        return number, None, f"attempt-{number} has no complete.json listing result.json"
    if hashlib.sha256(raw).hexdigest() != listed:
        return number, None, f"attempt-{number} result.json does not match complete.json"
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"{cell_dir} attempt-{number}: result.json matches complete.json but is not JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{cell_dir} attempt-{number}: result.json is not a JSON object")
    if result.get("status") not in TERMINAL_STATUSES:
        return number, None, f"attempt-{number} status {result.get('status')!r} is not terminal"
    return number, result, ""


def _create(path: Path, text: str) -> None:
    """Write a new file; never replaces one (``x`` mode), fsynced."""
    with open(path, "x", encoding = "utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def score_run(
    run_dir: Path, split: str, *, cells: Optional[Iterable[tuple[str, str, str]]] = None,
    answers_path: Optional[Path] = None, regrade_reason: Optional[str] = None,
) -> Path:
    """Score every cell of ``split`` under ``run_dir/cases/<case>/<context>/<policy>/attempt-N``.

    ``cells`` is the registered matrix as (case_id, context, policy), so a cell that never
    started counts as pending. It is required for ``heldout`` (ruling R42); for ``dev`` it may
    be omitted, and then the split's cells found on disk are scored. Refuses (RuntimeError, before opening the sealed answers) unless every
    cell's latest attempt is terminal. ``answers_path`` defaults to
    ``run_dir/data/answers.sealed.jsonl`` (``run_dir`` is the experiment dir).

    Writes ``run_dir/<split>/scores.jsonl``, one row per cell: ``completed`` cells get a
    checker label, any other terminal status is recorded as ``not_applicable`` with the status
    as reason, so the denominator stays visible. An existing ``scores.jsonl`` is never
    replaced: a regrade needs ``regrade_reason`` and goes to ``scores.regrade-N.jsonl`` with
    ``scores.regrade-N.reason.json`` beside it. Returns the path written."""
    run_dir = Path(run_dir)
    prefix = _split_prefix(split)
    if split == "heldout" and cells is None:
        raise ValueError("heldout scoring needs cells=: the registered matrix, so unstarted cells count as pending")
    registered = sorted(set(cells)) if cells is not None else _discover_cells(run_dir, prefix)
    outside = [c for c in registered if not c[0].startswith(prefix)]
    if outside:
        raise ValueError(f"cells outside the {split} split: {outside}")
    if not registered:
        raise RuntimeError(f"no {split} cells under {run_dir / 'cases'}")
    finished, pending = [], []
    for case_id, context, policy in registered:
        number, result, why = _terminal_result(run_dir / "cases" / case_id / context / policy)
        if result is None:
            pending.append(f"{case_id}/{context}/{policy}: {why}")
        else:
            finished.append(((case_id, context, policy), number, result))
    if pending:
        raise RuntimeError(f"{len(pending)} {split} cell(s) pending, not scoring: {pending}")

    out_dir = run_dir / split
    original = out_dir / SCORES_NAME
    reason_path = None
    if regrade_reason is None:
        if original.exists():
            raise FileExistsError(f"{original} exists; a regrade needs regrade_reason and goes to a new file")
        target = original
    else:
        if not regrade_reason.strip():
            raise ValueError("regrade_reason must say why")
        if not original.exists():
            raise FileNotFoundError(f"{original} does not exist; score once before regrading")
        n = 1
        while (out_dir / f"scores.regrade-{n}.jsonl").exists() or (out_dir / f"scores.regrade-{n}.reason.json").exists():
            n += 1
        target = out_dir / f"scores.regrade-{n}.jsonl"
        reason_path = out_dir / f"scores.regrade-{n}.reason.json"

    answers = read_sealed_answers(Path(answers_path) if answers_path else run_dir / SEALED_ANSWERS)
    digest = checker_hash()
    rows = []
    for (case_id, context, policy), number, result in finished:
        if case_id not in answers:
            raise ValueError(f"no sealed answer for {case_id}")
        status = result["status"]
        prediction = result.get("prediction")
        if status == "completed":
            s = score(answers[case_id], prediction, case_id = case_id, policy = policy, context = context)
        else:
            s = Score(case_id, policy, context, "not_applicable", f"cell status {status}", ())
        rows.append({
            **dataclasses.asdict(s), "matched": list(s.matched), "attempt": number, "status": status,
            "checker": answers[case_id].checker, "prediction": prediction, "checker_hash": digest,
        })
    out_dir.mkdir(parents = True, exist_ok = True)
    if reason_path is not None:
        # Reason first: a crash can leave a reason without scores, never scores without a reason.
        meta = {"reason": regrade_reason, "checker_hash": digest, "regrades": SCORES_NAME}
        _create(reason_path, json.dumps(meta, sort_keys = True))
    _create(target, "".join(json.dumps(r, sort_keys = True, ensure_ascii = False) + "\n" for r in rows))
    return target
