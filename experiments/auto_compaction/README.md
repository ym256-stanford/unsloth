# Auto-compaction evaluation

Measures Studio's Native checkpoint compaction against Trim, Mask, a rolling Summary and a
Full-context reference across repeated context overflows. Design and schedule:
`plans/2026-11-17-auto-compaction-evaluation.md` (kept outside Git in the main checkout).

Nothing here changes production Studio code. Studio is driven through its HTTP API, and the
only hooks record payloads without altering them: `studio_server.install_capture_hook` on
Studio's own generation path and `install_upstream_capture_hook` on the client-tool passthrough,
which posts to llama-server itself. Both write one JSONL with a shared `sequence` and a
`transport` tag.

## Layout

| Path | What it does | Status |
| --- | --- | --- |
| `runner.py` | Config validation, canonical replay, append-only call logs, durable attempts and resume, the Drive check, the `smoke` gate, the diagnostic splits, development tuning, the freeze, and the CLI | Day 1: `validate-config`, `preflight`, `run_checked`; Day 2: replay, storage, `check_durable_root` and `smoke`; Day 3: `generate-diagnostics` (`--calibrate`, `--full-fit`), `run --suite diagnostic --split dev` (tuning steps, confirmation, projection), `freeze` and its `check_freeze`; `run --split heldout` (the frozen matrix, `--context` per size, give-up rule, `heldout/summary.json`) |
| `studio_adapter.py` | Auth, load/status checks, threads, streamed completions, saved fit metadata | Day 1 |
| `studio_server.py` | Isolated loopback Studio launch, the prompt-capture hooks and their marker (`capture_hook_problems`) | Day 1; marker Day 3 |
| `policies.py` | Turn groups, the shared tool-result cap, Trim, Mask and the rolling Summary | Day 2 |
| `datasets.py` | Cases with gold answers kept apart, case hashes, the smoke fixtures | Day 2 |
| `configs/run.yaml`, `configs/summary_prompt.txt`, `configs/summary_shorten_prompt.txt` | Budgets, model, runtime pins, tuning candidates; the Summary update and shorten prompts | Day 1; prompts Day 2 |
| `notebooks/colab.ipynb` | The Colab run, in plan order | Day 1 cells (optional now), Day 2 smoke cells (sections 9–17), Day 3 sections 18–35 (`REF` = `claude/day-3-eval`) |
| `notebooks/inspect_drive.ipynb` | Reads a finished run's gate and call logs from Drive on a CPU runtime, after the GPU session is gone; writes nothing | Day 2 |
| `notebooks/rebuild_gate_from_drive.ipynb` | CPU only: rebuilds each Day 2 gate from Drive at the run's commit, compares it with the saved gate, zips the evidence from Drive | Day 2 |
| `tests/` | Pure CPU tests plus `test_studio_live.py` (Day 1 gate, Day 2 `smoke/gate.json` check and Day 3 `Day3Tests` held-out gate, Colab only) | Days 1–3 |
| `scoring.py` | Diagnostic checkers, `checker_hash`, the sealed answers' reader and `score_run` | Day 3 |
| `report.py`, further `configs/*_prompt.txt` | Report and judge prompt | Days 4–6 |

## Commands

CPU tests: they use only the standard library, so they run without pytest too:

```bash
python -m unittest discover -s experiments/auto_compaction/tests -t .
python -m pytest experiments/auto_compaction/tests -m "not live"   # Colab
```

Config check (YAML needs PyYAML; JSON works anywhere):

```bash
python -m experiments.auto_compaction.runner validate-config --config experiments/auto_compaction/configs/run.yaml
```

Model work happens only in Colab: open `notebooks/colab.ipynb` and run it top to bottom.
The Day 2 gate is `smoke` at each scope, against the running Studio:

```bash
python -m experiments.auto_compaction.runner smoke --config <run config> --context constrained_a --capture-log <capture log>
python -m experiments.auto_compaction.runner smoke --config <run config> --context constrained_b --capture-log <capture log>
python -m experiments.auto_compaction.runner smoke --config <run config> --context full --capture-log <capture log>
```

Each run rebuilds `<experiment_dir>/smoke/gate.json` from all saved evidence and exits non-zero
if any of its own scope's entries fail. `--resume` skips completed cells (without it, a run
that would score a cell twice refuses); `--stop-after-case N` stops cleanly after N cells.

Day 3, in notebook order (each command refuses until the step before it is recorded):

| Command | What it does |
| --- | --- |
| `generate-diagnostics --config <c>` | Writes the sealed dev and held-out splits under `data/` (cases, `splits.json`, `answers.sealed.jsonl`), copied to Drive with `complete.json` last; the same generation again is a no-op, another one refuses |
| `generate-diagnostics --config <c> --full-fit` / `--calibrate` | Sizes Full on both splits' longest input (tokenize-only) and loads it once (`full_fit.json`); counts each dev case and estimates its checkpoints (`calibration.json`). Both record the window loaded while counting (`counting_context_length`; counting does not depend on it, R64) and stop with the case and window named if Studio refuses a count. A capacity failure at the derived window (load failure such as out of memory, or not resident on the GPU) drops Full; a configuration problem (flags, revision, another loaded window, an explicit `full.context_length` below the longest input) is outcome `error`, exits 1 and is refused by dev tuning and freeze, never a dropped Full |
| `run --suite diagnostic --split dev --config <c> --capture-log <log>` | Runs the next pending development stage: each tuning step (two candidates), then the confirmation pass, then `projection.json` (held-out time against the budget, Mask cut first if over). After the first step it writes `projection.early.json` (Mask and Summary at Trim's per-cell time, a lower bound) and, if even that does not fit after the Mask cut, exits 1 and refuses every later step (R65). `projection.json` is recomputed when `gpu_hours_budget` differs from its `ceiling_hours`, or with `--reproject` (the old one kept as `projection.<n>.json`). `--rescore` (no Studio) regrades every recorded dev stage under the current checkers and rewrites the tuning and confirmation records, refusing if a winner would change |
| `freeze --config <c>` | Writes `freeze/freeze.json` (Drive first, `complete.json` last): ids and case hashes, every data file's sha256 (the sealed answers' bytes), generator seed and target, tuning winners, Summary's prompt hash, the Mask rule, Full's window, `checker_hash`, the validity code's sha256, the model files' sha256 (from preflight's llama-server `-m`), llama.cpp release and tag, GPU, commit, lock file, config hash, the broken-probe exclusion rule and the post-cut scope with reasons. Refuses until every tuning step, the confirmation, `full_fit.json` and a fitting projection are recorded on both sides; also refuses on uncommitted or untracked changes under `experiments/auto_compaction`, on a `full_fit.json` configuration error, on any dev score row (fixed, tuning candidates, confirmation) scored under another `checker_hash` than now (rescore with `--rescore`), on any invalid_protocol confirmation or fixed Native/Full dev cell unless `--accept-invalid-protocol "<reason>"` is given (R66: the cells and the reason are recorded in `dev_evidence`, and the frozen dev accuracy excludes them), and on dev Native cells below `min_checkpoints` unless `--accept-below-min-checkpoints "<reason>"` is given (the reason and the cells are recorded). After a VM recycle the development records are restored from Drive byte for byte; `min_checkpoints` and `gpu_hours_budget` are pinned too; the same content again is a no-op, other content refuses |
| `run --suite diagnostic --split heldout --config <c> --capture-log <log> --resume [--context constrained_a\|constrained_b\|full]` | Recomputes every freeze field (the model files' sha256 once per invocation) and refuses before loading a model if any differs, naming each field; refuses unless the capture hooks are verified active, both preflights are clean and the matrix is the frozen `scope.matrix`. Then runs the frozen held-out matrix (or one size of it): Native, Trim and Summary on 24 cases × 2 sizes, Mask on the frozen tool cases × 2, Full once per tool-free case (reused at the other size) and once per size per tool case, at the frozen winners and Full window, each cell with `validity.json`. Every call carries `logged_at`. A cell left incomplete by an infrastructure failure is retried as a new attempt on the next `--resume`; only a run given `--give-up` (the user's explicit, irreversible decision) records a cell with 3 or more incomplete attempts as terminal `interrupted`, which fails the Task 7 gates 3 and 4 (R61). Writes `heldout/summary.json` (`gates` 1–4 with failing cells and reasons, statuses per policy and size, validity failures and give-ups, observed Native checkpoints, `native_search_no_room` findings, cost per call kind, freeze time against the first held-out call); never scores |

Day 3 notebook sections (each resumable; a development session runs sections 1–5, then 18 onward; a held-out session in a new runtime runs sections 1–5 and 18, then 29 onward, and section 29 runs `generate-diagnostics` first, a same-generation no-op that restores `data/` from Drive): 18 config and capture-hook check, 19–20 preflight A and B, 21 `generate-diagnostics`, 22 Full fit, 23 calibrate, 24 dev tuning steps, 25 confirmation, 26 projection, 27 the R41 review of every dev score, 28 freeze, 29 the held-out session's commit check and preflights, 30–32 held-out A, B and Full, 33 summary, one retry pass, the Task 7 gate (`Day3Tests`) and the opt-in give-up flag, 34 evidence zip (local, Drive and download if small), 35 shut down. Held-out scoring (`scoring.score_run(..., "heldout", cells=...)`) refuses until every cell is terminal and runs on Day 4 unless time is left.

A checker change after dev scoring (development only, before freeze): commit and push it, set `REF` to the new commit, restart the Colab session, `git fetch` and check out that commit in `/content/unsloth`, run sections 1–5 and 18 (section 2's `COMMIT` must be the new commit; section 29 asserts the held-out checkout is the frozen one), then `run --suite diagnostic --split dev --rescore`, sections 25–27, and freeze (notebook section 27 lists the steps).

The data readers (`read_diagnostic_cases`, the freeze's data section, the held-out run and its summary) restore a missing local `data/` from Drive, every file verified by sha256 and copied byte for byte. `generate-diagnostics` copies to Drive through a temp name and `os.replace`, and overwrites an unfinished Drive copy (no `complete.json`) from a complete local one instead of refusing.

## Rules this workspace keeps

- Budgets match Studio's own formula: 2,048 → 1,536 prompt tokens, 4,096 → 3,584 (512 output).
- Explicit context sizes only. Auto, 0 or anything Studio would resize is rejected.
- One slot, speculative decoding off, context shift off and the pinned model snapshot, all
  checked against what actually loaded (status and the llama-server command line, whose `-m`
  path must be the `model.revision` snapshot), not just what was asked for. Thinking is off per
  request, so every captured payload must say `enable_thinking: false` and no reasoning may
  come back.
- One llama.cpp release and one GPU type (`environment` in the config). Greedy output only
  repeats on the same build and GPU. The notebook refuses another GPU and installs the pinned
  release; preflight checks both against what is on disk and records them in `environment.json`,
  and the run manifest keeps the release and GPU model from it (a clean preflight is required).
- A failed preflight stops the notebook, and the live tests refuse to run on one. Negative
  controls count only if the control thread really checkpointed and searched its archive.
- A gate check passes a miss only when the saved records prove it is Studio's own behaviour, and
  then it records it under `findings` in `gate.json` for the report. One case so far (user
  decision, 2026-12-04): at 2,048, after a checkpoint, the retrieval room is under one 500-token
  archive chunk, so Studio's `search_conversation` refuses before searching and Native cannot
  recall. Check 2 accepts that only if every search on the final turn got Studio's refusal and the
  final turn's `prompt_tokens_after` puts the room under a chunk; at 4,096 Native must recall.
- Baselines send `context_overflow="error"` with no thread or tools, so no hidden Native compaction.
- The Summary prompts state their limit: `configs/summary_prompt.txt` (each rolling update) and
  `configs/summary_shorten_prompt.txt` (the retry) must contain `{allocation}` (filled with the
  token allocation) and may contain `{words}` (half of it, since Day 2 summaries ran 1.4–1.8
  tokens per word). A prompt without `{allocation}` is refused. Generation still gets the full
  output allowance, so nothing is cut off.
- A summary over its allocation gets one shorten request (user decision, 2026-12-05: Day 2
  updates carried the previous summary forward and grew past the limit, 99 → 200 words against
  128). The request is counted within the budget like every Summary request; the shortened text
  replaces the summary if it fits, and otherwise the cell is `summary_over_allocation` with the
  length before and after. A summary cut at max_tokens gets no retry, since shortening it would
  silently drop its lost end. Both calls are logged as `summary`, with `step` `update` or `shorten`.
- Tool results are capped once, before any policy, using Studio's own tokenizer: to cap a result
  the harness counts it, so `POST /api/inference/chat/count_tokens` does see the uncapped original.
  That call only tokenizes. It carries no thread, is not captured, archived or saved, and generates
  nothing. No generation request, saved row or llama-server payload ever holds the uncapped text
  (gate check 3).
- Durable results go to the authorized Drive folder (`durable_root`) only. An attempt counts as
  complete only once its files are copied there and every checksum verifies, with
  `complete.json` written last. Resume trusts that record alone: an attempt whose files are
  missing or changed, or that was made with other data or config (or, for Summary, another
  update or shorten prompt), is not complete, and the cell
  reruns as a fresh attempt with every earlier attempt's cost still counted. Durable attempt
  folders are never overwritten. A resumed run may come from a later commit (Day 2 reran only
  the Summary cells after the prompt fix), so `manifest.json` lists every commit that wrote it
  under `commits`, oldest first, and still refuses any other difference.
- `run` checks the capture hooks are active, never that the capture log exists (the log appears
  only with the first payload): `studio_server.launch` writes `<capture log>.hooks.json` once every
  hook is installed and removes it on restore, and `capture_hook_problems` requires it to name this
  log, every hook and a live Studio process (pid, and on Linux its boot id and start time).
- Every preflight, calibration and Full-fit run appends its time to `runs/<kind>.jsonl` (local and
  Drive) and preflight records get a Drive copy, so the projection counts every run after a restart.
- Studio's home, database, archive and credentials live under the experiment directory. Never
  under `~/.unsloth/studio`.
- The evidence zip (notebook section 16, `write_evidence_zip`) holds each experiment's local
  files plus every file its Drive folder has that the local disk does not, so cells a resumed
  run reused from an earlier session are in it too; a file on both sides comes from the local
  disk. It never holds a Studio home, refuses symlinks and an unmounted Drive, and is checked for
  credential files.
- Weights, data, run artifacts, credentials and notebook outputs stay out of Git (`.gitignore`).
