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
| `runner.py` | Config validation, canonical replay, append-only call logs, durable attempts and resume, the Drive check, the `smoke` gate, the diagnostic splits, development tuning, the freeze, and the CLI | Day 1: `validate-config`, `preflight`, `run_checked`; Day 2: replay, storage, `check_durable_root` and `smoke`; Day 3: `generate-diagnostics` (`--calibrate`, `--full-fit`), `run --suite diagnostic --split dev` (tuning steps, confirmation, projection), `freeze` and its `check_freeze`; `run --split heldout` checks the freeze and refuses on any mismatch, the held-out cells land with Task 6 |
| `studio_adapter.py` | Auth, load/status checks, threads, streamed completions, saved fit metadata | Day 1 |
| `studio_server.py` | Isolated loopback Studio launch and the prompt-capture hooks | Day 1 |
| `policies.py` | Turn groups, the shared tool-result cap, Trim, Mask and the rolling Summary | Day 2 |
| `datasets.py` | Cases with gold answers kept apart, case hashes, the smoke fixtures | Day 2 |
| `configs/run.yaml`, `configs/summary_prompt.txt`, `configs/summary_shorten_prompt.txt` | Budgets, model, runtime pins, tuning candidates; the Summary update and shorten prompts | Day 1; prompts Day 2 |
| `notebooks/colab.ipynb` | The Colab run, in plan order | Day 1 cells (optional now) and Day 2 smoke cells |
| `notebooks/inspect_drive.ipynb` | Reads a finished run's gate and call logs from Drive on a CPU runtime, after the GPU session is gone; writes nothing | Day 2 |
| `notebooks/rebuild_gate_from_drive.ipynb` | CPU only: rebuilds each Day 2 gate from Drive at the run's commit, compares it with the saved gate, zips the evidence from Drive | Day 2 |
| `tests/` | Pure CPU tests plus `test_studio_live.py` (Day 1 gate and Day 2 `smoke/gate.json` check, Colab only) | Day 1 and Day 2 |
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
| `generate-diagnostics --config <c> --full-fit` / `--calibrate` | Sizes Full on both splits' longest input (tokenize-only) and loads it once (`full_fit.json`); counts each dev case and estimates its checkpoints (`calibration.json`) |
| `run --suite diagnostic --split dev --config <c> --capture-log <log>` | Runs the next pending development stage: each tuning step (two candidates), then the confirmation pass, then `projection.json` (held-out time against the budget, Mask cut first if over) |
| `freeze --config <c>` | Writes `freeze/freeze.json` (Drive first, `complete.json` last): ids and case hashes, every data file's sha256 (the sealed answers' bytes), generator seed and target, tuning winners, Summary's prompt hash, the Mask rule, Full's window, `checker_hash`, the validity code's sha256, the model files' sha256 (from preflight's llama-server `-m`), llama.cpp release and tag, GPU, commit, lock file, config hash, the broken-probe exclusion rule and the post-cut scope with reasons. Refuses until every tuning step, the confirmation, `full_fit.json` and a fitting projection are recorded on both sides; also refuses on uncommitted or untracked changes under `experiments/auto_compaction`, on any invalid_protocol confirmation cell, and on dev Native cells below `min_checkpoints` unless `--accept-below-min-checkpoints "<reason>"` is given (the reason and the cells are recorded); `min_checkpoints` and `gpu_hours_budget` are pinned too; the same content again is a no-op, other content refuses |
| `run --suite diagnostic --split heldout --config <c>` | Recomputes every freeze field (the model files' sha256 once per invocation) and refuses before loading a model if any differs, naming each field |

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
- Studio's home, database, archive and credentials live under the experiment directory. Never
  under `~/.unsloth/studio`.
- The evidence zip (notebook section 16, `write_evidence_zip`) holds each experiment's local
  files plus every file its Drive folder has that the local disk does not, so cells a resumed
  run reused from an earlier session are in it too; a file on both sides comes from the local
  disk. It never holds a Studio home, refuses symlinks and an unmounted Drive, and is checked for
  credential files.
- Weights, data, run artifacts, credentials and notebook outputs stay out of Git (`.gitignore`).
