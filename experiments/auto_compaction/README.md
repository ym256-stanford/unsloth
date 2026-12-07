# Auto-compaction evaluation

Measures Studio's Native checkpoint compaction against Trim, Mask, a rolling Summary and a
Full-context reference across repeated context overflows. Design and schedule:
`plans/2026-11-17-auto-compaction-evaluation.md` (kept outside Git in the main checkout).

Nothing here changes production Studio code. Studio is driven through its HTTP API, and the
only hook (`studio_server.install_capture_hook`) records payloads without altering them.

## Layout

| Path | What it does | Status |
| --- | --- | --- |
| `runner.py` | Config validation, canonical replay, append-only call logs, durable attempts and resume, the `smoke` gate, and the CLI | Day 1: `validate-config`, `preflight`; Day 2: replay, storage and `smoke`; later commands refuse until their day |
| `studio_adapter.py` | Auth, load/status checks, threads, streamed completions, saved fit metadata | Day 1 |
| `studio_server.py` | Isolated loopback Studio launch and the prompt-capture hook | Day 1 |
| `policies.py` | Turn groups, the shared tool-result cap, Trim, Mask and the rolling Summary | Day 2 |
| `datasets.py` | Cases with gold answers kept apart, case hashes, the smoke fixtures | Day 2 |
| `configs/run.yaml`, `configs/summary_prompt.txt` | Budgets, model, runtime pins, tuning candidates; the Summary prompt | Day 1; prompt Day 2 |
| `notebooks/colab.ipynb` | The Colab run, in plan order | Day 1 cells (optional now) and Day 2 smoke cells |
| `notebooks/rebuild_gate_from_drive.ipynb` | CPU only: rebuilds each Day 2 gate from Drive at the run's commit, compares it with the saved gate, zips the evidence from Drive | Day 2 |
| `tests/` | Pure CPU tests plus `test_studio_live.py` (Day 1 gate and Day 2 `smoke/gate.json` check, Colab only) | Day 1 and Day 2 |
| `scoring.py`, `report.py`, further `configs/*_prompt.txt` | Scoring and report | Days 3–6 |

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

## Rules this workspace keeps

- Budgets match Studio's own formula: 2,048 → 1,536 prompt tokens, 4,096 → 3,584 (512 output).
- Explicit context sizes only. Auto, 0 or anything Studio would resize is rejected.
- One slot, speculative decoding off, thinking off, context shift off, all checked against
  what actually loaded (status and the llama-server command line), not just what was asked for.
- Baselines send `context_overflow="error"` with no thread or tools, so no hidden Native compaction.
- Tool results are capped once, before any policy, using Studio's own tokenizer: to cap a result
  the harness counts it, so `POST /api/inference/chat/count_tokens` does see the uncapped original.
  That call only tokenizes. It carries no thread, is not captured, archived or saved, and generates
  nothing. No generation request, saved row or llama-server payload ever holds the uncapped text
  (gate check 3).
- Studio's home, database, archive and credentials live under the experiment directory. Never
  under `~/.unsloth/studio`.
- Weights, data, run artifacts, credentials and notebook outputs stay out of Git (`.gitignore`).
