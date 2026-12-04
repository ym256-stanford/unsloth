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
| `runner.py` | Config validation, the CLI and per-case saves | Day 1: `validate-config` and `preflight`. Day 2: `CaseStore` and `check_durable_root`; later commands refuse until their day |
| `studio_adapter.py` | Auth, load/status checks, threads, streamed completions, saved fit metadata | Day 1 |
| `studio_server.py` | Isolated loopback Studio launch and the prompt-capture hooks | Day 1 |
| `configs/run.yaml` | Budgets, model, runtime pins, tuning candidates | Day 1 |
| `notebooks/colab.ipynb` | The Colab run, in plan order | Day 1 cells |
| `tests/` | Pure CPU tests plus `test_studio_live.py` (the Day 1 gate, Colab only) | Day 1 |
| `policies.py`, `datasets.py`, `scoring.py`, `report.py`, `configs/*_prompt.txt` | Policies, data, scoring and report | Days 2–6 |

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
  release; preflight checks both against what is on disk and records them in the manifest.
- A failed preflight stops the notebook, and the live tests refuse to run on one. Negative
  controls count only if the control thread really checkpointed and searched its archive.
- Baselines send `context_overflow="error"` with no thread or tools, so no hidden Native compaction.
- Durable results go to the authorized Drive folder (`durable_root`) only. A case is complete only
  once its attempt's files are copied there, checksums verified, and a `complete.json` written
  last. Resume trusts that record alone. A changed file or another data/config hash is an
  error, not a skip. A save whose files never all reached Drive reruns. An interrupted attempt
  is kept, its cost counted, and the case restarts as a fresh attempt. Saved files are
  immutable. Symlinks are refused.
- Studio's home, database, archive and credentials live under the experiment directory. Never
  under `~/.unsloth/studio`.
- Weights, data, run artifacts, credentials and notebook outputs stay out of Git (`.gitignore`).
