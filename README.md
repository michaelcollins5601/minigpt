# MiniGPT

MiniGPT studies how depth, width and training efficiency affect short English conversations. The [research plan](PLAN.md) describes six proposed decoder-only Transformers. The repository contains a working chat demo, a reference decoder and a reproducible synthetic data pipeline (M0 through M2).

The site streams scripted replies. The reference models use fresh weights. Training, benchmark results and site integration are future work.

## Project status

M2 is complete locally. Model weights are initialized for synthetic tests. The next milestone is the local training and evaluation engine. Source code is available under the [MIT License](LICENSE).

## Run the local demo

Use Python 3.11 or later. From the repository root on macOS or Linux, run the following commands.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r web/requirements.txt
.venv/bin/python -m uvicorn web.main:app --host 127.0.0.1 --port 8000
```

Open [MiniGPT](http://127.0.0.1:8000/). The server serves the [Linen interface](DESIGN.md) and API together. Use one worker so each stop request can reach its running reply. The app is intended for a single local user and has no login.

- Try **New chat** and ask “Write a two-line story about the moon.” Follow up with “What would you call it?”
- Press Enter to send or Shift+Enter for a line break. The square stops generation and keeps the partial reply.
- Search titles and message text in the sidebar. Use **⋯** or right-click a chat to pin, rename, export a plain text copy, or delete it. Confirming deletion removes its messages too.
- Hover over a message or use keyboard focus to copy it, edit your prompt or regenerate a reply. On touchscreens the actions stay visible.
- Editing or regenerating the latest turn replaces it when the response completes. Stopping a replacement keeps the previous version. Revising an earlier turn opens a separate chat so the original conversation stays intact.
- When reading earlier messages, use the down arrow to jump to the latest reply.
- Choose **System**, **Light** or **Dark** in the upper-right corner. The browser remembers the choice across visits.
- **Developer mode** shows word counts and timing for the simulated stream. Model performance will be measured separately.

SQLite creates `web/storage/minigpt.db` with five sample conversations on first launch. The database stays out of Git. Set `MINIGPT_DB_PATH` to choose another local file. [The demo generator](web/demo.py) supplies the replies without a model download or an external API.

Run the tests with disposable databases.

```sh
.venv/bin/python -m pip install -r web/requirements-dev.txt
.venv/bin/python -m pytest -q tests/test_web.py
```

## Local development

Use a separate environment for ML work. From the repository root with uv (tested with 0.14.0) and Python 3.13, run

```sh
UV_PROJECT_ENVIRONMENT=.venv-ref uv sync --locked --python 3.13 --extra engine-local --extra web-demo --extra dev
.venv-ref/bin/python -m minigpt.entrypoints.preflight configs
.venv-ref/bin/python -I scripts/smoke_reference.py
.venv-ref/bin/python -m pytest -q
.venv-ref/bin/ruff check .
.venv-ref/bin/mypy
```

Preflight checks configuration compatibility, hashes every data file referenced by the manifest and prints the resolved configuration and release identities. It does no training. The smoke script tests a tokenizer, matrix multiplication and an in-memory safetensors round trip. Pass `--device mps` on supported Macs or `--device cuda` on a configured Linux GPU host. Device selection is explicit.

[pyproject.toml](pyproject.toml) defines independently selectable extras. [uv.lock](uv.lock) covers macOS arm64 and Linux x86-64. Use an explicit `UV_PROJECT_ENVIRONMENT` with uv to preserve the standalone demo environment.

| Extra | Purpose |
| --- | --- |
| web-demo | FastAPI and Uvicorn. Works without ML and cloud libraries. |
| prepare | Tokenizers and NumPy for data work |
| inference | PyTorch, NumPy, tokenizers and safetensors |
| engine-local | Same numerical stack as inference |
| engine-cloud | Engine stack plus Azure identity and Blob SDKs. Provider adapters are planned for M6. |
| web-model | Web and inference dependencies for future integration |
| dev | pytest, HTTPX, Ruff and mypy |

**Verification scope.** The original 15 web tests passed before M0. Clean installations exercised the packaged demo on Python 3.14.11 and the reference stack on Python 3.13.1 with PyTorch 2.16.0 on macOS arm64, CPU and MPS. Linux/CUDA dependencies were resolved in a dry run. Hardware verification is pending. No model or corpus downloads are required.

## Reference model and data (M2)

Prepare [synthetic records](configs/data/synthetic.json) locally and run the integration checks from the repository root.

```sh
.venv-ref/bin/python -I -m minigpt.entrypoints.prepare_fixture runs/tiny/m2
.venv-ref/bin/python -m pytest -q tests/integration/test_reference_forward.py
```

The preparer needs the `prepare` extra. It fits a byte-level BPE on pretraining text only. The sample yields 280 IDs, 250 pretraining targets, and 25 supervised chat targets including four assistant stops. The separate validation sets have 56 and 26 targets. The first validation group is the quick subset. Role-tagged validation and simulated held-out tasks are separate from both training releases. Run again to verify identical outputs. Choose a fresh destination for a changed recipe.

To inspect the first update in the reference environment, run this Python example from the repository root.

```python
from pathlib import Path

from minigpt.data.fixtures import open_streams
from minigpt.data.reader import BatchReader
from minigpt.entrypoints.preflight import check_model_data
from minigpt.models.config import fixture_config
from minigpt.models.registry import build_model

streams = open_streams(Path("runs/tiny/m2/pt/release.json"))
release = streams.release
config = fixture_config(
    vocab_size=release.vocab_size,
    tokenizer_sha256=release.tokenizer.sha256,
    template_sha256=release.template.sha256,
)
check_model_data(config, release)
reader = BatchReader(streams)
batch, proposed = reader.read_batch()
model = build_model(config)
print(model(batch).shape, batch.scored_targets)  # [1, 64, 280], 64
```

Labels are shifted once in Data. Ignore `-100` positions when computing loss. Commit the proposed cursor only after the entire update succeeds. Retrying before commit returns the same logical batch. Use `BatchReader(streams, restore=cursor)` to resume and `BatchReader(streams, "validation")` for independent evaluation. The reader materializes the fixture in memory.

The [catalogue](configs/models) uses one [decoder](src/minigpt/models/gpt.py) for A–F and a B GELU pilot. Resolve `base.json` with a candidate such as `a.json` using `resolve_model_config`. Catalogue tokenizer and template hashes remain unset until the research data release. The [registry](src/minigpt/models/registry.py) builds fresh FP32 weights or loads strict safetensors artifacts. [Token generation](src/minigpt/models/generation.py) recomputes the full prefix for greedy or seeded top-p decoding.

## Synthetic fixtures and artifacts

The [tiny base](configs/models/tiny-base.json) and [candidate](configs/models/tiny.json) describe two layers, width 64, one head and a 168-wide SwiGLU branch. The layout implies 118,048 unique parameters. The separate `tiny-bytes-v1` identity uses 32 positions and 262 IDs. IDs 0–5 represent PAD, BOS, EOS, USER, ASSISTANT and END. Each byte maps to its value plus six. The [synthetic release](configs/data/tiny.json) describes two training updates of 32 targets each and a separate 32-target validation example. The reader reproduces these original records alongside the separate BPE fixture.

- [Shared contracts](src/minigpt/contracts) use immutable records and explicit schema versions in persisted JSON. Canonical bytes use sorted compact UTF-8 JSON. SHA-256 identifies raw payloads. Logical record hashes exclude artifact locations, retaining IDs, sizes, digests and parent hashes.
- [Local storage](src/minigpt/adapters/filesystem.py) accepts bytes or files on a private local POSIX filesystem. Each ID owns one immutable directory. Publication verifies the staged payload, manifest and completion marker before renaming within the same filesystem. Read through the store to recheck integrity. Repeating an identical publication is safe. Restage after a failed write.
- [Integration tests](tests/integration) exercise fresh-process reads, offline imports, compatibility failures and dependency boundaries. [Inference fixtures](tests/inference) check bundle metadata and additive reply streams. The decoder can load weights and generate token IDs. The serving runtime is planned for M4.

Keep versioned synthetic files under `configs/`. Local output paths are ignored by Git.

| Path | Contents |
| --- | --- |
| `runs/tiny/<run-id>/` | Disposable synthetic runs |
| `artifacts/<namespace>/` | Local artifact store roots |
| `data/private/` | Private source material |
| `checkpoints/`, `logs/` | Training state and observations |
| `local-models/bundles/` | Local inference bundles |
| `evaluation/sealed/` | Independent held-out evaluation |
