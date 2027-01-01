# MiniGPT research roadmap

MiniGPT investigates the effect of model depth and width on short English conversations. The current research design uses a shared decoder architecture and controlled comparisons of six configurations.

## Model family

All candidates use learned absolute positions, pre-LayerNorm, causal attention with 64-dimensional heads, tied token embeddings and SwiGLU. The proposed research vocabulary contains 12,288 tokens with a context of 1,024 tokens. These identities will be bound to the research data release after preparation. The local synthetic fixture uses a separate vocabulary and context.

| Candidate | Layers | Width | Heads | FFN branch | Parameters |
|---|---:|---:|---:|---:|---:|
| A | 8 | 512 | 8 | 1368 | 32,074,112 |
| B | 12 | 640 | 10 | 1704 | 67,551,936 |
| C | 20 | 512 | 8 | 1368 | 69,960,128 |
| D | 12 | 768 | 12 | 2048 | 95,291,904 |
| E | 18 | 640 | 10 | 1704 | 97,067,424 |
| F | 16 | 768 | 12 | 2048 | 123,647,488 |

Candidate B also has a distinct GELU variant for a controlled activation comparison. The proposed experiment compares matched scored targets, fixed data releases and evaluation protocols.

## Milestones

| Stage | Deliverable | Status |
|---|---|---|
| M0 | Development environment and chat demo | Verified locally |
| M1 | Versioned contracts and artifact storage | Verified locally |
| M2a | Reference model, token generation and weight reload | Verified locally |
| M2b | Synthetic data, masks, packing and replay | Verified locally |
| M3 | Training, evaluation, checkpoint resume and export | Planned |
| M4 | Local model inference integrated with the chat site | Planned |
| M5 | Local orchestration and recovery | Planned |
| M6 | Source preparation and execution adapters | Planned |
| M7 | Pilot experiments and protocol freeze | Planned |
| M8 | Controlled model comparison | Planned |
| M9 | Model selection, independent evaluation and local delivery | Planned |

The first end-to-end milestone uses synthetic data to verify that the model learns, reloads a checkpoint and serves a reply. Larger datasets and experiments require separate source and licensing review, measured device performance and frozen evaluation rules. Research weights and benchmark results have yet to be produced.
