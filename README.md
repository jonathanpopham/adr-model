# adr-model

`adr-model` implements a System 1 classifier to check code changes against Architectural Decision Records (ADRs).

## System Objective

The classifier evaluates a code diff and determines if the diff obeys, supersedes, or conflicts with accepted ADRs. Following the Jev System 1 pattern, the model omits prose generation and emits calibrated probabilities over typed decision primitives in one forward pass.

## Locked-In Baseline Stack

- **Primary Encoder**: `answerdotai/ModernBERT-base` (149M parameters, `hidden_size = 768`, 8,192-token window, native `sdpa`, Apache-2.0).
- **Decision Head**: Span-aware Jev ADR head pooling `[DECISION]`, `[REJECTED]`, `[TRAILTRACKER]`, and `[DIFF]` spans with differential alignment/conflict interactions.
- **Calibration**: Class-weighted focal loss plus multi-class Brier penalty and post-hoc temperature scaling.
- **Verified ADR Library**: `data/verified_adr_manifest.json` pins **1,049 verified ADRs** across **20 non-fork code+ADR repositories** (`898` verified `code_inferable=True` ADRs after full-corpus harvest filtering).
- **Bundled TrailTracker Engine**: Multi-stage Docker build compiles std-only Rust `trailtracker v0.1.1` (`07a63af4`) directly into `/usr/local/bin/trailtracker`.
- **Isolated Execution**: Hardened read-only Linux Docker container (`UID 10001`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`).

## Quick Start (Isolated Docker Environment)

Build the isolated image, run the test suite, and execute the initial System 1 pipeline run:

```bash
bash scripts/run-isolated.sh
```

Or execute via Docker Compose:

```bash
docker compose run --rm adr-model
```

Inspect the structured run report in `artifacts/initial-run/initial_run_report.json`.

## CLI Subcommands

- `adr-model audit-manifest`: Verify repository uniqueness, 40-character commit SHAs, licenses, and the 1,049 ADR file entries.
- `adr-model harvest-sample`: Fetch, SHA-256 hash, and content-verify a sample of pinned ADRs into JSONL.
- `adr-model harvest-all`: Concurrently fetch, hash, and classify all 1,049 pinned ADRs into code-inferable and non-code JSONL sets.
- `adr-model benchmark`: Execute the 5-Gate repository-disjoint encoder bake-off and TrailTracker ablation benchmark.
- `adr-model run-initial`: Audit the manifest, harvest pinned ADRs, adapt and temperature-calibrate the Jev ADR head, and write metrics.
- `adr-model predict --adr FILE --diff FILE`: Evaluate one unified git diff against one Markdown ADR.

## Repository Layout

- `Dockerfile` and `docker-compose.yml`: Isolated container specification.
- `scripts/run-isolated.sh`: Reproducible container build, test, and initial run launcher.
- `data/verified_adr_manifest.json`: Pinned manifest of 1,049 verified ADRs across 20 repositories.
- `src/adr_model/`: Parser, TrailTracker structural delta adapter, span serializer, Jev classifier, calibration, and CLI.
- `tests/test_system1_pipeline.py`: Automated verification tests.
- `docs/`: Architecture, encoder comparison, corpus inventory, TrailTracker self-audit (`docs/trailtracker-audit.md`), tradeoffs, and ADR 0001.
