# adr-model

`adr-model` defines a System 1 classifier that checks code changes against Architectural Decision Records (ADRs).

## System Objective

The classifier evaluates a code diff and determines if the diff matches, obeys, or conflicts with accepted ADRs. The design follows the Jev System 1 model pattern. The classifier avoids autoregressive text generation and returns calibrated probabilities over typed decision outputs in one forward pass.

## Core Components

1. **TrailTracker Structural Extractor**: Runs `trailtracker` to compute deterministic code graphs, domain clusters, layer boundaries, and symbol blast radius.
2. **ADR Normalizer**: Parses Markdown ADR files into structured fields (`status`, `context`, `decision`, `rejected_options`, `consequences`, `scope`).
3. **Code-and-Text Encoder**: Encodes unified code diffs, TrailTracker structural deltas, and normalized ADR clauses into dense representations.
4. **Calibrated Decision Heads**: Computes three typed outputs per candidate ADR:
   - `relevance` (boolean probability in `[0.0, 1.0]`)
   - `alignment` (categorical distribution over `COMPLIANT`, `POTENTIAL_VIOLATION`, `SUPERSEDING`, `UNRELATED`)
   - `escalation_score` (calibrated risk and uncertainty score in `[0.0, 1.0]`)

## Repository Layout

- `README.md`: Project overview and repository map.
- `docs/architecture.md`: System 1 data flow, TrailTracker integration contract, and decision primitives.
- `docs/encoders.md`: Technical comparison of CodeBERT and modern long-context code encoders.
- `docs/corpus-sources.md`: Survey of public ADR repositories and training data tiers.
- `docs/shortcomings-and-tradeoffs.md`: Failure modes, mitigations, and engineering tradeoffs.
- `docs/decisions/0001-system1-adr-classifier-baseline.md`: Baseline architectural decision record for `adr-model`.

## Verification Rules

- Enforce temporal ordering so training evaluates commits only against ADRs accepted before the commit timestamp.
- Measure probability calibration with Expected Calibration Error (ECE) and Brier score alongside macro-F1.
- Escalate uncertain or high-risk diffs to a System 2 reviewer with bounded TrailTracker evidence packs.
