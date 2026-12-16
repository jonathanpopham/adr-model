# ADR 0001: Baseline Architecture for the System 1 ADR Classifier

- **Status**: Accepted
- **Date**: 2026-12-15

## Context

Software teams record architectural constraints in Architectural Decision Records (ADRs), yet routine code reviews miss gradual architectural drift. Invoking a large autoregressive reasoning model on every commit across every ADR incurs high latency and token cost. The system requires a fast, low-cost System 1 classifier modeled on Jev to evaluate code diffs against active ADRs with calibrated probabilities.

## Decision

1. **Adopt `answerdotai/ModernBERT-base` With a Span-Aware `768`-Dim Jev ADR Head**:
   - Use `ModernBERT-base` (149M parameters, 8,192-token context, `sdpa` attention, `trust_remote_code=False`) as the primary single-pass encoder.
   - Pool `[DECISION]`, `[REJECTED]`, `[TRAILTRACKER]`, and `[DIFF]` token spans and compute differential alignment/conflict interaction vectors.
   - Retain `CodeBERT`, `UniXcoder`, and `CodeRankEmbed` compatibility through the shared `768`-dimensional `AutoModel` interface.
2. **Curate a Verified ~1,000-ADR Pinned Training Manifest**:
   - Lock `data/verified_adr_manifest.json` to **1,049 verified ADRs** across **20 non-fork, co-located code+ADR repositories** pinned to 40-character Git SHAs.
3. **Run Training and Verification Inside a Hardened Isolated Docker Container**:
   - Execute under non-root `UID 10001` with a read-only root filesystem, `--cap-drop=ALL`, and `--security-opt=no-new-privileges`.
4. **Emit Typed Jev-Style Decision Primitives**:
   - Output calibrated probabilities for `relevance` (boolean), `alignment` (`COMPLIANT`, `POTENTIAL_VIOLATION`, `SUPERSEDING`, `UNRELATED`), and `escalation_score` (continuous `[0.0, 1.0]`).
5. **Separate ADR Scope and Code-Inferability Classes**:
   - Filter out non-code ADRs (`DOCUMENTATION_OR_GOVERNANCE` and `PROCESS_OR_EXTERNAL_OPS`) before training and short-circuit non-code ADRs at inference.
   - Classify each code-inferable ADR into `DOMAIN_SCOPED`, `LAYER_SCOPED`, or `GLOBAL_INVARIANT` so cross-cutting rules bypass hard TrailTracker domain pruning.
6. **Train with Temporal Causality and Proper Scoring Rules**:
   - Pair each commit strictly with ADRs accepted before the commit timestamp.
   - Augment violation training examples through PR revision mining and counterfactual diff mutations.
   - Calibrate output probabilities with a Brier score penalty and post-hoc temperature scaling.

## Rejected Options

- **Autoregressive LLM per Commit**: Rejected for System 1 filtering due to 10x to 50x higher latency, uncalibrated token confidence, and fragile JSON generation.
- **CodeBERT-Only Single Bi-Encoder**: Rejected as the production architecture because the 512-token limit truncates multi-hunk diffs and cosine similarity alone confuses accepted decisions with rejected alternatives.
- **Hard TrailTracker Domain Filtering for All ADRs**: Rejected because global architectural invariants apply across all structural clusters.

## Consequences

- **Positive**: Sub-100ms inference per commit, explicit handling of prose negation and diff polarity, and bounded escalation to System 2 reviewers.
- **Negative**: Requires an ADR polarity parser, a TrailTracker invocation step during feature extraction, and curated violation examples to prevent class-imbalance collapse.
