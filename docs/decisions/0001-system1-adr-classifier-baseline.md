# ADR 0001: Baseline Architecture for the System 1 ADR Classifier

- **Status**: Proposed
- **Date**: 2026-12-15

## Context

Software teams record architectural constraints in Architectural Decision Records (ADRs), yet routine code reviews miss gradual architectural drift. Invoking a large autoregressive reasoning model on every commit across every ADR incurs high latency and token cost. The system requires a fast, low-cost System 1 classifier modeled on Jev to evaluate code diffs against active ADRs with calibrated probabilities.

## Decision

1. **Adopt a Non-Autoregressive Two-Stage Cascade**:
   - Stage 1 combines deterministic TrailTracker domain/layer filtering with an 8,192-token bi-encoder (`CodeRankEmbed` or `jina-embeddings-v2-base-code`).
   - Stage 2 evaluates candidate `(diff, trailtracker_delta, adr)` triples with an 8,192-token cross-encoder (`ModernBERT-base`) and retains `CodeBERT`/`UniXcoder` solely as 512-token ablation baselines.
2. **Emit Typed Jev-Style Decision Primitives**:
   - Output calibrated probabilities for `relevance` (boolean), `alignment` (`COMPLIANT`, `POTENTIAL_VIOLATION`, `SUPERSEDING`, `UNRELATED`), and `escalation_score` (continuous `[0.0, 1.0]`).
3. **Separate ADR Scope Classes**:
   - Classify each ADR into `DOMAIN_SCOPED`, `LAYER_SCOPED`, or `GLOBAL_INVARIANT` so cross-cutting rules bypass hard TrailTracker domain pruning.
4. **Train with Temporal Causality and Proper Scoring Rules**:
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
