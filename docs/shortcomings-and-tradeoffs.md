# Shortcomings, Failure Modes, and Engineering Tradeoffs

## Identified System Shortcomings

### 1. Scarcity of Ground-Truth Violation Examples
Merged commits on `main` predominantly represent compliant or unrelated changes. True ADR violations rarely merge without remediation, creating severe class imbalance against `POTENTIAL_VIOLATION`.

- **Mitigation**: Mine pre-review pull request commits, superseding commits, and synthetic counterfactual diff mutations.

### 2. Negation and Rejected-Option Confusion
ADRs routinely name rejected technologies (for example, *"Reject Redis caching; store session state in PostgreSQL"*). Cosine similarity in bi-encoders assigns high similarity between `import redis` and the PostgreSQL ADR without distinguishing compliance from violation.

- **Mitigation**: Split ADRs into `decision_clause` and `rejected_alternatives` spans, and classify polarity with a Stage-2 cross-encoder.

### 3. Cross-Cutting Invariants Escape TrailTracker Domains
`trailtracker extract domains` partitions a repository into structural clusters. However, repository-wide ADRs (such as forbidding `unsafe` blocks, enforcing structured logging, or mandating license headers) apply across every domain.

- **Mitigation**: Tag every ADR at ingestion as `DOMAIN_SCOPED`, `LAYER_SCOPED`, or `GLOBAL_INVARIANT`. Evaluate `GLOBAL_INVARIANT` ADRs on every diff regardless of domain cluster.

### 4. Heuristic Domain Drift and Unresolved Dynamic Edges
TrailTracker domain clustering is deterministic for a fixed graph, yet large refactors shift cluster boundaries. Reflection, dependency injection, dynamic dispatch, and cross-language FFI also produce `ambiguous` or `external` call edges.

- **Mitigation**: Anchor ADR domain bindings to stable symbol and path prefixes, and pass TrailTracker edge-resolution ratios directly into `escalation_score`.

### 5. Omission Blindness in Diffs
Unified diffs record added and removed tokens, not omitted obligations (for example, adding an HTTP route while omitting a required audit-log call).

- **Mitigation**: Emit TrailTracker structural event tokens (such as `[NEW_PUBLIC_SYMBOL]` or `[NEW_CROSS_DOMAIN_EDGE]`) so the cross-encoder detects missing required co-changes.

### 6. Temporal Leakage and ADR Lifecycle Drift
ADRs change status from `Proposed` to `Accepted`, `Deprecated`, or `Superseded`. Evaluating historical commits against future ADRs leaks future labels during training, and evaluating new commits against superseded ADRs generates false alarms.

- **Mitigation**: Enforce strict commit-after-acceptance timestamp filtering in training and filter out non-active ADR statuses at inference.

### 7. Cross-Repository Calibration Degradation
Probabilities calibrated on open-source repositories drift when deployed on an unseen private codebase with unfamiliar domain vocabulary.

- **Mitigation**: Recalibrate temperature per target repository and escalate predictions inside the conformal abstention band to System 2 review.

## Core Tradeoff Matrix

| Tradeoff Axis | Option A | Option B | Recommended Balance |
| :--- | :--- | :--- | :--- |
| **Encoder Context vs. Latency** | 512-token encoder (`CodeBERT` / `UniXcoder`): lowest memory, truncates diffs. | 8,192-token encoder (`CodeRankEmbed` + `ModernBERT`): full ADR + diff, ~2–3x FLOPs. | Benchmark `UniXcoder` as floor; adopt 8k `CodeRankEmbed` + `ModernBERT-base` cascade. |
| **Topology** | Bi-encoder only: sub-10ms retrieval, weak on negation and violations. | Cross-encoder on all ADRs: accurate polarity, scales linearly with ADR count. | Two-stage cascade: bi-encoder + domain filter retrieves top-$k$; cross-encoder scores top-$k$. |
| **TrailTracker Coupling** | Hard domain gate: skips non-matching domains for speed; misses cross-cutting rules. | Soft structural features + global bypass: slightly more pairs, preserves recall. | Hard gate only for `DOMAIN_SCOPED` ADRs; always evaluate `GLOBAL_INVARIANT` ADRs. |
| **Violation Supervision** | Organic git history only: high realism, extreme scarcity of negative violations. | Synthetic LLM/AST violation mutations: abundant negatives, risk of synthetic artifacts. | Pretrain on synthetic + RFC pairs; calibrate final decision heads on real PR revisions. |
| **Operating Threshold** | High precision threshold: low developer noise, misses subtle architectural drift. | High recall threshold: catches subtle drift, increases System 2 escalation cost. | Tune System 1 for high recall into a cheap System 2 verification tier before alerting humans. |
