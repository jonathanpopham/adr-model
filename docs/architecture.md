# System 1 ADR Classifier Architecture

## Design Goal

`adr-model` implements a non-autoregressive System 1 classifier modeled on the Jev decision paradigm. The classifier maps a repository change state and active ADRs to calibrated, schema-bound probability distributions in one pass.

## Data Flow

```mermaid
flowchart LR
  Diff["Git Diff + Changed Files"] --> TT["TrailTracker CLI"]
  Repo["Repository Snapshot"] --> TT
  TT --> Delta["Structural Delta (Domains, Layers, Edges)"]
  ADRs["Accepted ADR Files"] --> Norm["ADR Polarity Parser"]
  Norm --> Filter["Domain + Global Candidate Filter"]
  Delta --> Filter
  Diff --> Enc["Two-Stage Encoder + Cross-Attention"]
  Delta --> Enc
  Filter --> Enc
  Enc --> Heads["Calibrated Decision Heads"]
  Heads --> Pass["Low Risk: Fast Pass"]
  Heads --> Esc["High Risk or High Entropy: System 2 Review"]
```

## Input State Schema

The classifier consumes an immutable `change_state` record containing three sections:

1. **Diff Representation**:
   - File paths, language identifiers, and change operation (`ADDED`, `MODIFIED`, `DELETED`, `RENAMED`).
   - Unified diff hunks with explicit addition (`[ADD]`) and deletion (`[DEL]`) polarity markers.
2. **TrailTracker Structural Delta**:
   - Output from `trailtracker extract domains` identifying touched structural clusters.
   - Output from `trailtracker extract layers` identifying cross-layer dependency additions or removals.
   - Output from `trailtracker query blast-radius` quantifying affected downstream symbols.
   - Call-resolution confidence flags (`resolved`, `ambiguous`, `external`) from the TrailTracker code graph.
3. **Normalized Candidate ADR**:
   - Lifecycle metadata (`adr_id`, `status`, `accepted_at`, `supersedes`).
   - Code-inferability gate (`code_inferable: bool` and `inferability_class`: `STRUCTURAL_BOUNDARY`, `API_OR_DATA_CONTRACT`, `LIBRARY_OR_LANGUAGE_RULE`, `DOCUMENTATION_OR_GOVERNANCE`, or `PROCESS_OR_EXTERNAL_OPS`). Non-code ADRs bypass diff classification.
   - Scope classification (`DOMAIN_SCOPED`, `LAYER_SCOPED`, or `GLOBAL_INVARIANT`).
   - Polarity-separated text spans: `decision_clause`, `rejected_alternatives`, and `constraints`.

## Typed Decision Primitives

Following the Jev System 1 interface, the classifier omits text generation and evaluates three typed primitives simultaneously:

| Primitive | Jev Equivalent | Output Type | Purpose |
| :--- | :--- | :--- | :--- |
| `relevance` | `noul` (Boolean) | `float` in `[0.0, 1.0]` | Estimates the probability that the code diff intersects the scope of the ADR. |
| `alignment` | `choice` | Probability distribution over 4 classes | Classifies the pair as `COMPLIANT`, `POTENTIAL_VIOLATION`, `SUPERSEDING`, or `UNRELATED`. |
| `escalation_score` | `score` | `float` in `[0.0, 1.0]` | Combines violation probability and predictive entropy to control System 2 routing. |

## Training and Calibration Objective

Standard cross-entropy loss frequently produces overconfident softmax probabilities on out-of-distribution codebases. Train the decision heads with a composite objective:

1. **Classification Loss**: Class-weighted focal loss or cross-entropy over `alignment` labels.
2. **Proper Scoring Rule**: Brier score penalty to align predicted probabilities with empirical frequencies.
3. **Post-Hoc Calibration**: Fit temperature scaling or Dirichlet calibration on a held-out repository split.
4. **Abstention Gate**: Route predictions inside the conformal uncertainty band directly to System 2 review.
