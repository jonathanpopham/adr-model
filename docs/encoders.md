# Encoder Evaluation for ADR-to-Code Classification

## Requirements for the Encoder

An encoder for `adr-model` must satisfy four operational constraints:

1. **Bimodal Alignment**: Bridge natural-language architectural prose and source-code diffs across multiple programming languages.
2. **Sufficient Context Window**: Fit a normalized ADR (400 to 1,200 tokens), TrailTracker structural delta (150 to 400 tokens), and diff hunks without truncation.
3. **Polarity Sensitivity**: Distinguish accepted decisions from rejected alternatives in prose, and distinguish added lines from deleted lines in diffs.
4. **System 1 Latency**: Complete inference in under 100 milliseconds per commit on developer hardware or standard CI runners.

## Assessment of CodeBERT

`microsoft/codebert-base` (125M parameters, MIT license) provides fast inference and bimodal pretraining on CodeSearchNet. However, CodeBERT exhibits three significant limitations for ADR compliance classification:

1. **512-Token Context Ceiling**: Concatenating an ADR and a multi-hunk diff exceeds 512 tokens in most real pull requests, forcing lossy chunking.
2. **Static Snippet Pretraining**: CodeBERT trained on static function-docstring pairs rather than unified diffs (`+` and `-` transitions) or dependency graphs.
3. **Limited Language Set**: Pretraining covered six languages (Python, Java, JavaScript, PHP, Ruby, Go) and excluded Rust, TypeScript, C#, SQL, and Terraform.

CodeBERT remains valuable as a fast baseline benchmark, not as the primary long-context backbone.

## Candidate Encoder Matrix

| Model | Parameters | Max Context | License | Architecture Role | Key Strengths and Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `microsoft/codebert-base` | 125M | 512 | MIT | Baseline Cross-Encoder | Fast CPU/GPU baseline; 512-token cap truncates long ADRs and multi-file diffs. |
| `microsoft/unixcoder-base` | 125M | 512–1,024 | MIT | AST-Aware Baseline | Adds flattened AST pretraining and contrastive alignment; outperforms CodeBERT at identical size. |
| `microsoft/graphcodebert-base` | 125M | 512 | MIT | Graph-Aware Baseline | Incorporates data-flow edges; still restricted by the 512-token limit and six-language corpus. |
| `nomic-ai/CodeRankEmbed` | 137M | 8,192 | MIT | Stage-1 Bi-Encoder | Trained on 21M CoRNStack pairs; 8k window fits full files and ADRs with low memory use. |
| `jinaai/jina-embeddings-v2-base-code` | 161M | 8,192 | Apache-2.0 | Stage-1 Bi-Encoder | Supports 30 programming languages plus technical English; fast bidirectional ALiBi attention. |
| `answerdotai/ModernBERT-base` | 149M | 8,192 | Apache-2.0 | Stage-2 Cross-Encoder | Pretrained on code and prose with 8k window and unpadded FlashAttention; suited for joint decision heads. |
| `BAAI/bge-code-v1` | 1.5B–2B | 8,192+ | Apache-2.0 | Heavy Teacher / Reranker | Strong cross-language code-to-prose retrieval; too heavy for CPU-only pre-commit hooks. |

## Recommended Two-Stage Encoder Topology

Combine fast candidate retrieval with joint token-level cross-attention:

1. **Stage 1 (Candidate Retrieval — Bi-Encoder + TrailTracker Filter)**:
   - Pre-embed all accepted ADRs offline with `CodeRankEmbed` (137M) or `jina-embeddings-v2-base-code` (161M).
   - Union top-$k$ dense semantic matches with ADRs bound to the touched TrailTracker domains and all `GLOBAL_INVARIANT` ADRs.
2. **Stage 2 (Decision Evaluation — Cross-Encoder)**:
   - Feed `(diff_hunks, trailtracker_delta, candidate_adr)` into a fine-tuned `ModernBERT-base` (149M) cross-encoder with typed classification heads.
   - Cross-attention across the 8,192-token window resolves negation in ADR prose against exact added or removed lines in the diff.
