# Public ADR Repositories and Training Corpus Assessment

## Corpus Requirements for `adr-model`

Training a code-change-to-ADR classifier requires **paired artifacts**: accepted ADR documents alongside historical code commits, pull request diffs, and repository graphs. Standalone collections of Markdown files teach ADR document structure, yet standalone collections cannot supervise diff-alignment heads without linked source repositories.

## Tier 1: Multi-Repository Research Index

- **`software-competence-center-hagenberg/ADR-Study-Dataset`** (IEEE Access, DOI `10.1109/ACCESS.2023.3287654`):
  - **Contents**: Crawled JSON metadata for **921 public GitHub repositories** containing ADRs.
  - **Empirical Distribution**: Approximately **50% of indexed repositories contain only 1 to 5 ADRs**. Most repositories follow the Michael Nygard ADR template.
  - **License Constraint**: The dataset distributes metadata only. Harvesting pipelines must fetch raw ADR files and git diffs from upstream repositories under each repository license.
  - **Recommended Action**: Filter the 921 entries to repositories with at least 10 ADRs, permissive licenses, and languages supported by TrailTracker.

## Tier 2: Co-Located Code and ADR Repositories (Primary Training Target)

Co-located repositories store ADRs inside the application git history and support full temporal replay (`git log`, diff extraction, and `trailtracker extract domains`):

| Repository | ADR Path | Verified Count | License | Training Value |
| :--- | :--- | :--- | :--- | :--- |
| `backstage/backstage` | `docs/architecture-decisions/` | 17 entries | Apache-2.0 | Large TypeScript monorepo with explicit PR discussions and domain boundaries. |
| `PostHog/posthog` | `docs/published/handbook/engineering/` | 17 entries | MIT / Enterprise | Python, TypeScript, and Rust codebase with active architectural evolution. |
| `18F/identity-site` | Indexed in `ADR-Study-Dataset` | Multi-year log | CC0 / Public Domain | Production web application with strict security and compliance ADRs. |
| `ARMmbed/mbed-os` | Indexed in `ADR-Study-Dataset` | Multi-year log | Apache-2.0 | Embedded C/C++ repository testing low-level hardware and layer boundaries. |
| `PHOENIXCONTACT/MORYX-Framework` | `docs/adr/` | Active log | Apache-2.0 | Industrial .NET framework with clear modular domain boundaries. |
| `jonathanpopham/trailtracker` | `docs/decisions/` | 8 ADRs (`0001`–`0008`) | All Rights Reserved (Owner) | Local benchmark repository with exact domain and equivalence-certificate ADRs. |

Expand Tier 2 systematically by querying the GitHub Code Search API for `path:docs/adr`, `path:docs/decisions`, and `path:doc/architecture/decisions`.

## Tier 3: Standalone Ecosystem ADR Repositories

Tier 3 repositories separate ADR governance from application source trees:

- **`opendatahub-io/architecture-decision-records`**: 26 entries in `architecture-decision-records/` covering distributed data and AI platform decisions.
- **`redhat-developer/rhdh-adr`**: 12 entries in `decisions/` plus explicit lifecycle governance (`ADR-GUIDE.md`, `ADR-AI-GUIDE.md`).
- **`arachne-framework/architecture`**: 19 items documenting framework design choices.
- **`architecture-decision-record/architecture-decision-record`** and **`adr/madr`**: Template libraries and synthetic examples suitable only for parser unit tests.

*Limitation*: Pairing Tier 3 ADRs with code diffs requires resolving cross-repository PR links in organization issue trackers.

## Tier 4: Adjacent Design Corpora for Pretraining

Public ADR volume alone is small compared to general code-retrieval corpora. Bridge the data gap with two-stage curriculum training:

1. **Stage-1 Contrastive Pretraining**: Use large linked design-to-PR corpora (`rust-lang/rfcs` linked to `rust-lang/rust` PRs, `kubernetes/enhancements` KEPs linked to `kubernetes/kubernetes` PRs, and HuggingFace `fernandofa42/architecture-decisions-pt-en`).
2. **Stage-2 Calibrated Fine-Tuning**: Fine-tune decision heads and probability calibration on Tier 2 Nygard/MADR repositories enriched with TrailTracker structural deltas.
