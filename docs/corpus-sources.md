# Public ADR Repositories and Verified Training Manifest

## Curated 1,049-ADR Pinned Training Manifest

`data/verified_adr_manifest.json` locks **1,049 verified ADR Markdown files** across **20 non-fork repositories** pinned to immutable 40-character Git commit SHAs. Every repository co-locates source code and ADRs in the same Git commit graph and excludes `README.md`, `index.md`, and blank ADR templates.

| Repository | Verified ADRs | Primary Language | SPDX License | Pinned Commit (`HEAD`) |
| :--- | ---: | :--- | :--- | :--- |
| `shopware/shopware` | 191 | PHP | MIT | `ef12cfcd` |
| `celestiaorg/celestia-core` | 86 | Go | Apache-2.0 | `8094eec6` |
| `ElektraInitiative/libelektra` | 82 | C | BSD-3-Clause | `1b7c0c7d` |
| `apache/james-project` | 78 | Java | Apache-2.0 | `1d61d605` |
| `vectordotdev/vector` | 78 | Rust | MPL-2.0 | `86064d4e` |
| `zooniverse/front-end-monorepo` | 65 | JavaScript | Apache-2.0 | `db934865` |
| `cosmos/cosmos-sdk` | 63 | Go | Apache-2.0 | `bd2781f1` |
| `mozilla/fxa` | 54 | TypeScript | MPL-2.0 | `dc66073e` |
| `SAP/cloud-sdk-js` | 49 | TypeScript | Apache-2.0 | `dc8feacc` |
| `CMS-Enterprise/easi-app` | 43 | TypeScript | Apache-2.0 | `55058ed9` |
| `UKGovernmentBEIS/beis-report-official-development-assistance` | 42 | Ruby | MIT | `b0cd58e1` |
| `DFE-Digital/buy-for-your-school` | 37 | Ruby | MIT | `e09f5835` |
| `guardian/dotcom-rendering` | 37 | TypeScript | Apache-2.0 | `1d92e110` |
| `winery/winery` | 34 | Java | Apache-2.0 | `f0a77f72` |
| `raster-foundry/raster-foundry` | 29 | Scala | Apache-2.0 | `eee86bf4` |
| `DFE-Digital/apply-for-teacher-training` | 28 | Ruby | MIT | `d9d6b5cb` |
| `dapr/dapr` | 24 | Go | Apache-2.0 | `5d28ef82` |
| `backstage/backstage` | 15 | TypeScript | Apache-2.0 | `a777b033` |
| `jonathanpopham/trailtracker` | 8 | Rust | Owner-All-Rights-Reserved | `07a63af4` |
| `PHOENIXCONTACT/MORYX-Framework` | 6 | C# | Apache-2.0 | `b8a04aa9` |
| **Total** | **1,049** | **10 Languages** | **Zero GPL / Zero Forks** | **20 Pinned SHAs** |

## Language Distribution Across the 1,049 Verified ADRs

- **TypeScript**: 198 ADRs (5 repositories)
- **PHP**: 191 ADRs (1 repository)
- **Go**: 173 ADRs (3 repositories)
- **Java**: 112 ADRs (2 repositories)
- **Ruby**: 107 ADRs (3 repositories)
- **Rust**: 86 ADRs (2 repositories: `vectordotdev/vector` and `jonathanpopham/trailtracker`)
- **C**: 82 ADRs (1 repository)
- **JavaScript**: 65 ADRs (1 repository)
- **Scala**: 29 ADRs (1 repository)
- **C#**: 6 ADRs (1 repository)

## Empirical Full-Corpus Harvest Breakdown (`adr-model harvest-all`)

Harvesting all **1,049** pinned manifest entries produced **1,027** verified substantive ADR documents (excluding 20 short/template stubs and 2 transient HTTP errors):

- **Code-Inferable ADRs Kept (`898` / `87.44%`)**:
  - `API_OR_DATA_CONTRACT`: **511** ADRs
  - `LIBRARY_OR_LANGUAGE_RULE`: **233** ADRs
  - `STRUCTURAL_BOUNDARY`: **154** ADRs
- **Non-Code ADRs Filtered (`129` / `12.56%`)**:
  - `PROCESS_OR_EXTERNAL_OPS`: **111** ADRs
  - `DOCUMENTATION_OR_GOVERNANCE`: **18** ADRs
- **Architectural Scope Distribution**:
  - `DOMAIN_SCOPED`: **710** ADRs (`69.1%`)
  - `LAYER_SCOPED`: **208** ADRs (`20.3%`)
  - `GLOBAL_INVARIANT`: **109** ADRs (`10.6%` — must bypass hard TrailTracker domain pruning)

## Additional Discovery Sources

1. **Multi-Repository Research Index**: `software-competence-center-hagenberg/ADR-Study-Dataset` (IEEE Access, DOI `10.1109/ACCESS.2023.3287654`) indexes 921 public repositories; roughly 50% contain only 1 to 5 ADRs.
2. **Standalone Ecosystem ADR Logs**: `opendatahub-io/architecture-decision-records` (26 ADRs) and `redhat-developer/rhdh-adr` (12 ADRs) assist ADR polarity parser testing.
3. **Pretraining Expansion**: Linked RFC-to-PR datasets (`rust-lang/rfcs`, `kubernetes/enhancements` KEPs, and HuggingFace `fernandofa42/architecture-decisions-pt-en`) support optional Stage-1 pretraining.
