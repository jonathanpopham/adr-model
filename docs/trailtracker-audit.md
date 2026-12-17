# TrailTracker Self-Audit and Gap Analysis for `adr-model`

## Audit Scope and Baseline Health

Audited `jonathanpopham/trailtracker` (`v0.1.1`, commit `07a63af4565ee3be443cdfe6731852fa21c266e7`) by compiling the release binary and executing `trailtracker` against the `trailtracker` repository.

- **Graph Scale (`stats --json`)**: 405 files, 220,165 lines, 7,881,858 bytes, 15,080 nodes, and 81,064 edges.
- **Parser Integrity (`doctor --json`)**: 405 of 405 files reconstructed losslessly with 0 parse failures, 0 error bytes, and content-addressed run ID `rbcea0e423feeb9b5`.
- **Verbalization (`verbalize`)**: `ADR-0008` emits bounded 160-character closed-vocabulary sentences suited for dense encoder inputs.

---

## Seven Empirical Gaps Discovered During Self-Analysis

### 1. Heuristic `global_method` Collisions Hijack Hotspots and Fabricate Layer Violations
- **Observed Output**:
  - `stats --json` reports `23,787` resolved calls, `12,342` ambiguous calls, and `21,073` external calls. However, `15,461` of the `23,787` resolved calls (`65.0%`) resolve via `global_method` short-name matching.
  - `explain "to_string" --json` routes `1,828` inbound calls (`blast_radius = 5,426` nodes, `36.0%` of the graph) to `demos/redundant-clone/fixture/config.rs:34`, ranking a demo fixture `F1` (#1 hotspot).
  - `violations --json` reports `45` layer violations. Exactly `37` of `45` (`82.2%`) are false positives from `.lines()`, `fs::write()`, and `Path::file_name()` matching `glossary.rs`, `brief_projects.rs`, and `brief.rs`.
- **Missing Capability**: Add a standard-library method denylist to `global_method`. Expose edge-resolution confidence tiers on `DEPENDS_ON` edges and `violations` findings.

### 2. Fixture, Demo, and Benchmark Trees Contaminate the Production Graph
- **Observed Output**:
  - `brief` reports `28` `salesforce-metadata` files and Salesforce flows (`DeepIntake`, `BatchReview`, `Create_Booking`) as top workflows because `eval/corpus/` and `benchmarks/fixtures/` enter the primary graph.
  - `arch-init` classifies `eval` and `benchmarks` as `"kind": "business"` domains and merges `tests/`, `demos/`, `docs-site/`, `src/verbalize/`, `src/core/`, and `src/pipeline/` into `"Shared/Platform"`.
  - `deadcode --json` reports `benchmarks/fixtures/coral/flows/Create_Booking.flow-meta.xml` elements as top `"dead-high"` findings.
- **Missing Capability**: Partition files by corpus role (`production`, `test`, `fixture`, `benchmark`, `demo`). Add `--scope production` so fixture trees never pollute domains or resolve production calls.

### 3. Asymmetric Domain Clustering Across 58 Homogeneous Language Front Ends
- **Observed Output**:
  - `src/lang/` contains 58 uniform peer language directories (`lexer.rs`, `parser.rs`, `lower.rs`, `mod.rs`).
  - `extract domains` splits the 58 peers unevenly: 20 merge into `parse` (`D1`), 18 into `lang` (`D2`), and 7 become standalone business domains (`D6`–`D12`).
- **Missing Capability**: Apply a directory-symmetry prior during structural clustering so homogeneous sibling plugin modules remain peer subdomains under one parent `lang` domain.

### 4. Fixed Four-Layer Web Archetype Misfits Compiler and Pipeline Repositories
- **Observed Output**:
  - `violations` enforces `Domain < Application < Infrastructure < Presentation`.
  - On `trailtracker`, `src/ir/`, `src/rewrite/`, `src/extract/`, `src/lang/salesforce/`, and `src/verbalize/` map to `Presentation`, flagging `linker.rs -> ontology.rs` as a `Domain -> Presentation` violation.
- **Missing Capability**: Support pipeline/compiler layer topologies (or read custom layer orderings from `.trailtracker-arch.json`) instead of assuming a four-layer web application.

### 5. No Native Commit-Delta Command (`trailtracker diff BASE..HEAD`)
- **Observed Output**:
  - Every CLI command analyzes one static directory tree (`DIR`). Computing the structural impact of a commit requires external orchestration across two checkouts.
- **Missing Capability**: Add `trailtracker diff [DIR] --base REV --head REV --json` with `--incremental` cache to emit touched domains, new edges, violations, and blast radius.

### 6. Markdown and ADR Files Have Zero Graph Representation
- **Observed Output**:
  - `docs/decisions/0001..0008.md` explicitly reference paths and symbols such as `src/verbalize/grammar.rs` and `src/rewrite/cert.rs`, yet Markdown files are excluded from the 405 analyzed files.
- **Missing Capability**: Add a Markdown/ADR front end emitting `DecisionRecord` nodes with `REFERENCES_PATH` and `REFERENCES_SYMBOL` edges to code units.

### 7. Missing Manifest and Safety-Attribute Facts for Invariant ADRs
- **Observed Output**:
  - `ADR-0001` mandates zero external runtime crates in `Cargo.toml` and `#![forbid(unsafe_code)]` across the runtime crate. Neither `Cargo.toml` dependency tables nor Rust `unsafe` / `#![forbid(unsafe_code)]` attributes appear in `stats --json` or `arch-verify` rule types.
- **Missing Capability**: Surface package-manifest dependencies and language safety attributes (`unsafe`, `forbid(unsafe_code)`) as queryable graph properties and `arch-verify` rules.

---

## Immediate Mitigations Implemented in `adr-model`

1. **Exact NDJSON & `stats/v1` Ingestion**: `trailtracker_adapter.py` now parses real `extract domains --json` and `extract layers --json` NDJSON `CONTAINS` / `DEPENDS_ON` records alongside `trailtracker.stats/v1`.
2. **`global_method` Uncertainty Discounting**: `trailtracker_adapter.py` includes `0.5 * global_method` alongside `ambiguous` calls when computing `unresolved_edge_ratio`, preventing heuristic short-name matches from producing overconfident clearances.
3. **Production Path Filtering**: `trailtracker_adapter.py` flags test, fixture, demo, and benchmark paths explicitly so fixture edits do not impersonate core domain changes.
