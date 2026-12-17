"""Verification tests for the System 1 ADR parser, TrailTracker adapter, Jev head, calibration, and manifest."""

from __future__ import annotations

from pathlib import Path

import torch

from adr_model.adr_parser import is_verified_adr, parse_adr_markdown
from adr_model.calibration import (
    CalibratedSystem1Loss,
    compute_brier_score,
    compute_ece,
    fit_temperature,
)
from adr_model.manifest import audit_manifest
from adr_model.model import ALIGNMENT_LABELS, JevADRClassifier
from adr_model.serializer import serialize_pair
from adr_model.trailtracker_adapter import (
    extract_structural_delta,
    parse_ndjson_domains,
    parse_ndjson_layers,
    parse_stats_uncertainty,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_verified_manifest_exceeds_1000_adrs() -> None:
    """Verify the curated manifest contains over 1,000 verified ADRs with pinned SHAs and zero templates."""
    manifest_path = REPO_ROOT / "data" / "verified_adr_manifest.json"
    summary = audit_manifest(manifest_path, min_total_adrs=1000)
    assert summary.repository_count == 20
    assert summary.total_verified_adrs >= 1000
    assert summary.all_shas_pinned is True
    assert summary.zero_forbidden_files is True
    assert "Rust" in summary.language_counts
    assert "TypeScript" in summary.language_counts
    assert "Go" in summary.language_counts


def test_adr_parser_separates_decision_from_rejected_options() -> None:
    """Verify parse_adr_markdown isolates rejected options and detects GLOBAL_INVARIANT scope."""
    sample_md = """# ADR 0042: Forbid Unsafe Blocks Across All Modules

- **Status**: Accepted

## Context
Parser crashes affect all services when raw pointers leak across boundaries.

## Decision
Apply `#![forbid(unsafe_code)]` across the codebase in every runtime crate.

## Rejected Options
Reject raw pointer casts and avoid unchecked C FFI wrappers.

## Consequences
All parser loops use checked slice indexing.
"""
    parsed = parse_adr_markdown(sample_md, adr_id="0042")
    assert is_verified_adr(sample_md, parsed) is True
    assert parsed.status == "ACCEPTED"
    assert parsed.scope_class == "GLOBAL_INVARIANT"
    assert parsed.code_inferable is True
    assert parsed.inferability_class == "LIBRARY_OR_LANGUAGE_RULE"
    assert "forbid(unsafe_code)" in parsed.decision_clause
    assert "Reject raw pointer casts" in parsed.rejected_alternatives
    assert "checked slice indexing" in parsed.constraints


def test_code_inferability_filters_meta_and_process_adrs() -> None:
    """Verify classify_code_inferability rejects Nygard meta-ADRs and Scrum process ADRs while keeping code ADRs."""
    nygard_meta_adr = """# 1. Record architecture decisions

Date: 2020-02-12

## Status
Accepted

## Context
We need to record the architectural decisions made on the project.

## Decision
We will use Architecture Decision Records, as described by Michael Nygard.

## Consequences
See Michael Nygard's article for the ADR format and lifecycle.
"""
    parsed_meta = parse_adr_markdown(nygard_meta_adr, adr_id="0001")
    assert is_verified_adr(nygard_meta_adr, parsed_meta) is True
    assert parsed_meta.code_inferable is False
    assert parsed_meta.inferability_class == "DOCUMENTATION_OR_GOVERNANCE"

    process_adr = """# ADR 0009: Adopt Two-Week Scrum Sprints and On-Call Rotation

- **Status**: Accepted

## Context
Incident response and planning cadence varied across engineering squads.

## Decision
Run two-week Scrum sprints with daily standup meetings and weekly PagerDuty on-call handoffs.

## Consequences
Product managers schedule sprint retrospectives every second Friday.
"""
    parsed_process = parse_adr_markdown(process_adr, adr_id="0009")
    assert parsed_process.code_inferable is False
    assert parsed_process.inferability_class == "PROCESS_OR_EXTERNAL_OPS"

    structural_adr = """# ADR 0014: Isolate Controller Layer From Persistence Repositories

- **Status**: Accepted

## Decision
Forbid direct database repository imports inside `src/controllers/` presentation modules; route calls through domain service traits.

## Consequences
Layer boundary checks block cross-layer imports.
"""
    parsed_struct = parse_adr_markdown(structural_adr, adr_id="0014")
    assert parsed_struct.code_inferable is True
    assert parsed_struct.inferability_class == "STRUCTURAL_BOUNDARY"

    contract_adr = """# ADR 0015: Require Idempotency-Key Header on Payment Endpoints

- **Status**: Accepted

## Decision
Every `POST` HTTP endpoint in the billing REST API must validate an `Idempotency-Key` header and persist keys in the PostgreSQL `payment_requests` table schema.
"""
    parsed_contract = parse_adr_markdown(contract_adr, adr_id="0015")
    assert parsed_contract.code_inferable is True
    assert parsed_contract.inferability_class == "API_OR_DATA_CONTRACT"


def test_trailtracker_adapter_extracts_domains_layers_and_events() -> None:
    """Verify extract_structural_delta maps TrailTracker JSON clusters and structural event tokens."""
    diff = """--- a/src/api/session_handler.rs
+++ b/src/api/session_handler.rs
@@ -1,3 +1,6 @@
+use sqlx::PgPool;
+pub fn read_ptr(ptr: *const u8) -> u8 {
+    unsafe { *ptr }
+}
--- a/src/db/session_store.rs
+++ b/src/db/session_store.rs
@@ -1,2 +1,3 @@
+pub struct SessionRecord;
"""
    tt_json = {
        "domains": [
            {"name": "session_http", "files": ["src/api/session_handler.rs"]},
            {"name": "session_storage", "files": ["src/db/session_store.rs"]},
        ],
        "call_resolution": {"total_calls": 100, "ambiguous": 30, "external_unresolved": 0},
    }
    delta = extract_structural_delta(diff, trailtracker_json=tt_json)
    assert delta.touched_domains == ("session_http", "session_storage")
    assert delta.touched_layers == ("persistence", "presentation")
    assert "[CROSS_DOMAIN_CHANGE]" in delta.event_tokens
    assert "[PRESENTATION_TO_PERSISTENCE_SPAN]" in delta.event_tokens
    assert "[ADDED_UNSAFE_TOKEN]" in delta.event_tokens
    assert "[AMBIGUOUS_CALL_COVERAGE]" in delta.event_tokens
    assert abs(delta.unresolved_edge_ratio - 0.30) < 1e-6


def test_real_trailtracker_ndjson_and_global_method_uncertainty() -> None:
    """Verify real TrailTracker NDJSON domain/layer parsing and `global_method` uncertainty discounting."""
    domains_ndjson = "\n".join(
        [
            '{"id":"domain::rewrite","kind":"Module","name":"rewrite","properties":{"confidence":"high"},"record":"node"}',
            '{"from":"domain::rewrite","kind":"CONTAINS","properties":{},"record":"edge","to":"unit::src/rewrite/cert.rs"}',
            '{"from":"domain::rewrite","kind":"DEPENDS_ON","properties":{"count":3},"record":"edge","to":"domain::core"}',
        ]
    )
    layers_ndjson = '{"from":"layer::Domain","kind":"CONTAINS","properties":{},"record":"edge","to":"unit::src/rewrite/cert.rs"}\n'
    unit_dom, dom_conf, dom_deps = parse_ndjson_domains(domains_ndjson)
    unit_lay = parse_ndjson_layers(layers_ndjson)
    assert unit_dom["src/rewrite/cert.rs"] == "rewrite"
    assert dom_conf["rewrite"] == "high"
    assert dom_deps["rewrite"] == ("core",)
    assert unit_lay["src/rewrite/cert.rs"] == "domain"

    stats_v1 = {
        "schema": "trailtracker.stats/v1",
        "calls": {
            "resolved": 23787,
            "ambiguous": 12342,
            "external": 21073,
            "by_resolution": {"global_method": 15461, "local": 6002},
        },
    }
    unresolved_ratio, gm_ratio = parse_stats_uncertainty(stats_v1)
    assert unresolved_ratio > 0.50
    assert abs(gm_ratio - (15461.0 / 23787.0)) < 1e-3


def test_serializer_preserves_exact_character_spans() -> None:
    """Verify serialize_pair records accurate character offsets for decision, rejected, TrailTracker, and diff spans."""
    adr = parse_adr_markdown(
        "# ADR-1: Use SQLite\n- Status: Accepted\n## Decision\nStore local index in SQLite.\n## Rejected Options\nReject external Redis.\n## Consequences\nSingle file DB.",
        adr_id="ADR-1",
    )
    diff = "--- a/src/db/index.py\n+++ b/src/db/index.py\n@@ -1 +1,2 @@\n+import sqlite3\n"
    delta = extract_structural_delta(diff)
    ex = serialize_pair(adr, delta, diff)

    assert ex.text[ex.decision_range[0] : ex.decision_range[1]].startswith("[DECISION]")
    assert ex.rejected_range is not None
    assert ex.text[ex.rejected_range[0] : ex.rejected_range[1]].startswith("[REJECTED]")
    assert ex.text[ex.structural_range[0] : ex.structural_range[1]].startswith("[TRAILTRACKER]")
    assert "[ADD] import sqlite3" in ex.text[ex.diff_range[0] : ex.diff_range[1]]


def test_jev_classifier_forward_and_temperature_calibration() -> None:
    """Verify JevADRClassifier emits normalized probabilities and post-hoc temperature scaling reduces NLL/Brier."""
    torch.manual_seed(7)
    model = JevADRClassifier.from_scratch_config(hidden_size=64, num_layers=2)
    batch_size, seq_len = 6, 32
    batch = {
        "input_ids": torch.randint(1, 500, (batch_size, seq_len)),
        "attention_mask": torch.ones((batch_size, seq_len), dtype=torch.long),
        "decision_mask": torch.cat([torch.ones(batch_size, 8), torch.zeros(batch_size, 24)], dim=1),
        "rejected_mask": torch.cat([torch.zeros(batch_size, 8), torch.ones(batch_size, 8), torch.zeros(batch_size, 16)], dim=1),
        "structural_mask": torch.cat([torch.zeros(batch_size, 16), torch.ones(batch_size, 8), torch.zeros(batch_size, 8)], dim=1),
        "diff_mask": torch.cat([torch.zeros(batch_size, 24), torch.ones(batch_size, 8)], dim=1),
        "unresolved_ratio": torch.full((batch_size,), 0.1),
    }

    outputs = model(**batch)
    probs = outputs["alignment_probs"]
    assert probs.shape == (batch_size, len(ALIGNMENT_LABELS))
    assert torch.allclose(probs.sum(dim=-1), torch.ones(batch_size), atol=1e-5)
    assert ((outputs["relevance_prob"] >= 0.0) & (outputs["relevance_prob"] <= 1.0)).all()
    assert ((outputs["escalation_score"] >= 0.0) & (outputs["escalation_score"] <= 1.0)).all()

    loss_fn = CalibratedSystem1Loss()
    targets = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    rel_targets = torch.tensor([1, 1, 1, 0, 1, 1], dtype=torch.long)
    loss = loss_fn(outputs["alignment_logits"], outputs["relevance_logits"], targets, rel_targets)
    assert loss.item() > 0.0

    # Construct overconfident miscalibrated logits and verify temperature scaling improves Brier score
    overconfident_logits = torch.tensor(
        [[6.0, -2.0, -2.0, -2.0], [-2.0, 6.0, -2.0, -2.0], [5.0, -1.0, -1.0, -1.0], [5.0, -1.0, -1.0, -1.0]]
    )
    true_labels = torch.tensor([0, 1, 1, 2], dtype=torch.long)
    raw_probs = torch.softmax(overconfident_logits, dim=-1)
    before_brier = compute_brier_score(raw_probs, true_labels)
    before_ece = compute_ece(raw_probs, true_labels)

    temp = fit_temperature(overconfident_logits, true_labels)
    assert temp > 1.0
    cal_probs = torch.softmax(overconfident_logits / temp, dim=-1)
    after_brier = compute_brier_score(cal_probs, true_labels)
    after_ece = compute_ece(cal_probs, true_labels)
    assert after_brier < before_brier
    assert after_ece <= before_ece
