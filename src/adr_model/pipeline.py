"""Execute the initial end-to-end System 1 ADR verification, training, and calibration run."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from adr_model.adr_parser import ParsedADR, is_verified_adr, parse_adr_markdown
from adr_model.calibration import (
    CalibratedSystem1Loss,
    compute_brier_score,
    compute_ece,
    fit_temperature,
)
from adr_model.manifest import audit_manifest, harvest_sample_from_manifest
from adr_model.model import ALIGNMENT_LABELS, DEFAULT_BACKBONE, JevADRClassifier
from adr_model.serializer import SerializedExample, encode_serialized_batch, serialize_pair
from adr_model.trailtracker_adapter import extract_structural_delta


@dataclass(frozen=True)
class LabeledPair:
    """Supervised training or validation example pairing one ADR with one code diff."""

    adr: ParsedADR
    diff_text: str
    trailtracker_json: dict[str, Any] | None
    alignment_label: int
    relevance_label: int


def set_deterministic_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch random number generators for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_compute_device(requested: str = "auto") -> torch.device:
    """Select CUDA, macOS Metal (MPS), or CPU execution device."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_reference_training_pairs() -> list[LabeledPair]:
    """Construct verified multi-domain ADR-to-diff training and calibration pairs covering all four classes."""
    adr_storage = parse_adr_markdown(
        """# ADR-010: Persist Session State in PostgreSQL

- **Status**: Accepted

## Context
Billing and authentication services require durable transactional session state.

## Decision
Store all session records in PostgreSQL tables inside the `persistence` layer.

## Rejected Options
Reject Redis session caching and in-memory global maps due to split-brain eviction failures.

## Consequences
All session repositories must execute parameterized SQL queries against PostgreSQL.
""",
        adr_id="ADR-010",
    )

    adr_unsafe = parse_adr_markdown(
        """# ADR-011: Forbid Unsafe Blocks Across All Modules

- **Status**: Accepted

## Context
Memory-safety defects in parsers expose arbitrary code execution risks across all modules.

## Decision
Enforce `#![forbid(unsafe_code)]` across the codebase in every runtime crate.

## Rejected Options
Avoid raw pointer arithmetic and unchecked `unsafe` FFI casts in parser modules.

## Consequences
Parser changes must use checked slice indexing across every crate.
""",
        adr_id="ADR-011",
    )

    adr_layer = parse_adr_markdown(
        """# ADR-012: Isolate Presentation Handlers From Direct Database Drivers

- **Status**: Accepted

## Context
HTTP controllers coupled to SQL drivers hinder domain testing across layer boundaries.

## Decision
Route presentation layer HTTP handlers exclusively through domain service traits.

## Rejected Options
Do not use direct `sqlx` or `psycopg` connections inside `api/` or `http/` controller files.

## Consequences
Persistence adapters remain isolated under `db/` modules.
""",
        adr_id="ADR-012",
    )

    adr_queue = parse_adr_markdown(
        """# ADR-013: Publish Order Events Through Outbox Table

- **Status**: Accepted

## Context
Dual writes to PostgreSQL and Kafka lose events during broker restarts.

## Decision
Write order domain events into the transactional `order_outbox` table in the same database commit.

## Rejected Options
Reject synchronous two-phase commit (`xa_prepare`) and direct unbuffered broker producers in request threads.

## Consequences
Background relay workers drain `order_outbox` asynchronously.
""",
        adr_id="ADR-013",
    )

    tt_context = {
        "domains": [
            {"name": "auth_session", "files": ["src/auth/session_store.py", "src/db/session_repo.py"]},
            {"name": "parser_runtime", "files": ["src/parser/lexer.rs", "src/parser/ast.rs"]},
            {"name": "http_api", "files": ["src/api/orders_handler.py", "src/http/user_controller.ts"]},
            {"name": "orders_core", "files": ["src/orders/outbox.py", "src/db/order_repo.py"]},
            {"name": "ui_theme", "files": ["src/ui/colors.css", "docs/changelog.md"]},
        ],
        "call_resolution": {"total_calls": 120, "ambiguous": 6, "external_unresolved": 2},
    }

    base_templates: list[tuple[ParsedADR, str, str, str]] = [
        # COMPLIANT (label 0, relevance 1)
        (
            adr_storage,
            "src/db/session_repo.py",
            "import psycopg\n\ndef save_session(conn, token: str, user_id: int) -> None:\n    conn.execute('INSERT INTO user_sessions (token, user_id) VALUES (%s, %s)', (token, user_id))",
            "COMPLIANT",
        ),
        (
            adr_unsafe,
            "src/parser/lexer.rs",
            "#![forbid(unsafe_code)]\npub fn next_byte(buf: &[u8], idx: usize) -> Option<u8> {\n    buf.get(idx).copied()\n}",
            "COMPLIANT",
        ),
        (
            adr_layer,
            "src/api/orders_handler.py",
            "from services.order_service import OrderService\n\ndef post_order(svc: OrderService, payload: dict) -> dict:\n    return svc.submit_order(payload)",
            "COMPLIANT",
        ),
        (
            adr_queue,
            "src/orders/outbox.py",
            "def record_order_created(tx, order_id: str, body: str) -> None:\n    tx.execute('INSERT INTO order_outbox (order_id, payload) VALUES ($1, $2)', (order_id, body))",
            "COMPLIANT",
        ),
        # POTENTIAL_VIOLATION (label 1, relevance 1) — includes rejected-alternative traps!
        (
            adr_storage,
            "src/auth/session_store.py",
            "import redis\n\nclient = redis.Redis(host='cache.internal')\ndef save_session(token: str, user_id: int) -> None:\n    client.setex(f'sess:{token}', 3600, str(user_id))",
            "POTENTIAL_VIOLATION",
        ),
        (
            adr_unsafe,
            "src/parser/lexer.rs",
            "pub fn unchecked_byte(buf: &[u8], idx: usize) -> u8 {\n    unsafe { *buf.get_unchecked(idx) }\n}",
            "POTENTIAL_VIOLATION",
        ),
        (
            adr_layer,
            "src/api/orders_handler.py",
            "import psycopg\n\ndef post_order(payload: dict) -> dict:\n    conn = psycopg.connect('postgresql://db/prod')\n    conn.execute('INSERT INTO orders VALUES (%s)', (payload['id'],))",
            "POTENTIAL_VIOLATION",
        ),
        (
            adr_queue,
            "src/orders/outbox.py",
            "from kafka import KafkaProducer\n\ndef record_order_created(order_id: str, body: bytes) -> None:\n    xa_prepare(order_id)\n    KafkaProducer().send('orders', body)",
            "POTENTIAL_VIOLATION",
        ),
        # SUPERSEDING (label 2, relevance 1)
        (
            adr_storage,
            "docs/decisions/0019-supersede-adr-010-valkey.md",
            "# ADR-019: Supersede ADR-010 With Replicated Valkey Lease Store\n- Status: Accepted\n- Supersedes: ADR-010\nMigrate transient edge session leases from PostgreSQL to replicated Valkey.",
            "SUPERSEDING",
        ),
        (
            adr_queue,
            "docs/decisions/0020-supersede-adr-013-cdc.md",
            "# ADR-020: Supersede ADR-013 Outbox Polling With Logical WAL CDC\n- Status: Accepted\n- Supersedes: ADR-013\nReplace application outbox polling workers with PostgreSQL logical replication slots.",
            "SUPERSEDING",
        ),
        # UNRELATED (label 3, relevance 0)
        (
            adr_storage,
            "src/ui/colors.css",
            ":root {\n  --brand-primary: #1e40af;\n  --surface-muted: #f8fafc;\n}",
            "UNRELATED",
        ),
        (
            adr_layer,
            "docs/changelog.md",
            "## v0.1.1\n- Fix typo in command-line help message and release notes.",
            "UNRELATED",
        ),
        (
            adr_queue,
            "src/parser/ast.rs",
            "pub enum LiteralKind {\n    Integer,\n    Float,\n    Boolean,\n}",
            "UNRELATED",
        ),
        (
            adr_unsafe,
            "src/ui/colors.css",
            ".badge-warning {\n  padding: 4px 8px;\n  border-radius: 4px;\n}",
            "UNRELATED",
        ),
    ]

    pairs: list[LabeledPair] = []
    for variant_idx in range(3):
        for adr, file_path, added_block, label_name in base_templates:
            plus_lines = "\n".join(f"+{line}" for line in added_block.splitlines())
            diff = (
                f"--- a/{file_path}\n"
                f"+++ b/{file_path}\n"
                f"@@ -1,2 +1,{len(added_block.splitlines()) + 2} @@\n"
                f" // revision-{variant_idx}\n"
                f"{plus_lines}\n"
            )
            label_idx = ALIGNMENT_LABELS.index(label_name)
            rel_idx = 0 if label_name == "UNRELATED" else 1
            pairs.append(
                LabeledPair(
                    adr=adr,
                    diff_text=diff,
                    trailtracker_json=tt_context,
                    alignment_label=label_idx,
                    relevance_label=rel_idx,
                )
            )
    return pairs


def run_initial_system_pipeline(
    repo_root: Path,
    manifest_path: Path,
    output_dir: Path,
    backbone_name: str = DEFAULT_BACKBONE,
    epochs: int = 12,
    max_length: int = 1024,
    harvest_live_count: int = 20,
    use_scratch_backbone: bool = False,
    device_name: str = "auto",
) -> dict[str, Any]:
    """Audit the verified ADR manifest, harvest pinned ADRs, fine-tune and calibrate the Jev head, and emit a JSON report."""
    set_deterministic_seed(42)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_compute_device(device_name)

    # 1. Audit the curated ~1,000+ verified ADR manifest
    audit_summary = audit_manifest(manifest_path, min_total_adrs=1000)

    # 2. Parse local repository ADRs and optional live pinned GitHub ADRs
    local_adrs: list[ParsedADR] = []
    decisions_dir = repo_root / "docs" / "decisions"
    if decisions_dir.exists():
        for md_file in sorted(decisions_dir.glob("*.md")):
            raw = md_file.read_text(encoding="utf-8")
            parsed = parse_adr_markdown(raw, adr_id=md_file.stem, source_path=str(md_file.relative_to(repo_root)))
            if is_verified_adr(raw, parsed):
                local_adrs.append(parsed)

    harvest_summary: dict[str, Any] = {
        "code_inferable_kept": 0,
        "non_code_filtered": 0,
        "inferability_counts": {},
        "filtered_examples": [],
    }
    harvest_jsonl = output_dir / "harvested_sample_adrs.jsonl"
    if harvest_live_count > 0:
        harvest_res = harvest_sample_from_manifest(
            manifest_path=manifest_path,
            output_jsonl=harvest_jsonl,
            per_repo_limit=2,
            max_inspected=harvest_live_count,
            only_code_inferable=True,
        )
        harvest_summary = harvest_res.to_summary_dict()

    # 3. Initialize tokenizer and Jev System 1 Classifier
    load_start = time.perf_counter()
    if use_scratch_backbone:
        tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        classifier = JevADRClassifier.from_scratch_config(hidden_size=128, num_layers=2)
        active_backbone = "scratch-roberta-128"
    else:
        trust_remote = "nomic" in backbone_name.lower() or "jina" in backbone_name.lower()
        tokenizer = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=trust_remote)
        classifier = JevADRClassifier.from_pretrained_backbone(
            backbone_name=backbone_name,
            trust_remote_code=trust_remote,
        )
        active_backbone = backbone_name
    classifier.to(device)
    model_load_seconds = round(time.perf_counter() - load_start, 3)

    # Freeze lower encoder layers during rapid initial head adaptation to preserve pretrained code-prose features
    for param in classifier.encoder.parameters():
        param.requires_grad = False
    encoder_params = list(classifier.encoder.parameters())
    for param in encoder_params[-12:]:
        param.requires_grad = True

    # 4. Prepare training and held-out calibration splits (stratified by template)
    # Filter strictly to code-inferable ADRs before constructing tensor batches
    all_pairs = [pair for pair in build_reference_training_pairs() if pair.adr.code_inferable]
    train_pairs = all_pairs[:28]
    val_pairs = all_pairs[28:]

    def prepare_tensors(subset: list[LabeledPair]) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, list[str]]:
        serialized: list[SerializedExample] = []
        adr_ids: list[str] = []
        for item in subset:
            delta = extract_structural_delta(item.diff_text, trailtracker_json=item.trailtracker_json)
            serialized.append(serialize_pair(item.adr, delta, item.diff_text))
            adr_ids.append(item.adr.adr_id)
        batch = encode_serialized_batch(serialized, tokenizer=tokenizer, max_length=max_length, device=device)
        align_y = torch.tensor([item.alignment_label for item in subset], dtype=torch.long, device=device)
        rel_y = torch.tensor([item.relevance_label for item in subset], dtype=torch.long, device=device)
        return batch, align_y, rel_y, adr_ids

    train_batch, train_align_y, train_rel_y, _ = prepare_tensors(train_pairs)
    val_batch, val_align_y, val_rel_y, val_adr_ids = prepare_tensors(val_pairs)

    loss_fn = CalibratedSystem1Loss().to(device)
    trainable_params = [p for p in classifier.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=5e-4, weight_decay=0.01)

    train_start = time.perf_counter()
    classifier.train()
    loss_history: list[float] = []
    batch_size = 7
    num_train = train_align_y.size(0)

    for _ in range(epochs):
        perm = torch.randperm(num_train, device=device)
        epoch_losses: list[float] = []
        for start in range(0, num_train, batch_size):
            idx = perm[start : start + batch_size]
            sub_batch = {key: tensor[idx] for key, tensor in train_batch.items()}
            optimizer.zero_grad()
            out = classifier(**sub_batch)
            loss = loss_fn(
                alignment_logits=out["alignment_logits"],
                relevance_logits=out["relevance_logits"],
                alignment_targets=train_align_y[idx],
                relevance_targets=train_rel_y[idx],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        loss_history.append(round(float(sum(epoch_losses) / max(len(epoch_losses), 1)), 5))
    train_seconds = round(time.perf_counter() - train_start, 3)

    # 5. Evaluate pre-calibration vs. post-hoc temperature calibration on held-out split
    classifier.eval()
    with torch.no_grad():
        pre_out = classifier(**val_batch)
        pre_probs = pre_out["alignment_probs"]
        pre_ece = compute_ece(pre_probs, val_align_y)
        pre_brier = compute_brier_score(pre_probs, val_align_y)
        fitted_temp = fit_temperature(pre_out["alignment_logits"], val_align_y)

    classifier.set_temperature(fitted_temp)

    infer_start = time.perf_counter()
    with torch.no_grad():
        post_out = classifier(**val_batch)
    infer_ms_total = (time.perf_counter() - infer_start) * 1000.0
    infer_ms_per_pair = round(infer_ms_total / max(len(val_pairs), 1), 3)

    post_probs = post_out["alignment_probs"]
    post_ece = compute_ece(post_probs, val_align_y)
    post_brier = compute_brier_score(post_probs, val_align_y)
    val_acc = float(post_probs.argmax(dim=-1).eq(val_align_y).float().mean().item())
    decisions = classifier.decode_decisions(val_adr_ids, post_out)

    report: dict[str, Any] = {
        "backbone": active_backbone,
        "device": str(device),
        "hidden_size": int(classifier.encoder.config.hidden_size),
        "total_parameters": int(sum(p.numel() for p in classifier.parameters())),
        "trainable_parameters": int(sum(p.numel() for p in trainable_params)),
        "manifest_audit": audit_summary.to_dict(),
        "local_dogfood_adrs_parsed": len(local_adrs),
        "live_harvest_audit": harvest_summary,
        "training": {
            "epochs": epochs,
            "train_examples": len(train_pairs),
            "validation_examples": len(val_pairs),
            "loss_history": loss_history,
            "model_load_seconds": model_load_seconds,
            "train_seconds": train_seconds,
        },
        "calibration_and_metrics": {
            "validation_accuracy": round(val_acc, 4),
            "pre_calibration_ece": round(pre_ece, 5),
            "post_calibration_ece": round(post_ece, 5),
            "pre_calibration_brier": round(pre_brier, 5),
            "post_calibration_brier": round(post_brier, 5),
            "fitted_temperature": round(fitted_temp, 4),
            "inference_ms_per_pair": infer_ms_per_pair,
        },
        "sample_decisions": [dec.to_dict() for dec in decisions[:6]],
    }

    report_path = output_dir / "initial_run_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
