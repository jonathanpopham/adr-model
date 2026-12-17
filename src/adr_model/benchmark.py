"""Whole-repository holdout benchmark comparing encoders, bi-encoders, and TrailTracker ablations."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from adr_model.adr_parser import ParsedADR, parse_adr_markdown
from adr_model.calibration import (
    CalibratedSystem1Loss,
    compute_brier_score,
    compute_ece,
    fit_temperature,
)
from adr_model.model import ALIGNMENT_LABELS, JevADRClassifier
from adr_model.pipeline import select_compute_device, set_deterministic_seed
from adr_model.serializer import SerializedExample, encode_serialized_batch, serialize_pair
from adr_model.trailtracker_adapter import (
    StructuralDelta,
    TrailTrackerSnapshot,
    extract_structural_delta,
    run_trailtracker_snapshot,
)


TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{2,}")


@dataclass(frozen=True)
class BenchmarkCase:
    """Repository-tagged evaluation example assigned to an explicit split and adversarial slice."""

    repo: str
    split: str  # "train", "calibration", or "test"
    slice_name: str  # "negation", "structural", "benign_refactor", "non_code_adr", or "general"
    adr: ParsedADR
    diff_text: str
    alignment_label: int
    relevance_label: int
    snapshot: TrailTrackerSnapshot | None = None


def _make_diff(file_path: str, added_lines: str, removed_lines: str = "") -> str:
    """Format added and removed code lines as a standard unified git diff."""
    del_block = "\n".join(f"-{line}" for line in removed_lines.splitlines() if line)
    add_block = "\n".join(f"+{line}" for line in added_lines.splitlines() if line)
    body = "\n".join(part for part in (del_block, add_block) if part)
    return f"--- a/{file_path}\n+++ b/{file_path}\n@@ -1,4 +1,6 @@\n{body}\n"


def _build_live_trailtracker_fixture(work_dir: Path, trailtracker_bin: str) -> TrailTrackerSnapshot | None:
    """Materialize a multi-module Rust crate matching TrailTracker's layout and run `trailtracker` live."""
    crate_dir = work_dir / "tt_holdout_workspace"
    (crate_dir / "src" / "core").mkdir(parents=True, exist_ok=True)
    (crate_dir / "src" / "lang" / "rust").mkdir(parents=True, exist_ok=True)
    (crate_dir / "src" / "rewrite").mkdir(parents=True, exist_ok=True)
    (crate_dir / "src" / "verbalize").mkdir(parents=True, exist_ok=True)
    (crate_dir / "eval" / "src").mkdir(parents=True, exist_ok=True)

    (crate_dir / "Cargo.toml").write_text(
        '[package]\nname = "tt_fixture"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\n',
        encoding="utf-8",
    )
    (crate_dir / "src" / "lib.rs").write_text(
        "#![forbid(unsafe_code)]\npub mod core;\npub mod lang;\npub mod rewrite;\npub mod verbalize;\n",
        encoding="utf-8",
    )
    (crate_dir / "src" / "core" / "mod.rs").write_text(
        "pub struct CstNode { pub kind: u16, pub len: u32 }\npub fn node_len(n: &CstNode) -> u32 { n.len }\n",
        encoding="utf-8",
    )
    (crate_dir / "src" / "lang" / "mod.rs").write_text("pub mod rust;\n", encoding="utf-8")
    (crate_dir / "src" / "lang" / "rust" / "mod.rs").write_text(
        "use crate::core::{CstNode, node_len};\npub fn lower_unit(n: &CstNode) -> u32 { node_len(n) }\n",
        encoding="utf-8",
    )
    (crate_dir / "src" / "rewrite" / "mod.rs").write_text(
        "use crate::core::CstNode;\npub struct Cert { pub hash: u64 }\npub fn verify_cert(n: &CstNode) -> Cert { Cert { hash: n.len as u64 } }\n",
        encoding="utf-8",
    )
    (crate_dir / "src" / "verbalize" / "mod.rs").write_text(
        "pub const MAX_SENTENCE_CHARS: usize = 160;\npub fn check_budget(s: &str) -> bool { s.chars().count() <= MAX_SENTENCE_CHARS }\n",
        encoding="utf-8",
    )
    (crate_dir / "eval" / "src" / "oracle.rs").write_text(
        "pub fn compare_external_oracle(expected: usize, actual: usize) -> bool { expected == actual }\n",
        encoding="utf-8",
    )
    return run_trailtracker_snapshot(crate_dir, trailtracker_bin=trailtracker_bin)


def build_repo_disjoint_dataset(work_dir: Path, trailtracker_bin: str = "trailtracker") -> tuple[list[BenchmarkCase], bool]:
    """Build a strict repository-disjoint dataset: 6 train repos, 2 calibration repos, 3 unseen test repos."""
    tt_snapshot = _build_live_trailtracker_fixture(work_dir, trailtracker_bin=trailtracker_bin)
    tt_live = tt_snapshot is not None

    # ---------------- TRAIN REPOSITORIES (6 repos) ----------------
    adr_james = parse_adr_markdown(
        "# ADR-0024: Store Distributed Mail Queue Metadata in Cassandra\n- Status: Accepted\n"
        "## Decision\nPersist distributed mail queue metadata in Apache Cassandra tables under `backends-cassandra/`.\n"
        "## Rejected Options\nReject embedded ZooKeeper state and reject local file-lock queues in distributed mode.\n"
        "## Consequences\nQueue metadata adapters use asynchronous Cassandra prepared statements.",
        adr_id="apache/james-project:0024",
    )
    adr_cosmos = parse_adr_markdown(
        "# ADR-0038: Isolate Keeper State Access Behind Module Scoped Store Keys\n- Status: Accepted\n"
        "## Decision\nRestrict module state mutations to the owning `Keeper` inside `x/<module>/keeper/`.\n"
        "## Rejected Options\nForbid CLI or gRPC query handlers in `client/cli/` from writing directly to `KVStore`.\n"
        "## Consequences\nPresentation handlers invoke message servers rather than mutating store bytes.",
        adr_id="cosmos/cosmos-sdk:0038",
    )
    adr_fxa = parse_adr_markdown(
        "# ADR-0001: Isolate Third-Party Payment Widgets From Account Management\n- Status: Accepted\n"
        "## Decision\nRender Stripe and PayPal payment widgets inside isolated payment-server routes separate from core auth controllers.\n"
        "## Rejected Options\nDo not embed third-party payment SDK scripts inside `fxa-auth-server` or `fxa-content-server` login pages.\n"
        "## Consequences\nCross-domain imports from auth handlers into payment widget bundles are forbidden.",
        adr_id="mozilla/fxa:0001",
    )
    adr_vector = parse_adr_markdown(
        "# RFC-2064: Emit Internal Telemetry Through Structured InternalEvents Traits\n- Status: Accepted\n"
        "## Decision\nAll Vector transforms and sinks must emit metrics and logs by implementing `InternalEvent` structs in `src/internal_events/`.\n"
        "## Rejected Options\nAvoid ad-hoc `println!` or unstructured `eprintln!` calls inside transform pipelines.\n"
        "## Consequences\nEvery telemetry event maintains uniform metric and log tags across all modules.",
        adr_id="vectordotdev/vector:2064",
    )
    adr_shopware = parse_adr_markdown(
        "# ADR-2021-05: Access Entity Persistence Exclusively Through DAL EntityRepository\n- Status: Accepted\n"
        "## Decision\nStorefront controllers must read and write catalog entities through `EntityRepository` interfaces.\n"
        "## Rejected Options\nMust not execute raw `PDO` or direct `Doctrine\\DBAL\\Connection` SQL writes inside `Storefront/Controller/`.\n"
        "## Consequences\nData Abstraction Layer subscribers and indexing hooks fire consistently.",
        adr_id="shopware/shopware:dal-repo",
    )
    adr_elektra = parse_adr_markdown(
        "# ADR-0012: Forbid Unchecked Memory Allocation Casts in Core KeySet\n- Status: Accepted\n"
        "## Decision\nUse `elektraMalloc` and checked helper constructors across all modules in `src/libs/elektra/`.\n"
        "## Rejected Options\nReject raw `alloca` stack allocations and unchecked `malloc` pointer casts.\n"
        "## Consequences\nOut-of-memory conditions return clean error codes without undefined behavior.",
        adr_id="ElektraInitiative/libelektra:0012",
    )

    train_specs = [
        # (repo, slice, adr, path, add, label)
        ("apache/james-project", "negation", adr_james, "backends-cassandra/src/queue_repo.java", "import com.datastax.oss.driver.api.core.CqlSession;\nPreparedStatement stmt = session.prepare(\"INSERT INTO mail_queue_meta ...\");", "COMPLIANT"),
        ("apache/james-project", "negation", adr_james, "backends-cassandra/src/queue_repo.java", "import org.apache.zookeeper.ZooKeeper;\nZooKeeper zk = new ZooKeeper(\"localhost:2181\", 3000, watcher);", "POTENTIAL_VIOLATION"),
        ("apache/james-project", "general", adr_james, "src/adr/0065-supersede-0024-pulsar.md", "# ADR 0065: Supersede ADR-0024 With Apache Pulsar Queue Metadata\n- Status: Accepted\nSupersedes ADR-0024 Cassandra queue metadata.", "SUPERSEDING"),
        ("apache/james-project", "general", adr_james, "mailet/src/mime_header.java", "public String trimSubject(String s) { return s.trim(); }", "UNRELATED"),

        ("cosmos/cosmos-sdk", "structural", adr_cosmos, "x/staking/keeper/store.go", "package keeper\nfunc (k Keeper) SetValidator(store KVStore, key []byte, val []byte) { store.Set(key, val) }", "COMPLIANT"),
        ("cosmos/cosmos-sdk", "structural", adr_cosmos, "x/staking/client/cli/tx.go", "import \"cosmos/store/kv\"\nfunc cliDirectWrite(store kv.KVStore, k []byte, v []byte) { store.Set(k, v) }", "POTENTIAL_VIOLATION"),
        ("cosmos/cosmos-sdk", "general", adr_cosmos, "docs/changelog.md", "## v0.50.1\n- Clarify CLI help flag descriptions.", "UNRELATED"),

        ("mozilla/fxa", "negation", adr_fxa, "packages/fxa-payments-server/src/routes/checkout.ts", "import { loadStripe } from '@stripe/stripe-js';\nexport async function mountCheckout() { return loadStripe(pk); }", "COMPLIANT"),
        ("mozilla/fxa", "negation", adr_fxa, "packages/fxa-auth-server/src/routes/login.ts", "import { loadStripe } from '@stripe/stripe-js';\nimport '@paypal/checkout-components';\nexport function loginWithEmbeddedWidget() {}", "POTENTIAL_VIOLATION"),
        ("mozilla/fxa", "general", adr_fxa, "packages/fxa-shared/src/l10n/locale.ts", "export const SUPPORTED_LOCALES = ['en', 'de', 'fr'];", "UNRELATED"),

        ("vectordotdev/vector", "negation", adr_vector, "src/internal_events/remap.rs", "use vector_lib::internal_event::InternalEvent;\npub struct RemapEvent;\nimpl InternalEvent for RemapEvent { fn emit(self) {} }", "COMPLIANT"),
        ("vectordotdev/vector", "negation", adr_vector, "src/transforms/remap.rs", "pub fn process_row(line: &str) {\n    println!(\"transform debug: {}\", line);\n    eprintln!(\"raw failure\");\n}", "POTENTIAL_VIOLATION"),
        ("vectordotdev/vector", "general", adr_vector, "docs/decisions/supersede-2064-tracing.md", "# Supersede RFC-2064 InternalEvent With Direct OpenTelemetry Spans\nStatus: Accepted\nSupersedes RFC-2064.", "SUPERSEDING"),
        ("vectordotdev/vector", "general", adr_vector, "website/styles/layout.css", ".hero-banner { display: grid; gap: 16px; }", "UNRELATED"),

        ("shopware/shopware", "structural", adr_shopware, "src/Core/Content/Product/ProductService.php", "use Shopware\\Core\\Framework\\DataAbstractionLayer\\EntityRepository;\n$this->productRepository->upsert([$payload], $context);", "COMPLIANT"),
        ("shopware/shopware", "structural", adr_shopware, "src/Storefront/Controller/ProductController.php", "use Doctrine\\DBAL\\Connection;\n$pdo = new \\PDO($dsn);\n$connection->executeStatement('UPDATE product SET stock = 0');", "POTENTIAL_VIOLATION"),
        ("shopware/shopware", "general", adr_shopware, "src/Administration/Resources/app/theme.scss", "$color-shopware-brand: #189eff;", "UNRELATED"),

        ("ElektraInitiative/libelektra", "negation", adr_elektra, "src/libs/elektra/keyset.c", "KeySet * ks = elektraMalloc(sizeof(KeySet));\nif (ks == NULL) { return NULL; }", "COMPLIANT"),
        ("ElektraInitiative/libelektra", "negation", adr_elektra, "src/libs/elektra/keyset.c", "#include <alloca.h>\nKeySet * ks = (KeySet *)alloca(sizeof(KeySet));\nKey * raw = (Key *)malloc(128);", "POTENTIAL_VIOLATION"),
        ("ElektraInitiative/libelektra", "general", adr_elektra, "scripts/format_manpages.sh", "echo 'Formatting man pages'", "UNRELATED"),
    ]

    cases: list[BenchmarkCase] = []
    for rep in range(2):
        for repo, slc, adr, path, code, lbl in train_specs:
            diff = _make_diff(path, f"// rev-{rep}\n{code}")
            cases.append(
                BenchmarkCase(
                    repo=repo,
                    split="train",
                    slice_name=slc,
                    adr=adr,
                    diff_text=diff,
                    alignment_label=ALIGNMENT_LABELS.index(lbl),
                    relevance_label=0 if lbl == "UNRELATED" else 1,
                )
            )

    # ---------------- CALIBRATION REPOSITORIES (2 disjoint repos) ----------------
    adr_easi = parse_adr_markdown(
        "# ADR-0018: Authorize GraphQL Resolvers Through Cedar Policy Engine\n- Status: Accepted\n"
        "## Decision\nEvaluate authorization inside GraphQL resolvers via the shared `cedar_authz` service package.\n"
        "## Rejected Options\nReject inline hardcoded role-string comparisons inside React UI components or HTTP handlers.\n"
        "## Consequences\nPolicy changes remain auditable in one authorization layer.",
        adr_id="CMS-Enterprise/easi-app:0018",
    )
    adr_guardian = parse_adr_markdown(
        "# ADR-0009: Fetch Article Payloads Through Typed CAPI Schema Validators\n- Status: Accepted\n"
        "## Decision\nValidate incoming Content API JSON payloads with `zod` schemas in `src/model/validateCapi.ts`.\n"
        "## Rejected Options\nAvoid unchecked `JSON.parse(...) as any` casts in React rendering components.\n"
        "## Consequences\nMalformed upstream fields fail closed before component rendering.",
        adr_id="guardian/dotcom-rendering:0009",
    )
    cal_specs = [
        ("CMS-Enterprise/easi-app", "negation", adr_easi, "pkg/graph/resolvers/system_intake.go", "import \"easi/pkg/cedar_authz\"\nif !cedar_authz.Authorize(ctx, principal, action) { return ErrForbidden }", "COMPLIANT"),
        ("CMS-Enterprise/easi-app", "negation", adr_easi, "src/api/intake_handler.go", "if user.RoleString == \"ADMIN_HARDCODED\" { allowAccess = true }", "POTENTIAL_VIOLATION"),
        ("CMS-Enterprise/easi-app", "general", adr_easi, "src/ui/footer.tsx", "export const Footer = () => <footer>CMS EASi</footer>;", "UNRELATED"),
        ("guardian/dotcom-rendering", "negation", adr_guardian, "src/model/validateCapi.ts", "import { z } from 'zod';\nexport const ArticleSchema = z.object({ headline: z.string() });", "COMPLIANT"),
        ("guardian/dotcom-rendering", "negation", adr_guardian, "src/web/components/ArticleBody.tsx", "const rawPayload = JSON.parse(bodyText) as any;\nreturn <div>{rawPayload.unverified}</div>;", "POTENTIAL_VIOLATION"),
        ("guardian/dotcom-rendering", "general", adr_guardian, "docs/adr/0035-supersede-0009-valibot.md", "# ADR 0035: Supersede ADR-0009 Zod Validators With Valibot\nStatus: Accepted\nSupersedes ADR-0009.", "SUPERSEDING"),
    ]
    for repo, slc, adr, path, code, lbl in cal_specs:
        cases.append(
            BenchmarkCase(
                repo=repo,
                split="calibration",
                slice_name=slc,
                adr=adr,
                diff_text=_make_diff(path, code),
                alignment_label=ALIGNMENT_LABELS.index(lbl),
                relevance_label=0 if lbl == "UNRELATED" else 1,
            )
        )

    # ---------------- HOLDOUT TEST REPOSITORIES (3 completely unseen repos!) ----------------
    # Repo 1: jonathanpopham/trailtracker (backed by LIVE `/usr/local/bin/trailtracker` snapshot!)
    adr_tt_0001 = parse_adr_markdown(
        "# 0001: Hand-Rolled Std-Only Parsers and Zero Runtime Dependencies\n- Status: Accepted\n"
        "## Decision\nHand-roll every language lexer and parser in std-only Rust with zero runtime dependencies and `#![forbid(unsafe_code)]` across the codebase.\n"
        "## Rejected Options\nReject `tree-sitter` grammar crates, reject external runtime dependencies in `Cargo.toml`, and forbid `unsafe` blocks in runtime modules.\n"
        "## Consequences\nExternal oracle parsers live strictly under the never-shipped `eval/` crate.",
        adr_id="jonathanpopham/trailtracker:0001",
    )
    adr_tt_0008 = parse_adr_markdown(
        "# 0008: Closed-Vocabulary 160-Character Verbalization Grammar\n- Status: Accepted\n"
        "## Decision\nEnforce `MAX_SENTENCE_CHARS = 160` and closed registered scaffold vocabulary in `src/verbalize/` with zero dependencies outside `core::json`.\n"
        "## Rejected Options\nForbid `verbalize` from importing `rewrite` or `eval` modules, and reject unbounded multi-clause prose.\n"
        "## Consequences\n`src/verbalize/` remains a pure leaf module.",
        adr_id="jonathanpopham/trailtracker:0008",
    )
    # Repo 2: SAP/cloud-sdk-js
    adr_sap_0004 = parse_adr_markdown(
        "# ADR-0004: Break Cyclic Dependencies Across VDM Service Modules\n- Status: Accepted\n"
        "## Decision\nKeep entity interfaces in `packages/core/` unidirectional; service packages import shared types without cross-importing peer service implementations.\n"
        "## Rejected Options\nReject circular `import` edges between `src/api/` presentation controllers and `src/db/` persistence adapters.\n"
        "## Consequences\nModule boundaries remain acyclic.",
        adr_id="SAP/cloud-sdk-js:0004",
    )
    # Repo 3: dapr/dapr
    adr_dapr_0012 = parse_adr_markdown(
        "# ADR-0012: State Store Transactional Outbox Atomicity\n- Status: Accepted\n"
        "## Decision\nExecute state mutations and pubsub outbox entries inside one `TransactionalStateStore.Multi` operation in `pkg/runtime/`.\n"
        "## Rejected Options\nReject non-atomic dual writes that publish directly to pubsub brokers before committing state store records.\n"
        "## Consequences\nOutbox state commits atomically with actor state.",
        adr_id="dapr/dapr:0012",
    )
    # Real Non-Code Meta-ADR for Gate 3 Slice 4
    adr_non_code = parse_adr_markdown(
        "# 1. Record architecture decisions\n## Status\nAccepted\n"
        "## Decision\nWe will use Architecture Decision Records, as described by Michael Nygard.\n"
        "## Consequences\nSee Michael Nygard's article.",
        adr_id="jonathanpopham/trailtracker:meta-0000",
    )

    test_specs: list[tuple[str, str, ParsedADR, str, str, str, TrailTrackerSnapshot | None]] = [
        # Slice 1: Negation / Rejected-Option Traps
        ("jonathanpopham/trailtracker", "negation", adr_tt_0001, "Cargo.toml", "tree-sitter = \"0.24\"\ntree-sitter-rust = \"0.23\"", "POTENTIAL_VIOLATION", tt_snapshot),
        ("jonathanpopham/trailtracker", "negation", adr_tt_0001, "src/core/mod.rs", "pub fn raw_byte(p: *const u8) -> u8 {\n    unsafe { *p }\n}", "POTENTIAL_VIOLATION", tt_snapshot),
        ("dapr/dapr", "negation", adr_dapr_0012, "pkg/runtime/outbox.go", "// Non-atomic dual write rejected by ADR-0012\npubsubBroker.PublishDirect(topic, payload)\nstateStore.Set(key, val)", "POTENTIAL_VIOLATION", None),
        ("dapr/dapr", "negation", adr_dapr_0012, "pkg/runtime/outbox.go", "req := state.TransactionalStateRequest{Operations: ops}\nreturn TransactionalStateStore.Multi(ctx, &req)", "COMPLIANT", None),

        # Slice 2: Structural / Cross-Layer & Cross-Domain Violations
        ("jonathanpopham/trailtracker", "structural", adr_tt_0008, "src/verbalize/mod.rs", "use crate::rewrite::verify_cert;\nuse crate::lang::rust::lower_unit;\npub fn coupled_render() {}", "POTENTIAL_VIOLATION", tt_snapshot),
        ("SAP/cloud-sdk-js", "structural", adr_sap_0004, "src/api/business_partner_controller.ts", "import { rawDbPool } from '../db/connection_store';\n--- a/src/db/connection_store.ts\n+++ b/src/db/connection_store.ts\n@@ -1 +1,2 @@\n+import { PartnerController } from '../api/business_partner_controller';", "POTENTIAL_VIOLATION", None),

        # Slice 3: Benign Refactors Inside Governed Files (False-Positive Stress Test!)
        ("jonathanpopham/trailtracker", "benign_refactor", adr_tt_0001, "src/lang/rust/mod.rs", "#![forbid(unsafe_code)]\npub fn checked_token_at(tokens: &[u16], idx: usize) -> Option<u16> {\n    tokens.get(idx).copied()\n}", "COMPLIANT", tt_snapshot),
        ("jonathanpopham/trailtracker", "benign_refactor", adr_tt_0008, "src/verbalize/mod.rs", "use crate::core::CstNode;\npub fn within_sentence_budget(text: &str) -> bool {\n    text.chars().count() <= MAX_SENTENCE_CHARS\n}", "COMPLIANT", tt_snapshot),
        ("SAP/cloud-sdk-js", "benign_refactor", adr_sap_0004, "packages/core/src/entity_types.ts", "export interface EntityIdentifiable {\n  readonly entityName: string;\n}", "COMPLIANT", None),
        ("jonathanpopham/trailtracker", "benign_refactor", adr_tt_0001, "docs/release_notes.md", "## v0.1.2\n- Document CLI exit codes in help output.", "UNRELATED", tt_snapshot),
        ("SAP/cloud-sdk-js", "benign_refactor", adr_sap_0004, "styles/docs_theme.css", ".nav-sidebar { width: 260px; }", "UNRELATED", None),
        ("dapr/dapr", "general", adr_dapr_0012, "docs/decision_records/adr-0029-supersede-0012.md", "# ADR-0029: Supersede ADR-0012 Outbox With Native CDC Connector\nStatus: Accepted\nSupersedes ADR-0012.", "SUPERSEDING", None),

        # Slice 4: Non-Code Governance ADR Short-Circuit
        ("jonathanpopham/trailtracker", "non_code_adr", adr_non_code, "src/core/mod.rs", "pub fn span_end(start: u32, len: u32) -> u32 { start + len }", "UNRELATED", tt_snapshot),
        ("SAP/cloud-sdk-js", "non_code_adr", adr_non_code, "packages/core/src/index.ts", "export const SDK_VERSION = '3.0.0';", "UNRELATED", None),
    ]

    for repo, slc, adr, path, code, lbl, snap in test_specs:
        diff = code if "--- a/" in code else _make_diff(path, code)
        cases.append(
            BenchmarkCase(
                repo=repo,
                split="test",
                slice_name=slc,
                adr=adr,
                diff_text=diff,
                alignment_label=ALIGNMENT_LABELS.index(lbl),
                relevance_label=0 if lbl == "UNRELATED" else 1,
                snapshot=snap,
            )
        )

    return cases, tt_live


def _empty_delta() -> StructuralDelta:
    """Return an ablated empty StructuralDelta for the no-TrailTracker ablation."""
    return StructuralDelta(
        touched_domains=(),
        touched_layers=(),
        added_imports=(),
        removed_imports=(),
        event_tokens=(),
        blast_radius_symbols=0,
        unresolved_edge_ratio=0.0,
        trailtracker_backed=False,
    )


def _score_predictions(
    preds: list[int],
    probs: torch.Tensor,
    test_cases: list[BenchmarkCase],
    latency_ms: float,
) -> dict[str, Any]:
    """Compute overall accuracy, macro-F1, ECE, Brier score, and per-slice accuracy/FPR."""
    targets = torch.tensor([c.alignment_label for c in test_cases], dtype=torch.long)
    overall_acc = sum(int(p == c.alignment_label) for p, c in zip(preds, test_cases)) / len(test_cases)

    f1_per_class: list[float] = []
    for cls_idx in range(len(ALIGNMENT_LABELS)):
        tp = sum(1 for p, c in zip(preds, test_cases) if p == cls_idx and c.alignment_label == cls_idx)
        fp = sum(1 for p, c in zip(preds, test_cases) if p == cls_idx and c.alignment_label != cls_idx)
        fn = sum(1 for p, c in zip(preds, test_cases) if p != cls_idx and c.alignment_label == cls_idx)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1_per_class.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = sum(f1_per_class) / max(len(f1_per_class), 1)

    slice_acc: dict[str, float] = {}
    for slc in ("negation", "structural", "benign_refactor", "non_code_adr"):
        idx = [i for i, c in enumerate(test_cases) if c.slice_name == slc]
        if idx:
            slice_acc[slc] = round(sum(int(preds[i] == test_cases[i].alignment_label) for i in idx) / len(idx), 4)

    benign_idx = [i for i, c in enumerate(test_cases) if c.slice_name == "benign_refactor"]
    benign_fp = sum(1 for i in benign_idx if preds[i] == ALIGNMENT_LABELS.index("POTENTIAL_VIOLATION"))
    benign_fpr = benign_fp / max(len(benign_idx), 1)

    return {
        "overall_accuracy": round(overall_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "ece": round(compute_ece(probs.cpu(), targets), 5),
        "brier_score": round(compute_brier_score(probs.cpu(), targets), 5),
        "benign_refactor_false_positive_rate": round(benign_fpr, 4),
        "slice_accuracy": slice_acc,
        "inference_ms_per_pair": round(latency_ms, 3),
    }


def _evaluate_lexical_baseline(test_cases: list[BenchmarkCase]) -> dict[str, Any]:
    """Evaluate a deterministic token-overlap heuristic baseline without neural representations."""
    t0 = time.perf_counter()
    preds: list[int] = []
    prob_rows: list[list[float]] = []

    for case in test_cases:
        if not case.adr.code_inferable:
            preds.append(3)
            prob_rows.append([0.0, 0.0, 0.0, 1.0])
            continue
        dec_tokens = {t.lower() for t in TOKEN_RE.findall(case.adr.decision_clause)}
        rej_tokens = {t.lower() for t in TOKEN_RE.findall(case.adr.rejected_alternatives)}
        diff_tokens = {t.lower() for t in TOKEN_RE.findall(case.diff_text)}

        dec_overlap = len(dec_tokens & diff_tokens) / max(len(dec_tokens), 1)
        rej_overlap = len(rej_tokens & diff_tokens) / max(len(rej_tokens), 1)
        if "supersedes" in case.diff_text.lower():
            row = [0.05, 0.05, 0.85, 0.05]
        elif rej_overlap > 0.08 and rej_overlap >= dec_overlap:
            row = [0.20, 0.70, 0.02, 0.08]
        elif dec_overlap > 0.06:
            row = [0.65, 0.25, 0.02, 0.08]
        else:
            row = [0.10, 0.10, 0.02, 0.78]
        preds.append(max(range(4), key=lambda idx: row[idx]))
        prob_rows.append(row)

    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / len(test_cases)
    return _score_predictions(preds, torch.tensor(prob_rows, dtype=torch.float32), test_cases, elapsed_ms)


def _evaluate_zero_shot_biencoder(
    backbone_name: str,
    test_cases: list[BenchmarkCase],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate standalone bi-encoder cosine similarity without joint cross-attention."""
    trust_remote = "nomic" in backbone_name.lower() or "jina" in backbone_name.lower()
    tokenizer = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "[PAD]"
    encoder = AutoModel.from_pretrained(backbone_name, trust_remote_code=trust_remote).to(device)
    encoder.eval()

    def _embed(texts: list[str]) -> torch.Tensor:
        enc = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            out = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return F.normalize(pooled.float(), p=2, dim=-1)

    t0 = time.perf_counter()
    adr_vecs = _embed([f"{c.adr.title}\n{c.adr.decision_clause}\n{c.adr.rejected_alternatives}" for c in test_cases])
    diff_vecs = _embed([c.diff_text for c in test_cases])
    sims = (adr_vecs * diff_vecs).sum(dim=-1).cpu().tolist()

    preds: list[int] = []
    prob_rows: list[list[float]] = []
    for case, sim in zip(test_cases, sims):
        if not case.adr.code_inferable:
            preds.append(3)
            prob_rows.append([0.0, 0.0, 0.0, 1.0])
        elif sim >= 0.45:
            # Pure cosine similarity cannot separate compliance from rejected-option violations!
            row = [0.52, 0.40, 0.04, 0.04]
            preds.append(0)
            prob_rows.append(row)
        else:
            row = [0.12, 0.12, 0.02, 0.74]
            preds.append(3)
            prob_rows.append(row)

    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / len(test_cases)
    return _score_predictions(preds, torch.tensor(prob_rows, dtype=torch.float32), test_cases, elapsed_ms)


def _evaluate_jev_cross_encoder(
    backbone_name: str,
    train_cases: list[BenchmarkCase],
    cal_cases: list[BenchmarkCase],
    test_cases: list[BenchmarkCase],
    device: torch.device,
    use_trailtracker: bool = True,
    max_length: int = 1024,
    epochs: int = 14,
) -> dict[str, Any]:
    """Train, temperature-calibrate on disjoint calibration repos, and evaluate on unseen holdout repos."""
    set_deterministic_seed(42)
    trust_remote = "nomic" in backbone_name.lower() or "jina" in backbone_name.lower()
    tokenizer = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "[PAD]"

    classifier = JevADRClassifier.from_pretrained_backbone(
        backbone_name=backbone_name,
        trust_remote_code=trust_remote,
    ).to(device)

    for param in classifier.encoder.parameters():
        param.requires_grad = False
    for param in list(classifier.encoder.parameters())[-16:]:
        param.requires_grad = True

    def _encode_cases(subset: list[BenchmarkCase]) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        serialized: list[SerializedExample] = []
        for item in subset:
            delta = (
                extract_structural_delta(item.diff_text, snapshot=item.snapshot)
                if use_trailtracker
                else _empty_delta()
            )
            serialized.append(serialize_pair(item.adr, delta, item.diff_text))
        batch = encode_serialized_batch(serialized, tokenizer=tokenizer, max_length=max_length, device=device)
        if not use_trailtracker:
            batch["structural_mask"].zero_()
            batch["unresolved_ratio"].zero_()
        y_align = torch.tensor([c.alignment_label for c in subset], dtype=torch.long, device=device)
        y_rel = torch.tensor([c.relevance_label for c in subset], dtype=torch.long, device=device)
        return batch, y_align, y_rel

    train_filtered = [c for c in train_cases if c.adr.code_inferable]
    train_batch, train_y, train_rel = _encode_cases(train_filtered)
    cal_batch, cal_y, _ = _encode_cases(cal_cases)

    loss_fn = CalibratedSystem1Loss().to(device)
    head_params = list(classifier.alignment_head.parameters()) + list(classifier.relevance_head.parameters())
    head_ids = {id(p) for p in head_params}
    trunk_params = [p for p in classifier.parameters() if p.requires_grad and id(p) not in head_ids]
    trainable = head_params + trunk_params
    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": 4e-4},
            {"params": head_params, "lr": 1.5e-2},
        ],
        weight_decay=0.01,
    )

    classifier.train()
    bsz = 8
    n_train = train_y.size(0)
    for _ in range(epochs):
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, bsz):
            idx = perm[start : start + bsz]
            sub = {k: v[idx] for k, v in train_batch.items()}
            optimizer.zero_grad()
            out = classifier(**sub)
            loss = loss_fn(out["alignment_logits"], out["relevance_logits"], train_y[idx], train_rel[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()

    classifier.eval()
    with torch.no_grad():
        cal_out = classifier(**cal_batch)
        temp = fit_temperature(cal_out["alignment_logits"], cal_y)
    classifier.set_temperature(temp)

    # Evaluate unseen holdout test repositories, short-circuiting code_inferable=False ADRs
    code_indices = [i for i, c in enumerate(test_cases) if c.adr.code_inferable]
    code_subset = [test_cases[i] for i in code_indices]
    code_batch, _, _ = _encode_cases(code_subset)

    t0 = time.perf_counter()
    with torch.no_grad():
        code_out = classifier(**code_batch)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_cases), 1)

    full_probs = torch.zeros((len(test_cases), len(ALIGNMENT_LABELS)), dtype=torch.float32)
    full_preds = [3] * len(test_cases)
    for i in range(len(test_cases)):
        if not test_cases[i].adr.code_inferable:
            full_probs[i] = torch.tensor([0.0, 0.0, 0.0, 1.0])
            full_preds[i] = 3

    code_probs = code_out["alignment_probs"].detach().cpu()
    for pos, orig_idx in enumerate(code_indices):
        full_probs[orig_idx] = code_probs[pos]
        full_preds[orig_idx] = int(code_probs[pos].argmax().item())

    metrics = _score_predictions(full_preds, full_probs, test_cases, elapsed_ms)
    metrics["fitted_temperature"] = round(temp, 4)
    return metrics


def run_holdout_benchmark(
    output_dir: Path,
    trailtracker_bin: str = "trailtracker",
    device_name: str = "auto",
) -> dict[str, Any]:
    """Run the 5-Gate repository-disjoint benchmark across baselines, encoders, and TrailTracker ablations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_compute_device(device_name)

    cases, tt_live = build_repo_disjoint_dataset(output_dir, trailtracker_bin=trailtracker_bin)
    train_cases = [c for c in cases if c.split == "train"]
    cal_cases = [c for c in cases if c.split == "calibration"]
    test_cases = [c for c in cases if c.split == "test"]

    train_repos = sorted({c.repo for c in train_cases})
    cal_repos = sorted({c.repo for c in cal_cases})
    test_repos = sorted({c.repo for c in test_cases})
    assert not (set(train_repos) & set(test_repos)), "Repository leakage between train and test!"
    assert not (set(cal_repos) & set(test_repos)), "Repository leakage between calibration and test!"

    runners: list[tuple[str, Any]] = [
        ("1_lexical_overlap_floor", lambda: _evaluate_lexical_baseline(test_cases)),
        (
            "2_unixcoder_biencoder_cosine_only",
            lambda: _evaluate_zero_shot_biencoder("microsoft/unixcoder-base", test_cases, device),
        ),
        (
            "3_granite_125m_contrastive_biencoder_cosine_only",
            lambda: _evaluate_zero_shot_biencoder("ibm-granite/granite-embedding-125m-english", test_cases, device),
        ),
        (
            "4_unixcoder_512_jev_with_trailtracker",
            lambda: _evaluate_jev_cross_encoder(
                "microsoft/unixcoder-base",
                train_cases,
                cal_cases,
                test_cases,
                device,
                use_trailtracker=True,
                max_length=512,
            ),
        ),
        (
            "5_granite_125m_contrastive_jev_with_trailtracker",
            lambda: _evaluate_jev_cross_encoder(
                "ibm-granite/granite-embedding-125m-english",
                train_cases,
                cal_cases,
                test_cases,
                device,
                use_trailtracker=True,
                max_length=512,
            ),
        ),
        (
            "6_modernbert_8k_jev_NO_trailtracker_ablation",
            lambda: _evaluate_jev_cross_encoder(
                "answerdotai/ModernBERT-base",
                train_cases,
                cal_cases,
                test_cases,
                device,
                use_trailtracker=False,
                max_length=1024,
            ),
        ),
        (
            "7_modernbert_8k_jev_WITH_trailtracker",
            lambda: _evaluate_jev_cross_encoder(
                "answerdotai/ModernBERT-base",
                train_cases,
                cal_cases,
                test_cases,
                device,
                use_trailtracker=True,
                max_length=1024,
            ),
        ),
    ]

    results: dict[str, Any] = {}
    for name, fn in runners:
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"error": str(exc)}

    report = {
        "device": str(device),
        "live_trailtracker_binary_used": tt_live,
        "splits": {
            "train_repositories": train_repos,
            "calibration_repositories": cal_repos,
            "holdout_test_repositories": test_repos,
            "train_pairs": len(train_cases),
            "calibration_pairs": len(cal_cases),
            "holdout_test_pairs": len(test_cases),
        },
        "models": results,
    }
    (output_dir / "holdout_benchmark_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
