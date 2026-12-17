"""Command-line interface for `adr-model`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from adr_model.adr_parser import parse_adr_markdown
from adr_model.benchmark import run_holdout_benchmark
from adr_model.manifest import audit_manifest, harvest_full_manifest, harvest_sample_from_manifest
from adr_model.model import DEFAULT_BACKBONE, JevADRClassifier
from adr_model.pipeline import run_initial_system_pipeline, select_compute_device
from adr_model.serializer import encode_serialized_batch, serialize_pair
from adr_model.trailtracker_adapter import extract_structural_delta
from transformers import AutoTokenizer


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser for the `adr-model` CLI."""
    parser = argparse.ArgumentParser(
        prog="adr-model",
        description="System 1 Jev-style classifier to check code changes against Architectural Decision Records.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit_cmd = sub.add_parser("audit-manifest", help="Audit the curated verified ADR manifest.")
    audit_cmd.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/verified_adr_manifest.json"),
        help="Path to verified_adr_manifest.json.",
    )
    audit_cmd.add_argument(
        "--min-adrs",
        type=int,
        default=1000,
        help="Minimum required count of verified ADRs.",
    )

    harvest_cmd = sub.add_parser("harvest-sample", help="Fetch and verify a sample of pinned ADRs from GitHub.")
    harvest_cmd.add_argument("--manifest", type=Path, default=Path("data/verified_adr_manifest.json"))
    harvest_cmd.add_argument("--out", type=Path, default=Path("artifacts/harvested_adrs.jsonl"))
    harvest_cmd.add_argument("--per-repo", type=int, default=2)
    harvest_cmd.add_argument("--max-inspected", type=int, default=25)
    harvest_cmd.add_argument(
        "--include-non-code",
        action="store_true",
        help="Retain process and documentation ADRs instead of filtering to code_inferable=True.",
    )

    harvest_all_cmd = sub.add_parser("harvest-all", help="Fetch, hash, and classify all 1,049 pinned ADRs.")
    harvest_all_cmd.add_argument("--manifest", type=Path, default=Path("data/verified_adr_manifest.json"))
    harvest_all_cmd.add_argument("--output-dir", type=Path, default=Path("artifacts/full-corpus"))
    harvest_all_cmd.add_argument("--workers", type=int, default=16)

    bench_cmd = sub.add_parser("benchmark", help="Run the 5-Gate repository-disjoint encoder and ablation benchmark.")
    bench_cmd.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmark"))
    bench_cmd.add_argument("--trailtracker-bin", type=str, default="trailtracker")
    bench_cmd.add_argument("--device", type=str, default="auto")

    run_cmd = sub.add_parser("run-initial", help="Execute the end-to-end initial System 1 pipeline run.")
    run_cmd.add_argument("--repo-root", type=Path, default=Path("."))
    run_cmd.add_argument("--manifest", type=Path, default=Path("data/verified_adr_manifest.json"))
    run_cmd.add_argument("--output-dir", type=Path, default=Path("artifacts/initial-run"))
    run_cmd.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    run_cmd.add_argument("--epochs", type=int, default=12)
    run_cmd.add_argument("--max-length", type=int, default=1024)
    run_cmd.add_argument("--harvest-live", type=int, default=20)
    run_cmd.add_argument("--device", type=str, default="auto")

    pred_cmd = sub.add_parser("predict", help="Evaluate one unified diff file against one ADR Markdown file.")
    pred_cmd.add_argument("--adr", type=Path, required=True, help="Path to Markdown ADR file.")
    pred_cmd.add_argument("--diff", type=Path, required=True, help="Path to unified git diff file.")
    pred_cmd.add_argument("--trailtracker-json", type=Path, default=None, help="Optional TrailTracker domains JSON.")
    pred_cmd.add_argument("--backbone", type=str, default=DEFAULT_BACKBONE)
    pred_cmd.add_argument("--device", type=str, default="auto")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands and print machine-readable JSON summaries."""
    args = build_parser().parse_args(argv)

    if args.command == "audit-manifest":
        summary = audit_manifest(args.manifest, min_total_adrs=args.min_adrs)
        print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
        return 0

    if args.command == "harvest-sample":
        result = harvest_sample_from_manifest(
            manifest_path=args.manifest,
            output_jsonl=args.out,
            per_repo_limit=args.per_repo,
            max_inspected=args.max_inspected,
            only_code_inferable=not args.include_non_code,
        )
        summary_dict = result.to_summary_dict()
        summary_dict["output_jsonl"] = str(args.out)
        print(json.dumps(summary_dict, indent=2, sort_keys=True))
        return 0

    if args.command == "harvest-all":
        summary = harvest_full_manifest(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            max_workers=args.workers,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "benchmark":
        report = run_holdout_benchmark(
            output_dir=args.output_dir,
            trailtracker_bin=args.trailtracker_bin,
            device_name=args.device,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.command == "run-initial":
        report = run_initial_system_pipeline(
            repo_root=args.repo_root,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            backbone_name=args.backbone,
            epochs=args.epochs,
            max_length=args.max_length,
            harvest_live_count=args.harvest_live,
            device_name=args.device,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.command == "predict":
        adr_text = args.adr.read_text(encoding="utf-8")
        diff_text = args.diff.read_text(encoding="utf-8")
        tt_json = json.loads(args.trailtracker_json.read_text(encoding="utf-8")) if args.trailtracker_json else None

        parsed_adr = parse_adr_markdown(adr_text, adr_id=args.adr.stem, source_path=str(args.adr))
        if not parsed_adr.code_inferable:
            fast_skip = {
                "adr_id": parsed_adr.adr_id,
                "code_inferable": False,
                "inferability_class": parsed_adr.inferability_class,
                "relevance": 0.0,
                "predicted_alignment": "UNRELATED",
                "alignment_probabilities": {
                    "COMPLIANT": 0.0,
                    "POTENTIAL_VIOLATION": 0.0,
                    "SUPERSEDING": 0.0,
                    "UNRELATED": 1.0,
                },
                "escalation_score": 0.0,
                "escalate_to_system2": False,
            }
            print(json.dumps(fast_skip, indent=2, sort_keys=True))
            return 0
        delta = extract_structural_delta(diff_text, trailtracker_json=tt_json)
        serialized = serialize_pair(parsed_adr, delta, diff_text)

        device = select_compute_device(args.device)
        trust_remote = "nomic" in args.backbone.lower() or "jina" in args.backbone.lower()
        tokenizer = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=trust_remote)
        classifier = JevADRClassifier.from_pretrained_backbone(
            backbone_name=args.backbone,
            trust_remote_code=trust_remote,
        ).to(device)
        classifier.eval()

        batch = encode_serialized_batch([serialized], tokenizer=tokenizer, max_length=2048, device=device)
        with torch.no_grad():
            outputs = classifier(**batch)
        decision = classifier.decode_decisions([parsed_adr.adr_id], outputs)[0]
        print(json.dumps(decision.to_dict(), indent=2, sort_keys=True))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
