"""Audit and harvest verified Architectural Decision Records at pinned commit SHAs."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

from adr_model.adr_parser import ParsedADR, is_verified_adr, parse_adr_markdown


FORBIDDEN_FILENAMES = {
    "readme.md",
    "index.md",
    "template.md",
    "adr-template.md",
    "0000-template.md",
    "000-template.md",
    "xxxx-template.md",
    "_template.md",
    "summary.md",
    "toc.md",
    "contributing.md",
}


@dataclass(frozen=True)
class ManifestAuditSummary:
    """Verification report for the curated ADR repository manifest."""

    manifest_version: str
    repository_count: int
    total_verified_adrs: int
    language_counts: dict[str, int]
    license_counts: dict[str, int]
    all_shas_pinned: bool
    zero_forbidden_files: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert the ManifestAuditSummary record into a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class HarvestResult:
    """Harvested code-inferable ADRs alongside audited counts of filtered non-code ADRs."""

    kept_adrs: tuple[ParsedADR, ...]
    filtered_non_code_adrs: tuple[ParsedADR, ...]
    inferability_counts: dict[str, int]

    def to_summary_dict(self) -> dict[str, Any]:
        """Return machine-readable counts of code-inferable and filtered non-code ADRs."""
        return {
            "code_inferable_kept": len(self.kept_adrs),
            "non_code_filtered": len(self.filtered_non_code_adrs),
            "inferability_counts": dict(self.inferability_counts),
            "filtered_examples": [
                {
                    "adr_id": item.adr_id,
                    "title": item.title,
                    "inferability_class": item.inferability_class,
                }
                for item in self.filtered_non_code_adrs[:10]
            ],
        }


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Read and parse the curated JSON ADR manifest from disk."""
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def audit_manifest(manifest_path: Path, min_total_adrs: int = 1000) -> ManifestAuditSummary:
    """Validate repository uniqueness, pinned commit SHAs, licenses, and ADR file lists."""
    payload = load_manifest(manifest_path)
    repositories = payload.get("repositories", [])
    if not repositories:
        raise ValueError("Manifest contains zero repositories.")

    seen_repos: set[str] = set()
    lang_counter: Counter[str] = Counter()
    lic_counter: Counter[str] = Counter()
    computed_total = 0
    all_shas_pinned = True
    zero_forbidden = True

    for entry in repositories:
        slug = str(entry["repo"]).strip()
        lowered = slug.lower()
        if lowered in seen_repos:
            raise ValueError(f"Duplicate repository detected in manifest: {slug}")
        seen_repos.add(lowered)

        sha = str(entry.get("pinned_sha", "")).strip()
        if len(sha) != 40 or any(ch not in "0123456789abcdef" for ch in sha.lower()):
            all_shas_pinned = False

        files = entry.get("adr_files", [])
        declared_count = int(entry.get("verified_adr_count", 0))
        if declared_count != len(files) or declared_count <= 0:
            raise ValueError(f"ADR count mismatch in {slug}: declared={declared_count}, actual={len(files)}")

        for rel_path in files:
            base = Path(rel_path).name.lower()
            if base in FORBIDDEN_FILENAMES or "template" in base:
                zero_forbidden = False

        computed_total += len(files)
        lang_counter[str(entry.get("primary_language", "Unknown"))] += len(files)
        lic_counter[str(entry.get("spdx_license", "Unknown"))] += len(files)

    declared_total = int(payload.get("total_verified_adrs", 0))
    if declared_total != computed_total:
        raise ValueError(f"Total ADR mismatch: declared={declared_total}, computed={computed_total}")
    if computed_total < min_total_adrs:
        raise ValueError(f"Total verified ADRs ({computed_total}) falls below required minimum ({min_total_adrs}).")
    if not all_shas_pinned:
        raise ValueError("One or more repositories lack a 40-character pinned commit SHA.")
    if not zero_forbidden:
        raise ValueError("Manifest includes template or index Markdown files.")

    return ManifestAuditSummary(
        manifest_version=str(payload.get("manifest_version", "1.0")),
        repository_count=len(repositories),
        total_verified_adrs=computed_total,
        language_counts=dict(lang_counter.most_common()),
        license_counts=dict(lic_counter.most_common()),
        all_shas_pinned=all_shas_pinned,
        zero_forbidden_files=zero_forbidden,
    )


def fetch_pinned_adr_markdown(repo: str, pinned_sha: str, file_path: str, timeout: float = 15.0) -> str:
    """Download one raw ADR Markdown file at an immutable commit SHA from GitHub."""
    quoted_path = urllib.request.quote(file_path, safe="/")
    url = f"https://raw.githubusercontent.com/{repo}/{pinned_sha}/{quoted_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "adr-model-harvester/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def harvest_sample_from_manifest(
    manifest_path: Path,
    output_jsonl: Path,
    per_repo_limit: int = 2,
    max_inspected: int = 24,
    only_code_inferable: bool = True,
) -> HarvestResult:
    """Download, verify, and filter pinned ADRs so non-code process ADRs do not pollute training data."""
    payload = load_manifest(manifest_path)
    kept: list[ParsedADR] = []
    filtered_non_code: list[ParsedADR] = []
    class_counter: Counter[str] = Counter()
    inspected = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with output_jsonl.open("w", encoding="utf-8") as writer:
        for entry in payload.get("repositories", []):
            if inspected >= max_inspected:
                break
            repo = str(entry["repo"])
            sha = str(entry["pinned_sha"])
            repo_inspected = 0
            for rel_path in entry.get("adr_files", []):
                if repo_inspected >= per_repo_limit or inspected >= max_inspected:
                    break
                try:
                    raw_md = fetch_pinned_adr_markdown(repo=repo, pinned_sha=sha, file_path=rel_path)
                except (urllib.error.URLError, TimeoutError):
                    continue
                adr_id = f"{repo}:{Path(rel_path).stem}"
                parsed = parse_adr_markdown(raw_md, adr_id=adr_id, source_path=f"{repo}@{sha[:8]}:{rel_path}")
                if not is_verified_adr(raw_md, parsed):
                    continue

                inspected += 1
                repo_inspected += 1
                class_counter[parsed.inferability_class] += 1

                if only_code_inferable and not parsed.code_inferable:
                    filtered_non_code.append(parsed)
                    continue

                record = parsed.to_dict()
                record["sha256"] = hashlib.sha256(raw_md.encode("utf-8")).hexdigest()
                writer.write(json.dumps(record, sort_keys=True) + "\n")
                kept.append(parsed)

    return HarvestResult(
        kept_adrs=tuple(kept),
        filtered_non_code_adrs=tuple(filtered_non_code),
        inferability_counts=dict(class_counter.most_common()),
    )
