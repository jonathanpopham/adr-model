"""Convert TrailTracker domain/layer outputs or unified diffs into structural delta tokens."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Any


DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$", re.MULTILINE)
IMPORT_LINE_RE = re.compile(
    r"^([+-])\s*(?:use\s+[\w:]+|import\s+[\w.{},\s/*-]+|from\s+[\w.]+\s+import\s+.+|#include\s+[<\"].+[>\"]|require\(.+\))",
    re.MULTILINE,
)
PUBLIC_SYMBOL_RE = re.compile(
    r"^\+\s*(?:pub\s+(?:fn|struct|enum|trait)|export\s+(?:async\s+)?(?:function|class|interface|const)|def\s+[a-zA-Z0-9_]+\(|func\s+[A-Z][a-zA-Z0-9_]*\()",
    re.MULTILINE,
)
UNSAFE_ADD_RE = re.compile(r"^\+.*\bunsafe\b", re.MULTILINE)


@dataclass(frozen=True)
class StructuralDelta:
    """Deterministic summary of domains, layers, and dependency edges touched by a diff."""

    touched_domains: tuple[str, ...]
    touched_layers: tuple[str, ...]
    added_imports: tuple[str, ...]
    removed_imports: tuple[str, ...]
    event_tokens: tuple[str, ...]
    blast_radius_symbols: int
    unresolved_edge_ratio: float

    def format_for_encoder(self) -> str:
        """Render the structural delta as compact structured text for the encoder."""
        domains = ", ".join(self.touched_domains) if self.touched_domains else "none"
        layers = ", ".join(self.touched_layers) if self.touched_layers else "none"
        events = " ".join(self.event_tokens) if self.event_tokens else "[NO_STRUCTURAL_EVENTS]"
        add_imp = "; ".join(self.added_imports[:8]) if self.added_imports else "none"
        del_imp = "; ".join(self.removed_imports[:8]) if self.removed_imports else "none"
        return (
            f"domains={domains} | layers={layers} | blast_radius={self.blast_radius_symbols} | "
            f"unresolved_ratio={self.unresolved_edge_ratio:.3f} | events={events} | "
            f"added_imports={add_imp} | removed_imports={del_imp}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the StructuralDelta record into a JSON-serializable dictionary."""
        return asdict(self)


def infer_layer_from_path(file_path: str) -> str:
    """Infer an architectural layer label from a repository-relative file path."""
    lowered = file_path.lower()
    if any(seg in lowered for seg in ("api/", "http/", "handler", "controller", "route", "cli", "ui/", "web/")):
        return "presentation"
    if any(seg in lowered for seg in ("db/", "store", "repo", "sql", "migration", "persistence", "cache")):
        return "persistence"
    if any(seg in lowered for seg in ("infra/", "docker", "terraform", "k8s", "deploy", ".github/")):
        return "infrastructure"
    if any(seg in lowered for seg in ("test", "spec", "bench", "eval/")):
        return "verification"
    return "domain_core"


def infer_domain_from_path(file_path: str, domain_map: dict[str, str] | None = None) -> str:
    """Resolve a file path against a TrailTracker domain map or top-level module prefix."""
    if domain_map:
        if file_path in domain_map:
            return domain_map[file_path]
        for prefix, domain_name in domain_map.items():
            if file_path.startswith(prefix):
                return domain_name
    parts = [part for part in Path(file_path).parts if part not in ("src", "lib", "pkg", "app", "internal", "crates")]
    if len(parts) >= 2:
        return parts[0]
    if parts:
        return Path(parts[0]).stem
    return "root"


def load_trailtracker_domain_map(trailtracker_json: dict[str, Any]) -> tuple[dict[str, str], float]:
    """Extract a path-to-domain lookup table and unresolved-edge ratio from TrailTracker JSON."""
    mapping: dict[str, str] = {}
    for cluster in trailtracker_json.get("domains", []):
        name = str(cluster.get("name") or cluster.get("id") or "unknown")
        for member in cluster.get("files", cluster.get("members", [])):
            mapping[str(member)] = name
    stats = trailtracker_json.get("call_resolution", trailtracker_json.get("stats", {}))
    ambiguous = float(stats.get("ambiguous", 0)) + float(stats.get("external_unresolved", 0))
    total = float(stats.get("total_calls", 0))
    unresolved_ratio = (ambiguous / total) if total > 0 else 0.0
    return mapping, min(max(unresolved_ratio, 0.0), 1.0)


def try_invoke_trailtracker(trailtracker_bin: str, repo_dir: Path) -> dict[str, Any] | None:
    """Run `trailtracker extract domains --json` when the local binary is installed."""
    try:
        output = subprocess.check_output(
            [trailtracker_bin, "extract", "domains", str(repo_dir), "--json"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=30,
        )
        return json.loads(output)
    except Exception:
        return None


def extract_structural_delta(
    diff_text: str,
    trailtracker_json: dict[str, Any] | None = None,
    blast_radius_symbols: int = 0,
) -> StructuralDelta:
    """Build a StructuralDelta from a unified git diff and optional TrailTracker domain JSON."""
    domain_map: dict[str, str] = {}
    unresolved_ratio = 0.05
    if trailtracker_json:
        domain_map, unresolved_ratio = load_trailtracker_domain_map(trailtracker_json)

    changed_files = DIFF_FILE_RE.findall(diff_text)
    domains = sorted({infer_domain_from_path(path, domain_map) for path in changed_files if path != "/dev/null"})
    layers = sorted({infer_layer_from_path(path) for path in changed_files if path != "/dev/null"})

    added_imports: list[str] = []
    removed_imports: list[str] = []
    for sign, stmt in [
        (match.group(1), match.group(0)[1:].strip()) for match in IMPORT_LINE_RE.finditer(diff_text)
    ]:
        if sign == "+":
            added_imports.append(stmt)
        else:
            removed_imports.append(stmt)

    events: list[str] = []
    if len(domains) > 1:
        events.append("[CROSS_DOMAIN_CHANGE]")
    if "presentation" in layers and "persistence" in layers:
        events.append("[PRESENTATION_TO_PERSISTENCE_SPAN]")
    if added_imports:
        events.append("[NEW_DEPENDENCY_EDGE]")
    if removed_imports:
        events.append("[REMOVED_DEPENDENCY_EDGE]")
    if PUBLIC_SYMBOL_RE.search(diff_text):
        events.append("[NEW_PUBLIC_SYMBOL]")
    if UNSAFE_ADD_RE.search(diff_text):
        events.append("[ADDED_UNSAFE_TOKEN]")
    if unresolved_ratio >= 0.25:
        events.append("[AMBIGUOUS_CALL_COVERAGE]")

    estimated_blast = blast_radius_symbols if blast_radius_symbols > 0 else len(changed_files) * 2 + len(added_imports)

    return StructuralDelta(
        touched_domains=tuple(domains),
        touched_layers=tuple(layers),
        added_imports=tuple(added_imports[:12]),
        removed_imports=tuple(removed_imports[:12]),
        event_tokens=tuple(events),
        blast_radius_symbols=estimated_blast,
        unresolved_edge_ratio=unresolved_ratio,
    )
