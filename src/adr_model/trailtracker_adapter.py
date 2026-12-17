"""Consume real TrailTracker NDJSON/JSON outputs and compute structural deltas for git diffs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Any


DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$", re.MULTILINE)
IMPORT_LINE_RE = re.compile(
    r"^([+-])\s*(?:use\s+[\w:{},\s*]+|import\s+[\w.{},\s/*\"'-]+|from\s+[\w.]+\s+import\s+.+|#include\s+[<\"].+[>\"]|require\(.+\))",
    re.MULTILINE,
)
PUBLIC_SYMBOL_RE = re.compile(
    r"^\+\s*(?:pub\s+(?:fn|struct|enum|trait|mod)|export\s+(?:async\s+)?(?:function|class|interface|const|type)|def\s+[a-zA-Z0-9_]+\(|func\s+[A-Z][a-zA-Z0-9_]*\()",
    re.MULTILINE,
)
UNSAFE_ADD_RE = re.compile(r"^\+.*\bunsafe\b", re.MULTILINE)
FORBID_UNSAFE_DEL_RE = re.compile(r"^-\s*#!\[forbid\(unsafe_code\)\]", re.MULTILINE)
MANIFEST_FILES = ("cargo.toml", "pyproject.toml", "package.json", "go.mod", "pom.xml", "build.gradle")
NON_PROD_PREFIXES = ("tests/", "test/", "demos/", "demo/", "benchmarks/", "bench/", "examples/", "eval/corpus/", "fixtures/")


@dataclass(frozen=True)
class TrailTrackerSnapshot:
    """Parsed structural lookup tables produced by running the `trailtracker` binary on a repository."""

    unit_to_domain: dict[str, str]
    unit_to_layer: dict[str, str]
    domain_confidence: dict[str, str]
    domain_dependencies: dict[str, tuple[str, ...]]
    unresolved_edge_ratio: float
    global_method_ratio: float
    violation_units: tuple[str, ...]
    verbalized_summary: str = ""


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
    trailtracker_backed: bool = False

    def format_for_encoder(self) -> str:
        """Render the structural delta as compact structured text for the encoder."""
        source_tag = "trailtracker_binary" if self.trailtracker_backed else "path_heuristic"
        domains = ", ".join(self.touched_domains) if self.touched_domains else "none"
        layers = ", ".join(self.touched_layers) if self.touched_layers else "none"
        events = " ".join(self.event_tokens) if self.event_tokens else "[NO_STRUCTURAL_EVENTS]"
        add_imp = "; ".join(self.added_imports[:8]) if self.added_imports else "none"
        del_imp = "; ".join(self.removed_imports[:8]) if self.removed_imports else "none"
        return (
            f"source={source_tag} | domains={domains} | layers={layers} | "
            f"blast_radius={self.blast_radius_symbols} | unresolved_ratio={self.unresolved_edge_ratio:.3f} | "
            f"events={events} | added_imports={add_imp} | removed_imports={del_imp}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the StructuralDelta record into a JSON-serializable dictionary."""
        return asdict(self)


def parse_ndjson_domains(ndjson_text: str) -> tuple[dict[str, str], dict[str, str], dict[str, tuple[str, ...]]]:
    """Parse `trailtracker extract domains --json` NDJSON nodes and edges into lookup maps."""
    unit_to_domain: dict[str, str] = {}
    domain_confidence: dict[str, str] = {}
    dep_lists: dict[str, list[str]] = {}

    for raw_line in ndjson_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        rec = obj.get("record")
        if rec == "node" and str(obj.get("id", "")).startswith("domain::"):
            dom_name = str(obj.get("name") or obj["id"].split("domain::", 1)[1])
            props = obj.get("properties") or {}
            domain_confidence[dom_name] = str(props.get("confidence", "unknown"))
        elif rec == "edge":
            kind = obj.get("kind")
            src = str(obj.get("from", ""))
            dst = str(obj.get("to", ""))
            if kind == "CONTAINS" and src.startswith("domain::") and dst.startswith("unit::"):
                dom_name = src.split("domain::", 1)[1]
                unit_path = dst.split("unit::", 1)[1]
                unit_to_domain[unit_path] = dom_name
            elif kind == "DEPENDS_ON" and src.startswith("domain::") and dst.startswith("domain::"):
                src_dom = src.split("domain::", 1)[1]
                dst_dom = dst.split("domain::", 1)[1]
                dep_lists.setdefault(src_dom, []).append(dst_dom)

    domain_deps = {dom: tuple(sorted(set(targets))) for dom, targets in dep_lists.items()}
    return unit_to_domain, domain_confidence, domain_deps


def parse_ndjson_layers(ndjson_text: str) -> dict[str, str]:
    """Parse `trailtracker extract layers --json` NDJSON CONTAINS edges into unit-to-layer mappings."""
    unit_to_layer: dict[str, str] = {}
    for raw_line in ndjson_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if obj.get("record") == "edge" and obj.get("kind") == "CONTAINS":
            src = str(obj.get("from", ""))
            dst = str(obj.get("to", ""))
            if src.startswith("layer::") and dst.startswith("unit::"):
                layer_name = src.split("layer::", 1)[1].lower()
                unit_path = dst.split("unit::", 1)[1]
                unit_to_layer[unit_path] = layer_name
    return unit_to_layer


def parse_stats_uncertainty(stats_json: dict[str, Any]) -> tuple[float, float]:
    """Compute effective call-resolution uncertainty discounting heuristic `global_method` edges."""
    calls = stats_json.get("calls") or {}
    resolved = float(calls.get("resolved", 0))
    ambiguous = float(calls.get("ambiguous", 0))
    external = float(calls.get("external", 0))
    by_res = calls.get("by_resolution") or {}
    global_method = float(by_res.get("global_method", 0))

    total_internal_candidates = resolved + ambiguous
    if total_internal_candidates <= 0.0:
        total_all = resolved + ambiguous + external
        return (0.0 if total_all <= 0.0 else min(ambiguous / total_all, 1.0)), 0.0

    # Discount 50% of `global_method` matches due to stdlib method-name collisions observed in self-audit.
    effective_uncertain = ambiguous + 0.5 * global_method
    unresolved_ratio = min(max(effective_uncertain / total_internal_candidates, 0.0), 1.0)
    gm_ratio = min(max(global_method / max(resolved, 1.0), 0.0), 1.0)
    return round(unresolved_ratio, 4), round(gm_ratio, 4)


def run_trailtracker_snapshot(
    repo_dir: Path,
    trailtracker_bin: str = "trailtracker",
    timeout: int = 45,
) -> TrailTrackerSnapshot | None:
    """Execute `trailtracker` subcommands (`stats`, `extract domains`, `extract layers`, `violations`, `verbalize`) on `repo_dir`."""
    try:
        stats_out = subprocess.check_output(
            [trailtracker_bin, "stats", str(repo_dir), "--json", "--incremental"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
        domains_out = subprocess.check_output(
            [trailtracker_bin, "extract", "domains", str(repo_dir), "--json", "--incremental"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
        layers_out = subprocess.check_output(
            [trailtracker_bin, "extract", "layers", str(repo_dir), "--json", "--incremental"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
    except Exception:
        return None

    stats_json = json.loads(stats_out)
    unit_to_domain, domain_conf, domain_deps = parse_ndjson_domains(domains_out)
    unit_to_layer = parse_ndjson_layers(layers_out)
    unresolved_ratio, gm_ratio = parse_stats_uncertainty(stats_json)

    violation_units: list[str] = []
    try:
        proc = subprocess.run(
            [trailtracker_bin, "violations", str(repo_dir), "--json", "--incremental"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.stdout.strip():
            v_json = json.loads(proc.stdout)
            for item in v_json.get("violations", []):
                violation_units.append(f"{item.get('from_unit')}->{item.get('to_unit')}")
    except Exception:
        pass

    verbalized = ""
    try:
        verbalized = subprocess.check_output(
            [trailtracker_bin, "verbalize", str(repo_dir), "--view", "summary", "--budget", "900", "--incremental"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        ).strip()
    except Exception:
        pass

    return TrailTrackerSnapshot(
        unit_to_domain=unit_to_domain,
        unit_to_layer=unit_to_layer,
        domain_confidence=domain_conf,
        domain_dependencies=domain_deps,
        unresolved_edge_ratio=unresolved_ratio,
        global_method_ratio=gm_ratio,
        violation_units=tuple(sorted(set(violation_units))),
        verbalized_summary=verbalized,
    )


def infer_layer_from_path(file_path: str, layer_map: dict[str, str] | None = None) -> str:
    """Resolve an architectural layer from a TrailTracker layer map or path segment fallback."""
    if layer_map:
        if file_path in layer_map:
            return layer_map[file_path]
        for unit_prefix, layer_name in layer_map.items():
            if file_path.startswith(unit_prefix.rstrip("/") + "/"):
                return layer_name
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
    """Resolve a file path against a TrailTracker unit-to-domain map or module prefix fallback."""
    if domain_map:
        if file_path in domain_map:
            return domain_map[file_path]
        for prefix, domain_name in domain_map.items():
            if file_path.startswith(prefix.rstrip("/") + "/"):
                return domain_name
    parts = [part for part in Path(file_path).parts if part not in ("src", "lib", "pkg", "app", "internal", "crates")]
    if len(parts) >= 2:
        return parts[0]
    if parts:
        return Path(parts[0]).stem
    return "root"


def load_trailtracker_domain_map(trailtracker_json: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], float]:
    """Support both legacy dict fixtures and serialized TrailTrackerSnapshot dictionaries."""
    if "unit_to_domain" in trailtracker_json:
        return (
            dict(trailtracker_json.get("unit_to_domain") or {}),
            dict(trailtracker_json.get("unit_to_layer") or {}),
            float(trailtracker_json.get("unresolved_edge_ratio", 0.05)),
        )

    mapping: dict[str, str] = {}
    for cluster in trailtracker_json.get("domains", []):
        name = str(cluster.get("name") or cluster.get("id") or "unknown")
        for member in cluster.get("files", cluster.get("members", [])):
            mapping[str(member)] = name

    if "calls" in trailtracker_json:
        unresolved_ratio, _ = parse_stats_uncertainty(trailtracker_json)
    else:
        stats = trailtracker_json.get("call_resolution", trailtracker_json.get("stats", {}))
        ambiguous = float(stats.get("ambiguous", 0)) + float(stats.get("external_unresolved", 0))
        total = float(stats.get("total_calls", 0))
        unresolved_ratio = (ambiguous / total) if total > 0 else 0.0
    return mapping, {}, min(max(unresolved_ratio, 0.0), 1.0)


def extract_structural_delta(
    diff_text: str,
    trailtracker_json: dict[str, Any] | None = None,
    snapshot: TrailTrackerSnapshot | None = None,
    blast_radius_symbols: int = 0,
) -> StructuralDelta:
    """Build a StructuralDelta from a unified git diff and real TrailTracker snapshot or JSON fixture."""
    domain_map: dict[str, str] = {}
    layer_map: dict[str, str] = {}
    unresolved_ratio = 0.05
    tt_backed = False

    if snapshot is not None:
        domain_map = snapshot.unit_to_domain
        layer_map = snapshot.unit_to_layer
        unresolved_ratio = snapshot.unresolved_edge_ratio
        tt_backed = True
    elif trailtracker_json is not None:
        domain_map, layer_map, unresolved_ratio = load_trailtracker_domain_map(trailtracker_json)
        tt_backed = True

    changed_files = [p for p in DIFF_FILE_RE.findall(diff_text) if p != "/dev/null"]
    prod_files = [p for p in changed_files if not p.lower().startswith(NON_PROD_PREFIXES)]
    active_files = prod_files if prod_files else changed_files

    domains = sorted({infer_domain_from_path(path, domain_map) for path in active_files})
    layers = sorted({infer_layer_from_path(path, layer_map) for path in active_files})

    added_imports: list[str] = []
    removed_imports: list[str] = []
    for match in IMPORT_LINE_RE.finditer(diff_text):
        sign = match.group(1)
        stmt = match.group(0)[1:].strip()
        if sign == "+":
            added_imports.append(stmt)
        else:
            removed_imports.append(stmt)

    events: list[str] = []
    if changed_files and not prod_files:
        events.append("[NON_PRODUCTION_FIXTURE_ONLY]")
    if any(Path(p).name.lower() in MANIFEST_FILES for p in changed_files):
        events.append("[PACKAGE_MANIFEST_MODIFIED]")
    if len(domains) > 1:
        events.append("[CROSS_DOMAIN_CHANGE]")
    if ("presentation" in layers and "persistence" in layers) or ("domain" in layers and "presentation" in layers):
        events.append("[CROSS_LAYER_BOUNDARY_SPAN]")
        if "presentation" in layers and "persistence" in layers:
            events.append("[PRESENTATION_TO_PERSISTENCE_SPAN]")
    if added_imports:
        events.append("[NEW_DEPENDENCY_EDGE]")
    if removed_imports:
        events.append("[REMOVED_DEPENDENCY_EDGE]")
    if PUBLIC_SYMBOL_RE.search(diff_text):
        events.append("[NEW_PUBLIC_SYMBOL]")
    if UNSAFE_ADD_RE.search(diff_text) or FORBID_UNSAFE_DEL_RE.search(diff_text):
        events.append("[ADDED_UNSAFE_TOKEN]")
    if unresolved_ratio >= 0.25:
        events.append("[AMBIGUOUS_CALL_COVERAGE]")

    estimated_blast = blast_radius_symbols if blast_radius_symbols > 0 else len(active_files) * 2 + len(added_imports)

    return StructuralDelta(
        touched_domains=tuple(domains),
        touched_layers=tuple(layers),
        added_imports=tuple(added_imports[:12]),
        removed_imports=tuple(removed_imports[:12]),
        event_tokens=tuple(events),
        blast_radius_symbols=estimated_blast,
        unresolved_edge_ratio=unresolved_ratio,
        trailtracker_backed=tt_backed,
    )
