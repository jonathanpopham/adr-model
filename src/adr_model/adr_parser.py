"""Parse Markdown Architectural Decision Records into polarity-separated spans and code-inferability classes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any


GLOBAL_KEYWORDS = (
    "all services",
    "every repository",
    "repository-wide",
    "global",
    "every crate",
    "all modules",
    "forbid unsafe",
    "structured logging",
    "across the codebase",
    "all endpoints",
)

LAYER_KEYWORDS = (
    "layer",
    "persistence",
    "presentation",
    "controller",
    "repository pattern",
    "database access",
    "adapter",
    "boundary",
)

TEMPLATE_MARKERS = (
    "[short title of solved problem",
    "{short title",
    "<!-- ",
    "describe the context and problem statement",
)

META_GOVERNANCE_PATTERNS = (
    r"\b(?:record|adopt(?:ing)?|implement(?:ing)?|use|using)\b.{0,30}\b(?:architectur(?:e|al) decision records?|adrs?|madr)\b",
    r"\badr (?:creation |review )?process\b",
    r"\bdocumentation structure\b",
    r"\badopt (?:madr|adr|conventional commits|keep a changelog)\b",
    r"\bpull request (?:template|approval|review policy)\b",
    r"\bcode of conduct\b",
    r"\bbranch(?:ing)? strategy\b",
    r"\bopen[- ]source .{0,30}\bcode\b",
    r"\bseparate .{0,20}\brepo(?:sitory)?\b",
)

PROCESS_OPS_KEYWORDS = (
    "scrum",
    "kanban",
    "sprint",
    "standup",
    "retrospective",
    "on-call",
    "pagerduty",
    "jira",
    "meeting",
    "procurement",
    "vendor contract",
    "hiring",
    "working hours",
    "slack channel",
)

STRUCTURAL_CODE_KEYWORDS = (
    "layer",
    "domain",
    "import",
    "dependency",
    "dependencies",
    "boundary",
    "boundaries",
    "controller",
    "adapter",
    "repository",
    "interface",
    "trait",
    "monorepo",
    "namespace",
    "coupling",
)

CONTRACT_CODE_KEYWORDS = (
    "endpoint",
    "schema",
    "table",
    "sql",
    "postgresql",
    "sqlite",
    "mysql",
    "graphql",
    "grpc",
    "protobuf",
    "rest api",
    "http",
    "json",
    "outbox",
    "event",
    "payload",
    "migration",
    "header",
    "token",
    "session",
)

LIBRARY_CODE_KEYWORDS = (
    "library",
    "framework",
    "sdk",
    "driver",
    "compiler",
    "parser",
    "ast",
    "unsafe",
    "async",
    "thread",
    "mutex",
    "cache",
    "redis",
    "kafka",
    "logging",
    "telemetry",
    "encryption",
    "hash",
    "docker",
    "dockerfile",
    "terraform",
)

CODE_ARTIFACT_RE = re.compile(
    r"(?:`[^`\n]{2,80}`|```|\b(?:src|pkg|lib|api|db|internal|crates)/[\w./-]+|\b[\w-]+\.(?:rs|py|ts|tsx|js|go|java|rb|php|cs|c|h|cpp|sql|toml|yaml|yml|proto)\b)"
)

URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
YAML_TITLE_RE = re.compile(r"^---\s*\n(?:.*?\n)*?title\s*:\s*[\"']?(.+?)[\"']?\s*\n", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)
STATUS_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?\*{0,2}status\*{0,2}\s*[:|-]\s*([A-Za-z -]+)",
    re.IGNORECASE,
)
NEGATIVE_SENTENCE_RE = re.compile(
    r"\b(?:reject(?:ed)?|avoid|do not use|must not|forbid(?:den)?|deprecat(?:e|ed)|instead of|not chosen)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedADR:
    """Structured representation of one Architectural Decision Record."""

    adr_id: str
    title: str
    status: str
    scope_class: str
    code_inferable: bool
    inferability_class: str
    context_clause: str
    decision_clause: str
    rejected_alternatives: str
    constraints: str
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert the ParsedADR record into a JSON-serializable dictionary."""
        return asdict(self)


def normalize_status(raw_status: str) -> str:
    """Map raw ADR status strings into canonical lifecycle labels."""
    token = raw_status.strip().lower()
    if "supersede" in token:
        return "SUPERSEDED"
    if "deprecat" in token or "obsolete" in token:
        return "DEPRECATED"
    if "reject" in token:
        return "REJECTED"
    if "accept" in token or "adopt" in token or "approved" in token or "active" in token:
        return "ACCEPTED"
    if "propos" in token or "draft" in token:
        return "PROPOSED"
    return "UNKNOWN"


def classify_scope(full_text: str) -> str:
    """Classify an ADR into GLOBAL_INVARIANT, LAYER_SCOPED, or DOMAIN_SCOPED."""
    lowered = full_text.lower()
    if any(keyword in lowered for keyword in GLOBAL_KEYWORDS):
        return "GLOBAL_INVARIANT"
    if any(keyword in lowered for keyword in LAYER_KEYWORDS):
        return "LAYER_SCOPED"
    return "DOMAIN_SCOPED"


def _count_keyword_hits(text: str, keywords: tuple[str, ...]) -> int:
    """Count distinct whole-word keyword matches after stripping hyperlinks."""
    return sum(1 for kw in keywords if re.search(r"\b" + re.escape(kw) + r"\b", text))


def classify_code_inferability(
    adr_id: str,
    title: str,
    decision_clause: str,
    constraints: str,
    full_text: str,
) -> tuple[bool, str]:
    """Determine whether an ADR expresses constraints observable in source-code diffs."""
    focus_clean = URL_RE.sub(" ", f"{title}\n{decision_clause}\n{constraints}").strip()
    lowered_focus = focus_clean.lower()
    header_probe = URL_RE.sub(" ", f"{adr_id.replace('-', ' ')} {title}").lower()

    if any(re.search(pattern, header_probe) for pattern in META_GOVERNANCE_PATTERNS):
        return False, "DOCUMENTATION_OR_GOVERNANCE"

    structural_hits = _count_keyword_hits(lowered_focus, STRUCTURAL_CODE_KEYWORDS)
    contract_hits = _count_keyword_hits(lowered_focus, CONTRACT_CODE_KEYWORDS)
    library_hits = _count_keyword_hits(lowered_focus, LIBRARY_CODE_KEYWORDS)
    artifact_hits = len(CODE_ARTIFACT_RE.findall(focus_clean))
    total_code_hits = structural_hits + contract_hits + library_hits + artifact_hits

    is_body_meta = any(re.search(pattern, lowered_focus[:400]) for pattern in META_GOVERNANCE_PATTERNS)
    if is_body_meta and (structural_hits + contract_hits + library_hits) <= 1:
        return False, "DOCUMENTATION_OR_GOVERNANCE"

    process_hits = _count_keyword_hits(lowered_focus, PROCESS_OPS_KEYWORDS)
    if process_hits >= 1 and total_code_hits == 0:
        return False, "PROCESS_OR_EXTERNAL_OPS"
    if process_hits >= 2 and total_code_hits <= 1:
        return False, "PROCESS_OR_EXTERNAL_OPS"

    if total_code_hits == 0:
        body_clean = URL_RE.sub(" ", full_text)
        if len(CODE_ARTIFACT_RE.findall(body_clean)) == 0:
            return False, "PROCESS_OR_EXTERNAL_OPS"

    if structural_hits > contract_hits and structural_hits > library_hits:
        return True, "STRUCTURAL_BOUNDARY"
    if contract_hits > library_hits and contract_hits >= structural_hits:
        return True, "API_OR_DATA_CONTRACT"
    if library_hits > 0:
        return True, "LIBRARY_OR_LANGUAGE_RULE"
    if structural_hits > 0:
        return True, "STRUCTURAL_BOUNDARY"
    return True, "API_OR_DATA_CONTRACT"


def parse_adr_markdown(markdown_text: str, adr_id: str, source_path: str = "") -> ParsedADR:
    """Extract lifecycle status, scope class, code-inferability, and polarity spans from Markdown text."""
    lines = markdown_text.strip()
    headings = list(HEADING_RE.finditer(lines))
    yaml_title_match = YAML_TITLE_RE.match(lines)
    title = adr_id
    if yaml_title_match:
        title = yaml_title_match.group(1).strip()
    elif headings and headings[0].group(1) == "#":
        title = headings[0].group(2).strip()
    elif headings:
        title = headings[0].group(2).strip()

    sections: dict[str, str] = {}
    for index, match in enumerate(headings):
        section_name = match.group(2).strip().lower()
        start = match.end()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(lines)
        sections[section_name] = lines[start:end].strip()

    raw_status = ""
    if "status" in sections:
        first_line = sections["status"].splitlines()[0] if sections["status"] else ""
        raw_status = first_line
    else:
        status_match = STATUS_LINE_RE.search(lines[:1200])
        if status_match:
            raw_status = status_match.group(1)

    status = normalize_status(raw_status) if raw_status else "ACCEPTED"

    context_parts: list[str] = []
    decision_parts: list[str] = []
    rejected_parts: list[str] = []
    constraint_parts: list[str] = []

    for name, body in sections.items():
        if not body:
            continue
        if any(key in name for key in ("context", "problem", "background", "motivation")):
            context_parts.append(body)
        elif any(key in name for key in ("reject", "not chosen", "discarded")):
            rejected_parts.append(body)
        elif any(key in name for key in ("decision", "outcome", "chosen", "solution", "proposal")):
            decision_parts.append(body)
        elif any(key in name for key in ("option", "alternative", "considered")):
            for line in body.splitlines():
                if NEGATIVE_SENTENCE_RE.search(line):
                    rejected_parts.append(line.strip())
        elif any(key in name for key in ("consequence", "constraint", "compliance", "invariant", "impact")):
            constraint_parts.append(body)

    if not decision_parts and lines:
        fallback = lines[:1500]
        decision_parts.append(fallback)

    for segment in list(decision_parts) + list(constraint_parts):
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", segment):
            cleaned = sentence.strip()
            if cleaned and NEGATIVE_SENTENCE_RE.search(cleaned) and cleaned not in rejected_parts:
                rejected_parts.append(cleaned)

    decision_str = "\n".join(decision_parts).strip()[:2400]
    constraints_str = "\n".join(constraint_parts).strip()[:1600]
    code_inferable, inferability_class = classify_code_inferability(
        adr_id=adr_id,
        title=title,
        decision_clause=decision_str,
        constraints=constraints_str,
        full_text=lines,
    )

    return ParsedADR(
        adr_id=adr_id,
        title=title,
        status=status,
        scope_class=classify_scope(lines),
        code_inferable=code_inferable,
        inferability_class=inferability_class,
        context_clause="\n".join(context_parts).strip()[:1800],
        decision_clause=decision_str,
        rejected_alternatives="\n".join(rejected_parts).strip()[:1600],
        constraints=constraints_str,
        source_path=source_path,
    )


def is_verified_adr(markdown_text: str, parsed: ParsedADR) -> bool:
    """Return True only when the document contains real decision content rather than a template stub."""
    stripped = markdown_text.strip()
    if len(stripped) < 120:
        return False
    lowered = stripped[:600].lower()
    if any(marker in lowered for marker in TEMPLATE_MARKERS) and len(stripped) < 500:
        return False
    return bool(parsed.decision_clause and len(parsed.decision_clause) >= 40)
