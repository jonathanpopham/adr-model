"""Parse Markdown Architectural Decision Records into polarity-separated spans."""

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


def parse_adr_markdown(markdown_text: str, adr_id: str, source_path: str = "") -> ParsedADR:
    """Extract lifecycle status, scope class, and polarity spans from Markdown text."""
    lines = markdown_text.strip()
    headings = list(HEADING_RE.finditer(lines))
    title = adr_id
    if headings:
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

    return ParsedADR(
        adr_id=adr_id,
        title=title,
        status=status,
        scope_class=classify_scope(lines),
        context_clause="\n".join(context_parts).strip()[:1800],
        decision_clause="\n".join(decision_parts).strip()[:2400],
        rejected_alternatives="\n".join(rejected_parts).strip()[:1600],
        constraints="\n".join(constraint_parts).strip()[:1600],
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
