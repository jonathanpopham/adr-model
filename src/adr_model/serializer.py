"""Serialize ADR polarity spans, TrailTracker deltas, and unified diffs into span-masked tensors."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

import torch
from transformers import PreTrainedTokenizerBase

from adr_model.adr_parser import ParsedADR
from adr_model.trailtracker_adapter import StructuralDelta


IDENT_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_-]{2,}")
STOP_IDENTS = {
    "the", "and", "for", "with", "from", "into", "must", "not", "use", "all",
    "avoid", "reject", "rejected", "status", "accepted", "adr", "return",
    "pub", "def", "func", "function", "import", "const", "let", "var", "class",
    "struct", "impl", "void", "int", "str", "string", "bool",
}
HIGH_RISK_EVENTS = {
    "[CROSS_LAYER_BOUNDARY_SPAN]",
    "[PRESENTATION_TO_PERSISTENCE_SPAN]",
    "[ADDED_UNSAFE_TOKEN]",
    "[PACKAGE_MANIFEST_MODIFIED]",
}


def _ident_set(text: str) -> set[str]:
    """Extract normalized identifier tokens excluding common prose and syntax stopwords."""
    return {tok.lower() for tok in IDENT_RE.findall(text) if tok.lower() not in STOP_IDENTS}


@dataclass(frozen=True)
class SerializedExample:
    """Character-indexed composite input, span intervals, and coordinate-invariant features."""

    text: str
    decision_range: tuple[int, int]
    rejected_range: tuple[int, int] | None
    structural_range: tuple[int, int]
    diff_range: tuple[int, int]
    unresolved_edge_ratio: float
    invariant_scalars: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def format_diff_polarity(diff_text: str, max_chars: int = 8000) -> str:
    """Replace leading unified diff signs with explicit [ADD] and [DEL] polarity tags."""
    rendered: list[str] = []
    for raw_line in diff_text.splitlines():
        if raw_line.startswith("+++") or raw_line.startswith("---") or raw_line.startswith("@@"):
            rendered.append(raw_line)
        elif raw_line.startswith("+"):
            rendered.append("[ADD] " + raw_line[1:])
        elif raw_line.startswith("-"):
            rendered.append("[DEL] " + raw_line[1:])
        else:
            rendered.append(raw_line)
    joined = "\n".join(rendered).strip()
    return joined[:max_chars] if joined else "[EMPTY_DIFF]"


def serialize_pair(adr: ParsedADR, delta: StructuralDelta, diff_text: str) -> SerializedExample:
    """Build one composite text record and record exact character intervals per semantic span."""
    chunks: list[str] = []
    cursor = 0

    header = (
        f"[ADR_ID] {adr.adr_id} | [SCOPE] {adr.scope_class} | "
        f"[INFERABILITY] {adr.inferability_class} | [STATUS] {adr.status}\n"
    )
    chunks.append(header)
    cursor += len(header)

    dec_body = f"[DECISION] {adr.title}\n{adr.decision_clause}"
    if adr.constraints:
        dec_body += f"\n[CONSTRAINTS] {adr.constraints}"
    dec_body += "\n"
    dec_start = cursor
    chunks.append(dec_body)
    cursor += len(dec_body)
    dec_range = (dec_start, cursor)

    rej_range: tuple[int, int] | None = None
    if adr.rejected_alternatives.strip():
        rej_body = f"[REJECTED] {adr.rejected_alternatives.strip()}\n"
        rej_start = cursor
        chunks.append(rej_body)
        cursor += len(rej_body)
        rej_range = (rej_start, cursor)

    tt_body = f"[TRAILTRACKER] {delta.format_for_encoder()}\n"
    tt_start = cursor
    chunks.append(tt_body)
    cursor += len(tt_body)
    tt_range = (tt_start, cursor)

    diff_body = f"[DIFF]\n{format_diff_polarity(diff_text)}"
    diff_start = cursor
    chunks.append(diff_body)
    cursor += len(diff_body)
    diff_range = (diff_start, cursor)

    added_lines = "\n".join(
        line[1:] for line in diff_text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    add_ids = _ident_set(added_lines)
    dec_ids = _ident_set(f"{adr.decision_clause}\n{adr.constraints}")
    rej_ids = _ident_set(adr.rejected_alternatives)

    dec_overlap = len(add_ids & dec_ids) / max(min(len(add_ids), len(dec_ids)), 1) if add_ids and dec_ids else 0.0
    rej_overlap = len(add_ids & rej_ids) / max(min(len(add_ids), len(rej_ids)), 1) if add_ids and rej_ids else 0.0
    supersede_flag = 1.0 if ("supersede" in added_lines.lower()) else 0.0
    risk_event_ratio = min(sum(1.0 for ev in delta.event_tokens if ev in HIGH_RISK_EVENTS) / 2.0, 1.0)

    return SerializedExample(
        text="".join(chunks),
        decision_range=dec_range,
        rejected_range=rej_range,
        structural_range=tt_range,
        diff_range=diff_range,
        unresolved_edge_ratio=delta.unresolved_edge_ratio,
        invariant_scalars=(
            round(float(dec_overlap), 5),
            round(float(rej_overlap), 5),
            supersede_flag,
            round(float(risk_event_ratio), 5),
        ),
    )


def _overlap_mask(offsets: Sequence[tuple[int, int]], span: tuple[int, int] | None) -> list[float]:
    """Compute a 0.0/1.0 token mask for tokens overlapping a character interval."""
    if span is None:
        return [0.0] * len(offsets)
    start_char, end_char = span
    mask: list[float] = []
    for tok_start, tok_end in offsets:
        if tok_end <= tok_start:
            mask.append(0.0)
        elif tok_end > start_char and tok_start < end_char:
            mask.append(1.0)
        else:
            mask.append(0.0)
    return mask


def encode_serialized_batch(
    examples: Sequence[SerializedExample],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 2048,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Tokenize a batch dynamically up to max_length and build per-span pooling masks."""
    encoded = tokenizer(
        [ex.text for ex in examples],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets_batch = encoded.pop("offset_mapping").tolist()

    dec_masks: list[list[float]] = []
    rej_masks: list[list[float]] = []
    tt_masks: list[list[float]] = []
    diff_masks: list[list[float]] = []

    for example, offsets in zip(examples, offsets_batch):
        tuples = [(int(pair[0]), int(pair[1])) for pair in offsets]
        dec_masks.append(_overlap_mask(tuples, example.decision_range))
        rej_masks.append(_overlap_mask(tuples, example.rejected_range))
        tt_masks.append(_overlap_mask(tuples, example.structural_range))
        diff_masks.append(_overlap_mask(tuples, example.diff_range))

    batch: dict[str, torch.Tensor] = {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": encoded["attention_mask"].to(device),
        "decision_mask": torch.tensor(dec_masks, dtype=torch.float32, device=device),
        "rejected_mask": torch.tensor(rej_masks, dtype=torch.float32, device=device),
        "structural_mask": torch.tensor(tt_masks, dtype=torch.float32, device=device),
        "diff_mask": torch.tensor(diff_masks, dtype=torch.float32, device=device),
        "unresolved_ratio": torch.tensor(
            [ex.unresolved_edge_ratio for ex in examples],
            dtype=torch.float32,
            device=device,
        ),
        "invariant_scalars": torch.tensor(
            [list(ex.invariant_scalars) for ex in examples],
            dtype=torch.float32,
            device=device,
        ),
    }
    return batch
