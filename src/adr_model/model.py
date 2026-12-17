"""Jev-style System 1 ADR classifier with span-aware interaction pooling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel


DEFAULT_BACKBONE = "answerdotai/ModernBERT-base"
ALIGNMENT_LABELS = (
    "COMPLIANT",
    "POTENTIAL_VIOLATION",
    "SUPERSEDING",
    "UNRELATED",
)


@dataclass(frozen=True)
class System1Decision:
    """Typed non-autoregressive decision primitives emitted for one (ADR, diff) pair."""

    adr_id: str
    relevance: float
    predicted_alignment: str
    alignment_probabilities: dict[str, float]
    escalation_score: float
    escalate_to_system2: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert the System1Decision record into a JSON-serializable dictionary."""
        return asdict(self)


def masked_mean_pool(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute mean hidden representation over active mask positions."""
    expanded = mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * expanded).sum(dim=1)
    counts = expanded.sum(dim=1).clamp(min=1.0)
    return summed / counts


class JevADRClassifier(nn.Module):
    """Non-autoregressive encoder + span-interaction decision head for ADR compliance."""

    def __init__(
        self,
        encoder: PreTrainedModel,
        dropout: float = 0.1,
        escalation_threshold: float = 0.45,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.escalation_threshold = escalation_threshold
        hidden_size = int(encoder.config.hidden_size)
        fused_dim = hidden_size * 6

        self.fusion = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_size),
        )
        self.relevance_head = nn.Linear(hidden_size + 8, 1)
        self.alignment_head = nn.Linear(hidden_size + 8, len(ALIGNMENT_LABELS))
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    @classmethod
    def from_pretrained_backbone(
        cls,
        backbone_name: str = DEFAULT_BACKBONE,
        trust_remote_code: bool = False,
        dropout: float = 0.1,
    ) -> "JevADRClassifier":
        """Load a pretrained encoder backbone with SDPA attention and attach the Jev ADR head."""
        load_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        try:
            encoder = AutoModel.from_pretrained(
                backbone_name,
                attn_implementation="sdpa",
                **load_kwargs,
            )
        except (TypeError, ValueError):
            encoder = AutoModel.from_pretrained(backbone_name, **load_kwargs)
        return cls(encoder=encoder, dropout=dropout)

    @classmethod
    def from_scratch_config(cls, hidden_size: int = 128, num_layers: int = 2) -> "JevADRClassifier":
        """Construct an offline miniature RoBERTa-backed classifier for fast deterministic unit tests."""
        config = AutoConfig.for_model(
            "roberta",
            vocab_size=50265,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            intermediate_size=hidden_size * 2,
            max_position_embeddings=514,
        )
        encoder = AutoModel.from_config(config)
        return cls(encoder=encoder, dropout=0.0)

    def set_temperature(self, value: float) -> None:
        """Update the post-hoc probability calibration temperature scalar."""
        clamped = max(min(float(value), 10.0), 0.05)
        self.temperature.fill_(clamped)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decision_mask: torch.Tensor,
        rejected_mask: torch.Tensor,
        structural_mask: torch.Tensor,
        diff_mask: torch.Tensor,
        unresolved_ratio: torch.Tensor | None = None,
        invariant_scalars: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run one forward pass combining cross-attention span representations with coordinate-invariant scalars."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        h_cls = hidden[:, 0, :]
        h_dec = masked_mean_pool(hidden, decision_mask)
        h_rej = masked_mean_pool(hidden, rejected_mask)
        h_tt = masked_mean_pool(hidden, structural_mask)
        h_diff = masked_mean_pool(hidden, diff_mask)

        align_interaction = h_diff * h_dec
        conflict_interaction = h_diff * h_rej

        concat = torch.cat(
            [h_cls, h_dec, h_tt, h_diff, align_interaction, conflict_interaction],
            dim=-1,
        )
        joint = self.fusion(concat.float())

        has_rej = (rejected_mask.sum(dim=1) > 0).float()
        has_tt = (structural_mask.sum(dim=1) > 0).float()
        cos_dec = F.cosine_similarity(h_diff.float(), h_dec.float(), dim=-1)
        cos_rej = F.cosine_similarity(h_diff.float(), h_rej.float(), dim=-1) * has_rej
        cos_margin = cos_dec - cos_rej
        cos_tt = F.cosine_similarity(h_diff.float(), h_tt.float(), dim=-1) * has_tt
        dense_invariants = torch.stack([cos_dec, cos_rej, cos_margin, cos_tt], dim=-1)

        ext_scalars = (
            invariant_scalars.to(joint.device).float()
            if invariant_scalars is not None
            else torch.zeros((joint.size(0), 4), dtype=torch.float32, device=joint.device)
        )
        head_features = torch.cat([joint, dense_invariants, ext_scalars], dim=-1)

        relevance_logits = self.relevance_head(head_features)
        alignment_logits = self.alignment_head(head_features)

        temp = self.temperature.clamp(min=0.05, max=10.0)
        relevance_prob = torch.sigmoid(relevance_logits.squeeze(-1) / temp)
        alignment_probs = F.softmax(alignment_logits / temp, dim=-1)

        entropy = -(alignment_probs * (alignment_probs.clamp(min=1e-8)).log()).sum(dim=-1)
        norm_entropy = entropy / math.log(len(ALIGNMENT_LABELS))

        unresolved = (
            unresolved_ratio.to(alignment_probs.device)
            if unresolved_ratio is not None
            else torch.zeros_like(relevance_prob)
        )
        p_violation = alignment_probs[:, 1]
        p_superseding = alignment_probs[:, 2]
        escalation_score = (
            0.55 * p_violation
            + 0.20 * p_superseding
            + 0.15 * norm_entropy
            + 0.10 * unresolved
        ).clamp(min=0.0, max=1.0)

        return {
            "relevance_logits": relevance_logits,
            "alignment_logits": alignment_logits,
            "relevance_prob": relevance_prob,
            "alignment_probs": alignment_probs,
            "escalation_score": escalation_score,
        }

    def decode_decisions(
        self,
        adr_ids: list[str],
        forward_outputs: dict[str, torch.Tensor],
    ) -> list[System1Decision]:
        """Convert batch tensor outputs into typed System1Decision records."""
        rel_list = forward_outputs["relevance_prob"].detach().cpu().tolist()
        align_list = forward_outputs["alignment_probs"].detach().cpu().tolist()
        esc_list = forward_outputs["escalation_score"].detach().cpu().tolist()

        decisions: list[System1Decision] = []
        for adr_id, rel, probs, esc in zip(adr_ids, rel_list, align_list, esc_list):
            prob_map = {
                label: round(float(prob), 6)
                for label, prob in zip(ALIGNMENT_LABELS, probs)
            }
            best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
            decisions.append(
                System1Decision(
                    adr_id=adr_id,
                    relevance=round(float(rel), 6),
                    predicted_alignment=ALIGNMENT_LABELS[best_idx],
                    alignment_probabilities=prob_map,
                    escalation_score=round(float(esc), 6),
                    escalate_to_system2=bool(esc >= self.escalation_threshold),
                )
            )
        return decisions
