"""Proper scoring rules, Expected Calibration Error (ECE), and temperature scaling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibratedSystem1Loss(nn.Module):
    """Composite loss combining focal classification loss, relevance BCE, and Brier penalty."""

    def __init__(
        self,
        gamma: float = 1.5,
        brier_weight: float = 0.35,
        relevance_weight: float = 0.40,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.brier_weight = brier_weight
        self.relevance_weight = relevance_weight
        self.register_buffer(
            "class_weights",
            class_weights if class_weights is not None else torch.tensor([1.0, 1.2, 1.1, 1.0]),
        )

    def forward(
        self,
        alignment_logits: torch.Tensor,
        relevance_logits: torch.Tensor,
        alignment_targets: torch.Tensor,
        relevance_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute composite calibrated loss for one training batch."""
        log_probs = F.log_softmax(alignment_logits, dim=-1)
        probs = log_probs.exp()

        target_probs = probs.gather(dim=-1, index=alignment_targets.unsqueeze(-1)).squeeze(-1)
        target_log_probs = log_probs.gather(dim=-1, index=alignment_targets.unsqueeze(-1)).squeeze(-1)
        weights = self.class_weights.to(alignment_logits.device)[alignment_targets]
        focal_loss = (-weights * ((1.0 - target_probs) ** self.gamma) * target_log_probs).mean()

        one_hot = F.one_hot(alignment_targets, num_classes=alignment_logits.size(-1)).float()
        brier_loss = ((probs - one_hot) ** 2).sum(dim=-1).mean()

        relevance_loss = F.binary_cross_entropy_with_logits(
            relevance_logits.squeeze(-1),
            relevance_targets.float(),
        )

        return focal_loss + self.brier_weight * brier_loss + self.relevance_weight * relevance_loss


def compute_brier_score(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute mean multi-class Brier score across predictions."""
    one_hot = F.one_hot(targets, num_classes=probs.size(-1)).float().to(probs.device)
    score = ((probs - one_hot) ** 2).sum(dim=-1).mean().item()
    return float(score)


def compute_ece(probs: torch.Tensor, targets: torch.Tensor, num_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    confidences, predictions = probs.max(dim=-1)
    accuracies = predictions.eq(targets.to(probs.device)).float()

    ece = 0.0
    boundaries = torch.linspace(0.0, 1.0, steps=num_bins + 1, device=probs.device)
    for idx in range(num_bins):
        low = boundaries[idx]
        high = boundaries[idx + 1]
        in_bin = (confidences > low) & (confidences <= high) if idx > 0 else (confidences >= low) & (confidences <= high)
        prop = in_bin.float().mean().item()
        if prop > 0.0:
            avg_conf = confidences[in_bin].mean().item()
            avg_acc = accuracies[in_bin].mean().item()
            ece += abs(avg_acc - avg_conf) * prop
    return float(ece)


def fit_temperature(
    alignment_logits: torch.Tensor,
    alignment_targets: torch.Tensor,
    max_iter: int = 50,
) -> float:
    """Fit post-hoc scalar temperature T > 0 to minimize NLL plus Brier score on held-out logits."""
    device = alignment_logits.device
    detached_logits = alignment_logits.detach()
    targets = alignment_targets.detach().to(device)

    log_temp = nn.Parameter(torch.zeros(1, device=device))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temp.exp().clamp(min=0.05, max=10.0)
        scaled = detached_logits / temperature
        nll = F.cross_entropy(scaled, targets)
        probs = F.softmax(scaled, dim=-1)
        one_hot = F.one_hot(targets, num_classes=scaled.size(-1)).float()
        brier = ((probs - one_hot) ** 2).sum(dim=-1).mean()
        loss = nll + 0.25 * brier
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted = float(log_temp.detach().exp().clamp(min=0.05, max=10.0).item())
    return fitted
