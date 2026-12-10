"""Loss functions for imbalanced skin lesion classification."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedFocalLoss(nn.Module):
    """Logit-Adjusted Cross-Entropy combined with Focal modulation for long-tail classes."""

    def __init__(
        self,
        class_counts: Sequence[int],
        tau: float = 1.0,
        gamma: float = 1.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        priors = counts / counts.sum().clamp_min(1.0)
        logit_adj = float(tau) * torch.log(priors.clamp_min(1e-12))
        self.register_buffer("logit_adj", logit_adj)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adj_logits = logits + self.logit_adj.to(dtype=logits.dtype)
        ce = F.cross_entropy(
            adj_logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if self.gamma <= 0.0:
            return ce.mean()
        with torch.no_grad():
            pt = torch.exp(-F.cross_entropy(adj_logits, targets, reduction="none"))
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce).mean()


def build_loss(loss_cfg: dict[str, Any], train_class_counts: Sequence[int]) -> nn.Module:
    """Build classification loss from config and train-only class counts."""
    name = str(loss_cfg.get("name", "ce")).lower()
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))

    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if name == "weighted_ce":
        counts = torch.as_tensor(train_class_counts, dtype=torch.float32).clamp_min(1.0)
        weights = counts.sum() / (len(counts) * counts)
        weights = weights / weights.mean()
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

    if name == "logit_adjusted_focal":
        return LogitAdjustedFocalLoss(
            class_counts=train_class_counts,
            tau=float(loss_cfg.get("tau", 1.0)),
            gamma=float(loss_cfg.get("gamma", 1.5)),
            label_smoothing=label_smoothing,
        )

    raise ValueError(f"Unsupported loss name: {name}")
