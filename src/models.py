"""Model architectures for HAM10000 baselines, proposed gated fusion, and ablations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn


def _apply_modality_dropout(
    meta: torch.Tensor,
    meta_mask: torch.Tensor,
    unknown_meta_vec: torch.Tensor,
    modality_dropout_p: float,
    is_training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly mask full or partial metadata fields during training."""
    if not is_training or modality_dropout_p <= 0.0:
        return meta, meta_mask

    bsz = meta.size(0)
    device = meta.device
    drop_sample = torch.rand(bsz, device=device) < modality_dropout_p
    if not torch.any(drop_sample):
        return meta, meta_mask

    meta = meta.clone()
    meta_mask = meta_mask.clone()
    unk = unknown_meta_vec.to(device=device, dtype=meta.dtype)

    # 50% of dropped samples lose all metadata; 50% lose a random subset of fields.
    drop_all_mask = drop_sample & (torch.rand(bsz, device=device) < 0.5)
    if torch.any(drop_all_mask):
        meta[drop_all_mask] = unk
        meta_mask[drop_all_mask] = 0.0

    partial_mask = drop_sample & (~drop_all_mask)
    if torch.any(partial_mask):
        field_drop = torch.rand((bsz, 3), device=device) < 0.5
        none_dropped = ~torch.any(field_drop, dim=1)
        if torch.any(none_dropped & partial_mask):
            rand_col = torch.randint(0, 3, (bsz,), device=device)
            field_drop[torch.arange(bsz, device=device), rand_col] = True

        age_drop = partial_mask & field_drop[:, 0]
        if torch.any(age_drop):
            meta[age_drop, 0] = 0.0
            meta[age_drop, 1] = 1.0
            meta_mask[age_drop, 0] = 0.0

        for col in (1, 2):
            col_drop = partial_mask & field_drop[:, col]
            if torch.any(col_drop):
                meta_mask[col_drop, col] = 0.0

    return meta, meta_mask


class ImageOnlyNet(nn.Module):
    """Image-only classifier wrapping a timm backbone (Baselines B1 & B2)."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        num_classes: int = 7,
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )

    def forward(
        self,
        image: torch.Tensor,
        meta: torch.Tensor | None = None,
        meta_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits = self.backbone(image)
        return {"logits": logits}


class NaiveConcatFusionNet(nn.Module):
    """Late concatenation fusion of visual backbone features and metadata MLP (Baseline B3)."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        meta_dim: int = 20,
        meta_hidden: int = 64,
        num_classes: int = 7,
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.visual_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
        )
        feat_dim = int(self.visual_encoder.num_features)

        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(meta_hidden, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(feat_dim + meta_hidden, num_classes),
        )

    def forward(
        self,
        image: torch.Tensor,
        meta: torch.Tensor,
        meta_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        v = self.visual_encoder(image)
        m = self.meta_mlp(meta)
        logits = self.classifier(torch.cat([v, m], dim=1))
        return {"logits": logits}


class ReliabilityGatedFusionNet(nn.Module):
    """Proposed Reliability-Aware Metadata-Guided FiLM Fusion with Modality Dropout (P1 & A1-A3)."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        meta_dim: int = 20,
        meta_hidden: int = 64,
        num_classes: int = 7,
        pretrained: bool = True,
        drop_rate: float = 0.2,
        modality_dropout_p: float = 0.3,
        use_reliability_gate: bool = True,
        aux_visual_weight: float = 0.3,
        unknown_meta_vec: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.visual_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
        )
        feat_dim = int(self.visual_encoder.num_features)
        self.feat_dim = feat_dim
        self.modality_dropout_p = float(modality_dropout_p)
        self.use_reliability_gate = bool(use_reliability_gate)
        self.aux_visual_weight = float(aux_visual_weight)

        if unknown_meta_vec is None:
            unk_tensor = torch.zeros(meta_dim, dtype=torch.float32)
        else:
            unk_tensor = torch.as_tensor(unknown_meta_vec, dtype=torch.float32).clone()
        self.register_buffer("unknown_meta_vec", unk_tensor)

        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim + 3, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(meta_hidden, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
        )
        self.film_proj = nn.Linear(meta_hidden, 2 * feat_dim)

        if self.use_reliability_gate:
            gate_hidden = max(32, feat_dim // 4)
            self.gate_net = nn.Sequential(
                nn.Linear(feat_dim + meta_hidden + 3, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, feat_dim),
                nn.Sigmoid(),
            )
        else:
            self.gate_net = None

        self.classifier = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(feat_dim, num_classes),
        )
        self.aux_visual_head = (
            nn.Linear(feat_dim, num_classes) if self.aux_visual_weight > 0.0 else None
        )

    def _apply_modality_dropout(
        self, meta: torch.Tensor, meta_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _apply_modality_dropout(
            meta=meta,
            meta_mask=meta_mask,
            unknown_meta_vec=self.unknown_meta_vec,
            modality_dropout_p=self.modality_dropout_p,
            is_training=self.training,
        )

    def forward(
        self,
        image: torch.Tensor,
        meta: torch.Tensor,
        meta_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if meta_mask is None:
            meta_mask = torch.ones((meta.size(0), 3), device=meta.device, dtype=meta.dtype)

        v = self.visual_encoder(image)
        meta_in, mask_in = self._apply_modality_dropout(meta, meta_mask)

        m = self.meta_encoder(torch.cat([meta_in, mask_in], dim=1))
        gamma_beta = self.film_proj(m)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        v_mod = v * (1.0 + torch.tanh(gamma)) + beta

        if self.use_reliability_gate and self.gate_net is not None:
            g = self.gate_net(torch.cat([v, m, mask_in], dim=1))
            has_any_meta = (mask_in.sum(dim=1, keepdim=True) > 0.0).to(dtype=g.dtype)
            g = g * has_any_meta
            v_fused = v + g * (v_mod - v)
            gate_mean = g.mean()
        else:
            v_fused = v_mod
            gate_mean = torch.ones((), device=v.device, dtype=v.dtype)

        logits = self.classifier(v_fused)
        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "gate_mean": gate_mean,
        }
        if self.aux_visual_head is not None:
            out["aux_logits"] = self.aux_visual_head(v)
        return out


class DecoupledUncertaintyGatedNet(nn.Module):
    """V2 Proposed: Decoupled Uncertainty-Gated Clinical Prior Fusion (P2)."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        meta_dim: int = 20,
        meta_hidden: int = 32,
        meta_drop: float = 0.4,
        num_classes: int = 7,
        pretrained: bool = True,
        drop_rate: float = 0.2,
        modality_dropout_p: float = 0.3,
        unknown_meta_vec: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.modality_dropout_p = float(modality_dropout_p)

        self.visual_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=self.num_classes,
            drop_rate=drop_rate,
        )

        if unknown_meta_vec is None:
            unk_tensor = torch.zeros(meta_dim, dtype=torch.float32)
        else:
            unk_tensor = torch.as_tensor(unknown_meta_vec, dtype=torch.float32).clone()
        self.register_buffer("unknown_meta_vec", unk_tensor)

        self.meta_prior_net = nn.Sequential(
            nn.Linear(meta_dim + 3, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
            nn.Dropout(meta_drop),
            nn.Linear(meta_hidden, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
            nn.Dropout(meta_drop),
            nn.Linear(meta_hidden, self.num_classes),
        )

        # 6 scalar calibration parameters for uncertainty-aware residual fusion.
        self.gate_w_u = nn.Parameter(torch.tensor(2.0))
        self.gate_w_mask = nn.Parameter(torch.full((3,), 0.3))
        self.gate_bias = nn.Parameter(torch.tensor(-2.0))
        self.raw_alpha = nn.Parameter(torch.tensor(-1.0))

    def fuse_logits(
        self,
        vis_logits: torch.Tensor,
        meta_logits: torch.Tensor,
        meta_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse visual and metadata logits gated by visual entropy and metadata presence."""
        probs = torch.softmax(vis_logits.detach().float(), dim=1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1, keepdim=True)
        u = entropy / math.log(max(2, self.num_classes))

        has_any_meta = (meta_mask.sum(dim=1, keepdim=True) > 0.0).to(dtype=vis_logits.dtype)
        gate_logit = (
            self.gate_w_u * u.to(dtype=vis_logits.dtype)
            + (meta_mask * self.gate_w_mask).sum(dim=1, keepdim=True)
            + self.gate_bias
        )
        g = torch.sigmoid(gate_logit) * has_any_meta
        alpha = torch.sigmoid(self.raw_alpha)
        eff_gate = alpha * g
        fused_logits = vis_logits.detach() + eff_gate * meta_logits.detach()
        return fused_logits, eff_gate

    def forward(
        self,
        image: torch.Tensor,
        meta: torch.Tensor,
        meta_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if meta_mask is None:
            meta_mask = torch.ones((meta.size(0), 3), device=meta.device, dtype=meta.dtype)

        vis_logits = self.visual_encoder(image)
        meta_in, mask_in = _apply_modality_dropout(
            meta=meta,
            meta_mask=meta_mask,
            unknown_meta_vec=self.unknown_meta_vec,
            modality_dropout_p=self.modality_dropout_p,
            is_training=self.training,
        )
        meta_logits = self.meta_prior_net(torch.cat([meta_in, mask_in], dim=1))
        fused_logits, eff_gate = self.fuse_logits(vis_logits, meta_logits, mask_in)
        return {
            "logits": fused_logits,
            "vis_logits": vis_logits,
            "meta_logits": meta_logits,
            "gate_mean": eff_gate.mean(),
        }


def build_model(
    model_cfg: dict[str, Any],
    meta_dim: int,
    unknown_meta_vec: np.ndarray | None = None,
) -> nn.Module:
    """Instantiate model architecture from config."""
    arch = str(model_cfg.get("arch", "image_only")).lower()
    backbone = str(model_cfg.get("backbone", "convnext_tiny"))
    num_classes = int(model_cfg.get("num_classes", 7))
    pretrained = bool(model_cfg.get("pretrained", True))
    drop_rate = float(model_cfg.get("drop_rate", 0.2))

    if arch == "image_only":
        return ImageOnlyNet(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
        )

    if arch == "naive_concat":
        return NaiveConcatFusionNet(
            backbone=backbone,
            meta_dim=meta_dim,
            meta_hidden=int(model_cfg.get("meta_hidden", 64)),
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
        )

    if arch == "reliability_gated":
        return ReliabilityGatedFusionNet(
            backbone=backbone,
            meta_dim=meta_dim,
            meta_hidden=int(model_cfg.get("meta_hidden", 64)),
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
            modality_dropout_p=float(model_cfg.get("modality_dropout_p", 0.3)),
            use_reliability_gate=bool(model_cfg.get("use_reliability_gate", True)),
            aux_visual_weight=float(model_cfg.get("aux_visual_weight", 0.3)),
            unknown_meta_vec=unknown_meta_vec,
        )

    if arch == "decoupled_ugf":
        return DecoupledUncertaintyGatedNet(
            backbone=backbone,
            meta_dim=meta_dim,
            meta_hidden=int(model_cfg.get("meta_hidden", 32)),
            meta_drop=float(model_cfg.get("meta_drop", 0.4)),
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
            modality_dropout_p=float(model_cfg.get("modality_dropout_p", 0.3)),
            unknown_meta_vec=unknown_meta_vec,
        )

    raise ValueError(f"Unsupported model arch: {arch}")
