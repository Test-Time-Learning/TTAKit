"""DIGA: Dynamically-Instance-Guided Adaptation for semantic segmentation.

Wang et al., CVPR 2023 ("Dynamically Instance-Guided Adaptation: A Backward-free
Approach for Test-Time Domain Adaptive Semantic Segmentation"). DIGA is a
*backward-free* segmentation-native method built from two cooperating modules:

  * **DAM** — Distribution Adaptation Module. Per-instance it re-normalizes every
    BatchNorm layer with a convex mix of the stored *source* running statistics
    and the current sample's batch statistics, ``stat = (1-λ)·src + λ·batch``.
    This shifts the feature distribution toward the test instance without ever
    overwriting the source stats (so it is purely a forward-time transform).
  * **SAM** — Semantic Adaptation Module. It maintains an EMA bank of class
    *prototypes* in the segmentation head's penultimate feature space, builds a
    non-parametric prototype classifier (cosine similarity → logits), and fuses
    its softmax with the model's own softmax. Prototypes are updated online from
    the model's high-confidence pixels — no labels, no gradients.

Neither module backpropagates, which is exactly why DIGA is fast enough for
real-time segmentation TTA. ``requires_gradient = False``.

Architecture note: DAM is BatchNorm-specific by construction. SegFormer (our
ADE20K / Cityscapes source models) normalizes with LayerNorm, which already
normalizes per-instance, so DAM finds no BN layers there and only SAM runs —
this is the honest, faithful behavior, not a bug. On BN-based segmenters both
modules engage. SAM works on any head exposing a final ``nn.Conv2d`` classifier.

----

DIGA(CVPR 2023):面向语义分割的"无反向传播"测试时自适应。两个协作模块:
DAM 逐实例地用"源 running 统计与当前 batch 统计的凸组合"重归一化每个 BN 层
(不覆盖源统计,纯前向变换);SAM 在分割头倒数第二层特征空间维护 EMA 类原型,
用余弦相似度构成非参数原型分类器,与模型 softmax 融合,原型由高置信像素在线
更新。两者皆不反传 → 快。SegFormer 为 LayerNorm,DAM 无 BN 可作用,仅 SAM
生效(忠实行为,非缺陷);BN 分割器上两模块都启用。
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import SegmentationPrediction
from ._common import backbone_of, l2_normalize
from .base import TTAMethod


@register_adapter("diga", task_type="segmentation")
class DIGASegmentation(TTAMethod):
    task_type = "segmentation"
    is_online = True
    requires_gradient = False
    requires_source_data = False
    tta_param_selector = "none"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        # DAM: weight on the *current instance* statistics (λ). 0 → pure source
        # (no adaptation), 1 → pure batch stats (TENT/AdaBN-like).
        self.dam_lambda = float(config.get("dam_lambda", 0.1))
        # SAM: prototype EMA update rate, confidence gate, fusion weight, and the
        # temperature scaling the cosine-similarity prototype logits.
        self.proto_momentum = float(config.get("proto_momentum", 0.9))
        self.conf_threshold = float(config.get("conf_threshold", 0.9))
        self.fusion_alpha = float(config.get("fusion_alpha", 0.5))
        self.proto_temp = float(config.get("proto_temp", 0.1))
        self.num_classes = int(config.get("num_classes",
                                          getattr(model.spec, "num_classes", 0)))

        self.backbone = backbone_of(model)
        self.backbone.eval()
        self.backbone.requires_grad_(False)

        # --- DAM wiring: hook every BatchNorm, stash pristine source stats. ---
        self._dam_handles: list = []
        self._dam_layers: list[nn.Module] = []
        for module in self.backbone.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if module.running_mean is None or module.running_var is None:
                    continue
                module._diga_src_mean = module.running_mean.detach().clone()
                module._diga_src_var = module.running_var.detach().clone()
                self._dam_handles.append(
                    module.register_forward_hook(self._make_dam_hook(module))
                )
                self._dam_layers.append(module)

        # --- SAM wiring: capture the input feature of the last Conv2d head. ---
        self._feat: Optional[torch.Tensor] = None
        self._classifier = self._find_last_conv(self.backbone)
        self._sam_handle = None
        if self._classifier is not None:
            self._sam_handle = self._classifier.register_forward_pre_hook(
                self._sam_feat_hook
            )
        # Prototype bank (C, D) lazily sized on first feature; per-class seen mask.
        self._protos: Optional[torch.Tensor] = None
        self._proto_seen: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ DAM
    def _make_dam_hook(self, module: nn.Module):
        lam = self.dam_lambda

        def hook(mod: nn.Module, inputs, output):
            if lam <= 0.0:
                return output
            x = inputs[0]
            dims = (0,) + tuple(range(2, x.ndim))  # (N, *spatial)
            batch_mean = x.mean(dims)
            batch_var = x.var(dims, unbiased=False)
            mean = (1.0 - lam) * mod._diga_src_mean + lam * batch_mean
            var = (1.0 - lam) * mod._diga_src_var + lam * batch_var
            shape = [1, x.shape[1]] + [1] * (x.ndim - 2)
            x_norm = (x - mean.reshape(shape)) / torch.sqrt(var.reshape(shape) + mod.eps)
            if mod.weight is not None:
                x_norm = x_norm * mod.weight.reshape(shape)
            if mod.bias is not None:
                x_norm = x_norm + mod.bias.reshape(shape)
            return x_norm

        return hook

    # ------------------------------------------------------------------ SAM
    @staticmethod
    def _find_last_conv(module: nn.Module) -> Optional[nn.Conv2d]:
        found: Optional[nn.Conv2d] = None
        for child in module.modules():
            if isinstance(child, nn.Conv2d):
                found = child
        return found

    def _sam_feat_hook(self, module: nn.Module, inputs) -> None:
        self._feat = inputs[0] if inputs else None

    @torch.no_grad()
    def _sam_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Update prototypes from confident pixels and return prototype logits
        at ``logits`` resolution. No-op (returns logits) if no feature captured.
        """
        feat = self._feat
        if feat is None or feat.ndim != 4:
            return logits
        b, d, fh, fw = feat.shape
        c = logits.shape[1]
        if self._protos is None:
            self._protos = torch.zeros(c, d, device=feat.device, dtype=feat.dtype)
            self._proto_seen = torch.zeros(c, dtype=torch.bool, device=feat.device)

        feat_n = l2_normalize(feat, dim=1)                      # (B, D, fh, fw)
        # Model pseudo labels + confidence at feature resolution.
        probs = logits.softmax(dim=1)
        if probs.shape[-2:] != (fh, fw):
            probs = F.interpolate(probs, size=(fh, fw), mode="bilinear",
                                  align_corners=False)
        conf, pseudo = probs.max(dim=1)                         # (B, fh, fw)

        flat_feat = feat_n.permute(0, 2, 3, 1).reshape(-1, d)   # (N, D)
        flat_pseudo = pseudo.reshape(-1)                        # (N,)
        flat_conf = conf.reshape(-1)
        keep = flat_conf >= self.conf_threshold
        if bool(keep.any()):
            kf, kp = flat_feat[keep], flat_pseudo[keep]
            for cls in torch.unique(kp):
                ci = int(cls)
                mean_feat = kf[kp == cls].mean(dim=0)
                mean_feat = l2_normalize(mean_feat, dim=0)
                if bool(self._proto_seen[ci]):
                    upd = (self.proto_momentum * self._protos[ci]
                           + (1.0 - self.proto_momentum) * mean_feat)
                    self._protos[ci] = l2_normalize(upd, dim=0)
                else:
                    self._protos[ci] = mean_feat
                    self._proto_seen[ci] = True

        # Prototype classifier: cosine(feature, prototype) / temperature.
        protos_n = l2_normalize(self._protos, dim=1)            # (C, D)
        sim = torch.einsum("bdhw,cd->bchw", feat_n, protos_n)   # (B, C, fh, fw)
        proto_logits = sim / max(self.proto_temp, 1e-6)
        # Classes never seen get a large negative logit so they can't win.
        unseen = ~self._proto_seen
        if bool(unseen.any()):
            proto_logits[:, unseen] = -1e4
        if proto_logits.shape[-2:] != logits.shape[-2:]:
            proto_logits = F.interpolate(proto_logits, size=logits.shape[-2:],
                                         mode="bilinear", align_corners=False)
        return proto_logits

    # -------------------------------------------------------------- predict
    @torch.no_grad()
    def adapt_and_predict(self, x: torch.Tensor) -> SegmentationPrediction:
        self._feat = None
        logits = self.model(x)                                  # (B, C, H, W), DAM applied
        proto_logits = self._sam_logits(logits)
        if proto_logits is logits or self.fusion_alpha <= 0.0:
            fused = logits.softmax(dim=1)
        else:
            fused = ((1.0 - self.fusion_alpha) * logits.softmax(dim=1)
                     + self.fusion_alpha * proto_logits.softmax(dim=1))
        return SegmentationPrediction(class_map=fused.argmax(dim=1).detach())

    def reset(self) -> None:
        # DAM never mutates model state (it reads pristine source stats), so a
        # reset only needs to clear the online prototype bank.
        self._protos = None
        self._proto_seen = None
        self._feat = None
