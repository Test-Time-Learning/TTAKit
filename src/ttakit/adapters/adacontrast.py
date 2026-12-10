"""AdaContrast: contrastive test-time adaptation.

This is an online, source-free classification implementation of the CVPR 2022
AdaContrast method. The original code also supports offline target-set
labeling; in this harness we use the same ingredients with a streaming memory
queue: EMA key encoder, class-aware MoCo negatives, kNN pseudo-label
refinement, pseudo-label CE, and output diversification.
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    FeatureLogitExtractor,
    backbone_of,
    clone_state,
    configure_for_norm_tta,
    l2_normalize,
    named_tta_params,
    tensor_augment,
)
from .base import TTAMethod


class _FeatureQueue:
    def __init__(self, capacity: int) -> None:
        self.capacity = max(0, int(capacity))
        self.features: torch.Tensor | None = None
        self.probs: torch.Tensor | None = None
        self.labels: torch.Tensor | None = None
        self.ptr = 0
        self.size = 0

    def reset(self) -> None:
        self.features = None
        self.probs = None
        self.labels = None
        self.ptr = 0
        self.size = 0

    def _allocate(
        self,
        features: torch.Tensor,
        probs: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        self.features = features.new_empty((self.capacity, features.shape[-1]))
        self.probs = probs.new_empty((self.capacity, probs.shape[-1]))
        self.labels = labels.new_empty((self.capacity,), dtype=torch.long)

    @torch.no_grad()
    def update(
        self,
        features: torch.Tensor,
        probs: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        if self.capacity <= 0 or features.numel() == 0:
            return
        features = l2_normalize(features.detach(), dim=-1)
        probs = probs.detach()
        labels = labels.detach().long()
        if (
            self.features is None
            or self.features.shape[-1] != features.shape[-1]
            or self.probs is None
            or self.probs.shape[-1] != probs.shape[-1]
        ):
            self._allocate(features, probs, labels)

        assert self.features is not None
        assert self.probs is not None
        assert self.labels is not None
        count = features.shape[0]
        for start in range(0, count, self.capacity):
            chunk_features = features[start:start + self.capacity]
            chunk_probs = probs[start:start + self.capacity]
            chunk_labels = labels[start:start + self.capacity]
            n = chunk_features.shape[0]
            end = self.ptr + n
            if end <= self.capacity:
                sl = slice(self.ptr, end)
                self.features[sl] = chunk_features
                self.probs[sl] = chunk_probs
                self.labels[sl] = chunk_labels
            else:
                first = self.capacity - self.ptr
                self.features[self.ptr:] = chunk_features[:first]
                self.probs[self.ptr:] = chunk_probs[:first]
                self.labels[self.ptr:] = chunk_labels[:first]
                wrap = n - first
                self.features[:wrap] = chunk_features[first:]
                self.probs[:wrap] = chunk_probs[first:]
                self.labels[:wrap] = chunk_labels[first:]
            self.ptr = (self.ptr + n) % self.capacity
            self.size = min(self.capacity, self.size + n)

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.size <= 0 or self.features is None or self.probs is None:
            return None
        assert self.labels is not None
        return (
            self.features[:self.size],
            self.probs[:self.size],
            self.labels[:self.size],
        )


@register_adapter("adacontrast", task_type="classification")
class AdaContrastClassification(TTAMethod):
    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "all"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-4))
        self.momentum = float(config.get("momentum", 0.9))
        self.weight_decay = float(config.get("weight_decay", 1e-4))
        self.nesterov = bool(config.get("nesterov", True))
        self.steps = int(config.get("steps",
                                    config.get("adapt_steps_per_batch", 1)))
        self.moco_momentum = float(config.get("moco_momentum", 0.999))
        self.temperature = float(config.get("temperature", 0.07))
        self.queue_size = int(config.get("queue_size", 16384))
        self.num_neighbors = int(config.get("num_neighbors", 10))
        self.refine_min_queue_size = int(config.get("refine_min_queue_size", 1))
        self.refine_method = config.get("refine_method", "nearest_neighbors")
        self.dist_type = str(config.get("dist_type", "cosine"))
        self.contrast_type = str(config.get("contrast_type", "class_aware"))
        self.ce_sup_type = str(config.get("ce_sup_type", "weak_strong"))
        self.alpha = float(config.get("alpha", 1.0))
        self.beta = float(config.get("beta", 1.0))
        self.eta = float(config.get("eta", 1.0))
        self.param_selector = str(config.get("param_selector",
                                             self.tta_param_selector))
        self.skip_keywords = tuple(config.get("skip_keywords", ()))
        self.strong_aug = str(config.get("strong_aug", "moco_v2"))
        self.hflip_prob = float(config.get("augment_hflip_prob", 0.5))
        self.noise_std = float(config.get("augment_noise_std", 0.0))
        self.translate = int(config.get("augment_translate", 0))
        self._strong_tf = None
        self._strong_tf_hw: tuple[int, int] | None = None
        self.predict_refined = bool(config.get("predict_refined", True))
        if "max_batch_size" in config:
            self.max_batch_size = int(config["max_batch_size"])

        self.backbone = backbone_of(model)
        configure_for_norm_tta(
            self.backbone,
            train_all=(self.param_selector == "all"),
        )
        self._source_state = clone_state(self.backbone)
        self.extractor = FeatureLogitExtractor(model, self.backbone)
        named_params = named_tta_params(
            self.backbone,
            self.param_selector,
            self.skip_keywords,
        )
        if not named_params:
            raise RuntimeError(
                f"AdaContrast found no trainable params for selector "
                f"{self.param_selector!r}."
            )
        for _, param in self.backbone.named_parameters():
            param.requires_grad_(False)
        for _, param in named_params:
            param.requires_grad_(True)
        self.optimizer = torch.optim.SGD(
            [param for _, param in named_params],
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
            nesterov=self.nesterov,
        )
        self._pristine_optimizer_state = copy.deepcopy(self.optimizer.state_dict())

        self.key_encoder = copy.deepcopy(self.backbone)
        self.key_encoder.eval()
        self.key_encoder.requires_grad_(False)
        self.key_extractor = FeatureLogitExtractor(
            _BackboneSource(self.key_encoder),
            self.key_encoder,
        )
        self.queue = _FeatureQueue(self.queue_size)

    def _strong_augment(self, x: torch.Tensor) -> torch.Tensor:
        if self.strong_aug == "moco_v2" and x.ndim == 4:
            return self._moco_v2_augment(x)
        return tensor_augment(
            x,
            hflip_prob=self.hflip_prob,
            noise_std=self.noise_std,
            translate=self.translate,
        )

    def _moco_v2_augment(self, x: torch.Tensor) -> torch.Tensor:
        """MoCo-v2 strong view (the recognised online-corruption AdaContrast
        benchmark uses this): random-resized-crop, colour jitter, grayscale,
        gaussian blur, horizontal flip. Applied in NORMALISED tensor space — the
        geometric / blur / grayscale ops are exact; colour jitter is an
        approximation (the harness hands the adapter already-normalised inputs,
        so we cannot recover the [0,1] pre-normalisation pixels). Batch-level
        random params (q and k get independent draws -> a valid positive pair).
        """
        from torchvision.transforms import v2 as T
        h, w = int(x.shape[-2]), int(x.shape[-1])
        if self._strong_tf is None or self._strong_tf_hw != (h, w):
            ksize = max(3, ((min(h, w) // 10) | 1))   # odd kernel ~10% of side
            self._strong_tf = T.Compose([
                T.RandomResizedCrop(size=(h, w), scale=(0.2, 1.0), antialias=True),
                T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.RandomApply([T.GaussianBlur(kernel_size=ksize, sigma=(0.1, 2.0))], p=0.5),
                T.RandomHorizontalFlip(p=0.5),
            ])
            self._strong_tf_hw = (h, w)
        return self._strong_tf(x)

    @torch.no_grad()
    def _update_key_encoder(self) -> None:
        for key_param, query_param in zip(
            self.key_encoder.parameters(),
            self.backbone.parameters(),
        ):
            key_param.data.mul_(self.moco_momentum).add_(
                query_param.data,
                alpha=1.0 - self.moco_momentum,
            )

    @torch.no_grad()
    def _refine_probs(
        self,
        features: torch.Tensor,
        probs: torch.Tensor,
    ) -> torch.Tensor:
        if self.refine_method is None:
            return probs
        if self.refine_method != "nearest_neighbors":
            raise NotImplementedError(
                f"AdaContrast refine_method={self.refine_method!r} is not supported."
            )
        bank = self.queue.tensors()
        if bank is None or self.queue.size < self.refine_min_queue_size:
            return probs
        bank_features, bank_probs, _ = bank
        k = min(self.num_neighbors, bank_features.shape[0])
        if k <= 0:
            return probs
        if self.dist_type == "cosine":
            scores = l2_normalize(features, dim=-1).matmul(bank_features.t())
            idx = scores.topk(k=k, dim=-1, largest=True).indices
        elif self.dist_type == "euclidean":
            distances = torch.cdist(features.float(), bank_features.float())
            idx = distances.topk(k=k, dim=-1, largest=False).indices
        else:
            raise NotImplementedError(
                f"AdaContrast dist_type={self.dist_type!r} is not supported."
            )
        return bank_probs[idx].mean(dim=1)

    def _instance_loss(
        self,
        query_features: torch.Tensor,
        key_features: torch.Tensor,
        pseudo_labels: torch.Tensor,
    ) -> torch.Tensor:
        bank = self.queue.tensors()
        if bank is None:
            return query_features.new_zeros(())
        bank_features, _, bank_labels = bank
        q = l2_normalize(query_features, dim=-1)
        k = l2_normalize(key_features.detach(), dim=-1)
        l_pos = (q * k).sum(dim=-1, keepdim=True)
        l_neg = q.matmul(bank_features.t())
        if self.contrast_type == "class_aware":
            same_class = pseudo_labels.view(-1, 1) == bank_labels.view(1, -1)
            l_neg = l_neg.masked_fill(same_class, -torch.inf)
        elif self.contrast_type != "all":
            raise NotImplementedError(
                f"AdaContrast contrast_type={self.contrast_type!r} is not supported."
            )
        logits = torch.cat([l_pos, l_neg], dim=1) / max(self.temperature, 1e-6)
        targets = torch.zeros(
            logits.shape[0],
            device=logits.device,
            dtype=torch.long,
        )
        return F.cross_entropy(logits, targets)

    def _classification_loss(
        self,
        logits_w: torch.Tensor,
        logits_q: torch.Tensor,
        pseudo_labels: torch.Tensor,
    ) -> torch.Tensor:
        if self.ce_sup_type == "weak_weak":
            return F.cross_entropy(logits_w, pseudo_labels)
        if self.ce_sup_type == "weak_strong":
            return F.cross_entropy(logits_q, pseudo_labels)
        if self.ce_sup_type == "weak_all":
            return 0.5 * (
                F.cross_entropy(logits_w, pseudo_labels)
                + F.cross_entropy(logits_q, pseudo_labels)
            )
        raise NotImplementedError(
            f"AdaContrast ce_sup_type={self.ce_sup_type!r} is not supported."
        )

    def _diversification_loss(
        self,
        logits_w: torch.Tensor,
        logits_q: torch.Tensor,
    ) -> torch.Tensor:
        logits = logits_q if self.ce_sup_type == "weak_strong" else logits_w
        probs_mean = torch.softmax(logits, dim=-1).mean(dim=0)
        return (probs_mean * torch.log(probs_mean.clamp_min(1e-8))).sum()

    @torch.no_grad()
    def _enqueue_from_key_encoder(
        self,
        x: torch.Tensor,
        pseudo_labels: torch.Tensor,
    ) -> None:
        logits, features = self.key_extractor(x)
        probs = torch.softmax(logits, dim=-1)
        self.queue.update(features, probs, pseudo_labels)

    def _adapt_once(self, x: torch.Tensor) -> None:
        images_q = self._strong_augment(x)
        images_k = self._strong_augment(x)

        # Pseudo-labels from the MOMENTUM TEACHER (key encoder) on the WEAK view,
        # in the SAME feature space as the memory bank (which is filled from the
        # key encoder). Previously they came from the student/query encoder and
        # were kNN-refined against a key-encoder bank — comparing two drifting
        # spaces on a cold, class-skewed streaming bank, which amplified the
        # model's own majority-class bias (the confirmation-bias collapse). The
        # kNN refinement here is now space-consistent and gated on bank coverage.
        with torch.no_grad():
            logits_w, features_w = self.key_extractor(x)
            probs_w = torch.softmax(logits_w, dim=-1)
            refined_probs = self._refine_probs(features_w, probs_w)
            pseudo_labels = refined_probs.argmax(dim=-1)

        logits_q, features_q = self.extractor(images_q)
        with torch.no_grad():
            _, key_features = self.key_extractor(images_k)

        # Student weak-view logits only when the CE/diversity term needs them
        # (default ce_sup_type='weak_strong' supervises the strong view only).
        if self.ce_sup_type == "weak_strong":
            logits_w_student = logits_q
        else:
            logits_w_student, _ = self.extractor(x)

        loss_cls = self._classification_loss(logits_w_student, logits_q, pseudo_labels)
        loss_ins = self._instance_loss(features_q, key_features, pseudo_labels)
        loss_div = self._diversification_loss(logits_w_student, logits_q)
        loss = self.alpha * loss_cls + self.beta * loss_ins + self.eta * loss_div

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self._update_key_encoder()
        self._enqueue_from_key_encoder(x, pseudo_labels)

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        for _ in range(self.steps):
            self._adapt_once(x)
        with torch.no_grad():
            logits, features = self.extractor(x)
            if self.predict_refined:
                probs = torch.softmax(logits, dim=-1)
                probs = self._refine_probs(features, probs)
                logits = torch.log(probs.clamp_min(1e-8))
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_optimizer_state)
        self.key_encoder.load_state_dict(self._source_state, strict=False)
        self.key_encoder.eval()
        self.key_encoder.requires_grad_(False)
        self.queue.reset()


class _BackboneSource(SourceModel):
    def __init__(self, backbone: nn.Module):
        spec = type("_Spec", (), {"num_classes": 0})()
        super().__init__(spec)  # type: ignore[arg-type]
        self.backbone = backbone

    def forward(self, x: torch.Tensor):
        return self.backbone(x)

    def preprocess(self, raw_inputs: Any) -> torch.Tensor:
        return raw_inputs

    def tta_params(self, selector: str):
        return iter(())
