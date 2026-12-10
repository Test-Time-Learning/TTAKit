"""ODS: Test-Time Adaptation in the Presence of Open-World Data Shift.

Zhou et al., ICML 2023 (oral).  https://proceedings.mlr.press/v202/zhou23e.html
Official release: https://www.lamda.nju.edu.cn/code_ODS.ashx

ODS targets *open-world* data shift — covariate shift AND label-distribution
shift happening at the same time during test — by decoupling the two and
handling each with a dedicated mechanism:

  Label-shift refinement  (inference, no grad)
    The frozen source model's class posteriors are smoothed over a feature
    graph (LAME / Laplacian optimization; see `_ods_lame`, a faithful port of
    the released `LAME_optimize`) and then fused with the *adapted* model's
    softmax through a geometric mean:

        p(x) ∝ sqrt( softmax(f_adapt(x)) · LAME(softmax(f_source(x)), feats) )

    The (renormalized) fused distribution is the prediction.  The LAME term
    propagates label-balanced structure across the feature graph, countering
    the source label prior; the geometric mean keeps the adapted model's
    covariate-shift gains.

  Covariate-shift adaptation  (update, grad)
    A global-capacity, class-balanced reservoir memory feeds class-reweighted
    entropy minimization over the BN affine params.  Each memory sample is
    weighted by (1 − p̂(y) + 0.1) where p̂(y) is the running predicted-label
    distribution, so classes that are rare under the current label shift are
    up-weighted and not starved during adaptation.

Defaults follow the official CIFAR config (Adam, lr 1e-4, learnt BN stats with
momentum 0.01, queue/capacity 64, knn 5).
"""
from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Any, Optional

import numpy as np
import torch
from torch import nn

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import (
    NORM_LAYERS,
    FeatureLogitExtractor,
    backbone_of,
    clone_state,
    softmax_entropy_per_sample,
)
from .base import TTAMethod
from .note import _IABN, _replace_bn_with_iabn

# Attributes stashed on the (seed-shared) SourceModel. The orchestrator reuses
# one SourceModel across seeds and adapters mutate the backbone in place, so the
# frozen source replica and the pristine configured weights are built once (on
# the first seed) and reused/restored on later seeds.
_PRISTINE_ATTR = "_ods_pristine_source_state"
_BASE_ATTR = "_ods_frozen_base_model"


def _ods_lame(base_probs: torch.Tensor, feats: torch.Tensor, *, knn: int,
              max_steps: int, tol: float, affinity: str = "rbf") -> torch.Tensor:
    """ODS LAME refinement (port of the released `LAME_optimize`).

    `affinity="rbf"` is the faithful CIFAR-10 setting: a dense rbf kernel whose
    diagonal (self-affinity = 1) is *kept* — zeroing it (as the standalone LAME
    adapter does) turns the update into pure neighbour-smoothing. The dense
    kernel over-mixes once many classes are active per batch (CIFAR-100 /
    ImageNet), collapsing accuracy. `affinity="knn"` uses a sparse k-NN graph
    (each sample connected only to its k nearest neighbours), which bounds the
    smoothing and keeps the refinement stable in larger label spaces.
    """
    n = feats.shape[0]
    if n <= 1:
        return base_probs
    feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
    dist = torch.cdist(feats, feats, p=2)
    k = min(max(1, knn), n)
    if affinity == "knn":
        idx = dist.topk(k + 1, dim=-1, largest=False).indices[:, 1:]
        kernel = torch.zeros_like(dist)
        kernel.scatter_(dim=-1, index=idx, value=1.0)
    else:
        sigma = dist.topk(k, dim=-1, largest=False).values[:, -1].mean().clamp_min(1e-6)
        kernel = torch.exp(-dist.pow(2) / (2.0 * sigma.pow(2)))  # diagonal kept
    kernel = 0.5 * (kernel + kernel.t())
    unary = -torch.log(base_probs.clamp_min(1e-10))
    y = base_probs
    old_e: torch.Tensor | None = None
    for _ in range(max_steps):
        pairwise = kernel.matmul(y)
        y = torch.softmax(-unary + pairwise, dim=-1)
        energy = (unary * y - pairwise * y + y * torch.log(y.clamp_min(1e-20))).sum()
        if old_e is not None and bool(torch.abs(energy - old_e)
                                      <= tol * torch.abs(old_e).clamp_min(1.0)):
            break
        old_e = energy
    return y


def _hookless_deepcopy(module: nn.Module) -> nn.Module:
    """deepcopy a module after temporarily detaching all forward/backward hooks.

    The orchestrator reuses one SourceModel across seeds, so by seed >0 the
    backbone may carry a previous adapter's forward-pre-hook (e.g. a feature
    extractor) whose captured activation is a non-leaf tensor — and torch
    refuses to deepcopy non-leaf tensors. Stripping hooks for the copy sidesteps
    that; the originals are restored afterwards so the live backbone is intact.
    """
    saved = []
    for m in module.modules():
        saved.append((m, m._forward_pre_hooks, m._forward_hooks,
                      m._backward_hooks))
        m._forward_pre_hooks = OrderedDict()
        m._forward_hooks = OrderedDict()
        m._backward_hooks = OrderedDict()
    try:
        return copy.deepcopy(module)
    finally:
        for m, pre, fwd, bwd in saved:
            m._forward_pre_hooks = pre
            m._forward_hooks = fwd
            m._backward_hooks = bwd


# ---------------------------------------------------------------------------
# Class-balanced reservoir memory
# ---------------------------------------------------------------------------

class _BalancedReservoir:
    """Global-capacity, class-balanced reservoir (ODS `storage_sample`).

    Unlike NOTE's per-class fixed slots, ODS keeps a single pool of fixed
    total capacity.  On overflow a new sample evicts a random member of
    whichever class is *currently most populated* — unless the new sample's
    own class is already the most populated, in which case it competes via
    in-class reservoir sampling.  The net effect pushes the pool toward a
    uniform class distribution regardless of the (label-shifted) stream.
    """

    def __init__(self, capacity: int, num_classes: int,
                 rng: np.random.Generator):
        self.capacity = max(1, capacity)
        self.num_classes = num_classes
        self.rng = rng
        self.samples: list[torch.Tensor] = []
        self.labels: list[int] = []
        self.positions: list[list[int]] = [[] for _ in range(num_classes)]
        self.seen: list[int] = [0] * num_classes

    def add(self, x: torch.Tensor, label: int) -> None:
        y = max(0, min(self.num_classes - 1, int(label)))
        self.seen[y] += 1
        if len(self.samples) < self.capacity:
            self.samples.append(x.detach().cpu())
            self.labels.append(y)
            self.positions[y].append(len(self.samples) - 1)
            return

        sizes = [len(p) for p in self.positions]
        mx = max(sizes)
        max_classes = [c for c in range(self.num_classes) if sizes[c] == mx]
        if y not in max_classes:
            # Evict from an over-represented class to make room for a rarer one.
            rep_cls = int(self.rng.choice(max_classes))
            slot = self.positions[rep_cls]
            rep_pos = slot.pop(int(self.rng.integers(len(slot))))
            self.samples[rep_pos] = x.detach().cpu()
            self.labels[rep_pos] = y
            self.positions[y].append(rep_pos)
        else:
            # Same (already-max) class: reservoir replacement in place.
            idx = int(self.rng.integers(self.seen[y]))
            if idx >= sizes[y]:
                return
            rep_pos = self.positions[y][idx]
            self.samples[rep_pos] = x.detach().cpu()
            self.labels[rep_pos] = y

    def all(self, device: torch.device
            ) -> Optional[tuple[torch.Tensor, list[int]]]:
        """Return the entire pool (images on `device`, labels) or None."""
        if not self.samples:
            return None
        return torch.stack(self.samples).to(device), list(self.labels)

    def sample(self, n: int, device: torch.device
               ) -> Optional[tuple[torch.Tensor, list[int]]]:
        """Return ≤n samples drawn balanced across populated classes.

        Decouples per-step forward cost from storage capacity so the method
        stays tractable when the balanced pool is large (e.g. ImageNet). With
        no cap (`replay_size` unset) the adapter uses `all()` instead, which is
        the exact official behaviour.
        """
        if not self.samples:
            return None
        populated = [idxs for idxs in self.positions if idxs]
        if not populated:
            picked = list(range(len(self.samples)))
        else:
            per = max(1, n // len(populated))
            picked = []
            for idxs in populated:
                k = min(per, len(idxs))
                picked.extend(
                    int(j) for j in self.rng.choice(idxs, size=k, replace=False)
                )
        if len(picked) > n:
            picked = [
                int(j) for j in self.rng.choice(picked, size=n, replace=False)
            ]
        xs = torch.stack([self.samples[j] for j in picked]).to(device)
        ys = [self.labels[j] for j in picked]
        return xs, ys

    def reset(self) -> None:
        self.samples = []
        self.labels = []
        self.positions = [[] for _ in range(self.num_classes)]
        self.seen = [0] * self.num_classes


# ---------------------------------------------------------------------------
# Predicted-label distribution queue
# ---------------------------------------------------------------------------

class _LabelQueue:
    """Sliding window over recent predicted labels → running class prior.

    Stores `label + 1` so that 0 marks an empty slot; `distribution()` drops
    that bin.  Capacity defaults to the memory capacity (matching the release).
    """

    def __init__(self, num_classes: int, capacity: int):
        self.num_classes = num_classes
        self.capacity = max(1, capacity)
        self.buf = torch.zeros(self.capacity)
        self.ptr = 0

    def update(self, labels: torch.Tensor) -> None:
        vals = labels.detach().cpu().float() + 1.0
        n = vals.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            self.buf[:] = vals[-self.capacity:]
            self.ptr = 0
            return
        if self.ptr + n > self.capacity:
            rem = self.capacity - self.ptr
            self.buf[self.ptr:] = vals[:rem]
            self.buf[: n - rem] = vals[rem:]
        else:
            self.buf[self.ptr: self.ptr + n] = vals
        self.ptr = (self.ptr + n) % self.capacity

    def distribution(self) -> torch.Tensor:
        counts = torch.bincount(
            self.buf.long(), minlength=self.num_classes + 1
        ).float() / self.capacity
        counts = counts[1:]
        if float(counts.sum()) == 0.0:
            counts[:] = 1.0
        return counts


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

@register_adapter("ods", task_type="classification")
class ODSClassification(TTAMethod):
    """ODS classification adapter.

    Designed for the label-shifted (Dirichlet / tweak-one) continual protocols
    where both the corruption and the class prior drift.  The memory and label
    queue are intentionally *not* cleared on domain boundaries — the balanced
    pool is what keeps adaptation stable across the correlated stream.
    """

    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr = float(config.get("lr", 1e-4))
        self.wd = float(config.get("wd", config.get("weight_decay", 0.0)))
        self.steps = int(config.get("steps", 1))
        self.knn = int(config.get("knn", 5))
        self.affinity = str(config.get("affinity", "rbf"))
        self.capacity = int(config.get("queue_size", config.get("capacity", 64)))
        _replay = config.get("replay_size")
        self.replay_size = int(_replay) if _replay else None
        self.use_learnt_stats = bool(config.get("use_learnt_stats", True))
        self.bn_momentum = float(config.get("bn_momentum", 0.01))
        # IABN (NOTE's Instance-Aware BatchNorm). Plain BN with learnt stats —
        # the official ODS / CIFAR-10 setting — collapses on harder shifts
        # (CIFAR-100-C / ImageNet-C) because prediction uses slowly-drifting
        # running stats. Aligning with NOTE on those datasets means swapping BN
        # for IABN, which blends per-instance and batch statistics and is robust
        # to the non-i.i.d. corrupted batches. With IABN we predict in train
        # mode (instance-aware), like NOTE; with plain BN we predict in eval.
        self.use_refine = bool(config.get("use_refine", True))
        self.use_iabn = bool(config.get("use_iabn", False))
        self.gate_threshold = float(config.get("gate_threshold", 1.0))
        self.use_checkpoint = bool(config.get("use_checkpoint", False))
        self.max_steps = int(config.get("max_steps", 100))
        self.tol = float(config.get("tol", 1e-8))
        self.bound_lambda = float(config.get("bound_lambda", 1.0))
        self.num_classes = int(
            config.get("num_classes") or model.spec.num_classes or 1000
        )

        self.backbone = backbone_of(model)
        # The orchestrator builds ONE source_model and reuses it for every seed,
        # mutating the backbone in place. On the first seed we build the frozen
        # `base` and the (possibly IABN-converted) adaptable backbone, and stash
        # both pristine states on the model; later seeds reuse `base` and restore
        # the pristine backbone, so each seed starts from the true source.
        if not hasattr(model, _PRISTINE_ATTR):
            # Frozen source replica (plain BN) — supplies the LAME unary term.
            # Built *before* any BN→IABN swap, hook-free so a prior seed's
            # extractor hook can't break the deepcopy. Reused across seeds.
            base = _hookless_deepcopy(self.backbone)
            base.eval()
            base.requires_grad_(False)
            setattr(model, _BASE_ATTR, base)
            if self.use_iabn:
                _replace_bn_with_iabn(self.backbone, self.gate_threshold)
            params = self._setup_norm(self.backbone)
            setattr(model, _PRISTINE_ATTR, clone_state(self.backbone))
        else:
            self.backbone.load_state_dict(getattr(model, _PRISTINE_ATTR),
                                          strict=False)
            params = self._setup_norm(self.backbone)

        self.base = getattr(model, _BASE_ATTR)
        self._source_state = getattr(model, _PRISTINE_ATTR)
        self.extractor = FeatureLogitExtractor(model, self.backbone)

        if not params:
            raise RuntimeError(
                "ODS found no trainable BN/IABN/LN/GN affine params. "
                "Source model needs at least one such layer."
            )
        self.optimizer = torch.optim.Adam(
            params, lr=self.lr, weight_decay=self.wd
        )

        self._pristine_opt = copy.deepcopy(self.optimizer.state_dict())
        rng = np.random.default_rng(seed=0)
        self.memory = _BalancedReservoir(self.capacity, self.num_classes, rng)
        self.queue = _LabelQueue(self.num_classes, self.capacity)

    def _setup_norm(self, backbone: nn.Module) -> list[nn.Parameter]:
        """Put the backbone in train mode and return the trainable norm params.

        Assumes any BN→IABN replacement has already happened. Idempotent, so it
        can run on every seed (the seed-shared backbone keeps its module types).
        """
        backbone.train()
        backbone.requires_grad_(False)
        params: list[nn.Parameter] = []
        if self.use_iabn:
            for m in backbone.modules():
                if isinstance(m, _IABN):
                    m.use_checkpoint = self.use_checkpoint
                    m.weight.requires_grad_(True)
                    m.bias.requires_grad_(True)
                    params += [m.weight, m.bias]
            return params
        for m in backbone.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if self.use_learnt_stats:
                    m.track_running_stats = True
                    m.momentum = self.bn_momentum
                else:
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None
            if isinstance(m, NORM_LAYERS):
                if m.weight is not None:
                    m.weight.requires_grad_(True)
                    params.append(m.weight)
                if m.bias is not None:
                    m.bias.requires_grad_(True)
                    params.append(m.bias)
        return params

    # -- inference: decoupled label-shift refinement -----------------------
    @torch.no_grad()
    def _refine(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse adapted softmax with LAME-smoothed source posteriors."""
        # IABN normalizes instance-aware only in train mode (it never updates
        # running stats, so predicting in train mode is state-safe); plain BN
        # predicts in eval mode with running stats, per the official ODS.
        self.backbone.train() if self.use_iabn else self.backbone.eval()
        logits, feats = self.extractor(x)
        if not self.use_refine:
            return torch.softmax(logits, dim=-1)
        base_logits = self.base(x)
        optim_dist = _ods_lame(
            torch.softmax(base_logits, dim=-1),
            feats.detach(),
            knn=self.knn,
            max_steps=self.max_steps,
            tol=self.tol,
            affinity=self.affinity,
        )
        fused = torch.sqrt(torch.softmax(logits, dim=-1) * optim_dist)
        fused = fused / fused.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return fused

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        # 1. Predict (pre-update) with the decoupled label-shift refinement.
        fused = self._refine(x)
        pred_labels = fused.argmax(dim=-1)

        # 2. Store the batch in the balanced reservoir under its pseudo-labels.
        for i in range(x.shape[0]):
            self.memory.add(x[i], int(pred_labels[i].item()))

        # 3. Class-reweighted entropy minimization over the memory pool.
        #    `replay_size` caps the per-step forward (balanced subsample) so the
        #    method stays tractable at ImageNet scale; unset → exact whole pool.
        pool = (self.memory.sample(self.replay_size, x.device)
                if self.replay_size else self.memory.all(x.device))
        if pool is not None:
            mem_x, mem_labels = pool
            label_t = torch.tensor(mem_labels, dtype=torch.long)
            self.queue.update(label_t)
            weight = 1.0 - self.queue.distribution() + 0.1
            weight = weight / weight.sum()
            w = weight[label_t].to(x.device)
            self.backbone.train()
            denom = w.sum().clamp_min(1e-12)
            for _ in range(self.steps):
                self.optimizer.zero_grad(set_to_none=True)
                ent = softmax_entropy_per_sample(self.model(mem_x))
                loss = (ent * w).sum() / denom
                loss.backward()
                self.optimizer.step()

        return ClassificationPrediction(
            class_ids=pred_labels.detach(),
            logits=torch.log(fused.clamp_min(1e-12)).detach(),
        )

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_opt)
        self.memory.reset()
        self.queue = _LabelQueue(self.num_classes, self.capacity)
