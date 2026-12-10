"""NOTE: Robust Continual Test-time Adaptation Against Temporal Correlation.

Jin et al., ICLR 2023.  https://openreview.net/forum?id=E9HNxrCFZPg

Two components work together:

  IABN (Instance-Aware Batch Normalization)
    Replaces every BN layer.  Each instance is normalised by its own spatial
    statistics soft-shrunk toward a channel anchor by `iabn_k` standard-errors
    (official `utils/iabn.py _softshrink`): deviations below k·SE are pulled to
    the anchor, larger ones kept.  Per official `--use_learned_stats`, the anchor
    is the current *batch* statistic in train mode (and the EMA running stat is
    updated as a side-effect, momentum `bn_momentum`=0.01), and the EMA *running*
    statistic in eval mode.  Adaptation runs on the class-BALANCED PBRS memory
    (so the train batch is balanced, not the correlated stream) and prediction
    runs in eval mode (running anchor) — together these make it robust to
    temporally-correlated, single-class-dominated streams.

    `gate_threshold` is NOTE's `iabn_k` (paper default 4).

  PBRS (Prediction-Balanced Reservoir Sampling)
    A single fixed-TOTAL-capacity (memory_size) class-balanced memory bank.
    Adaptation (entropy minimisation) runs on a balanced draw from the bank
    only — never the raw correlated stream.  Eviction (official PBRS): evict a
    majority-class sample when a minority class arrives; time-uniform reservoir
    within a saturated majority class.
"""
from __future__ import annotations

import copy
import random
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as _ckpt

from ..registry import register_adapter
from ..source_models.base import SourceModel
from ..specs import ClassificationPrediction
from ._common import BN_LAYERS, backbone_of, clone_state, entropy_mean
from .base import TTAMethod


# ---------------------------------------------------------------------------
# IABN
# ---------------------------------------------------------------------------

class _IABN(nn.Module):
    """Instance-Aware Batch Normalization (see module docstring)."""

    use_checkpoint: bool = False

    def __init__(self, bn: nn.modules.batchnorm._BatchNorm,
                 gate_threshold: float = 1.0, bn_momentum: float = 0.01):
        super().__init__()
        self.num_features = bn.num_features
        self.eps = bn.eps
        self.gate_threshold = gate_threshold
        self.bn_momentum = bn_momentum

        rm = bn.running_mean if bn.running_mean is not None else torch.zeros(bn.num_features)
        rv = bn.running_var  if bn.running_var  is not None else torch.ones(bn.num_features)
        self.register_buffer("running_mean", rm.detach().clone())
        self.register_buffer("running_var",  rv.detach().clone())

        self.weight = nn.Parameter(
            bn.weight.detach().clone() if bn.weight is not None
            else torch.ones(bn.num_features)
        )
        self.bias = nn.Parameter(
            bn.bias.detach().clone() if bn.bias is not None
            else torch.zeros(bn.num_features)
        )

    def _iabn_softshrink(self, x: torch.Tensor,
                         b_mean: torch.Tensor, b_var: torch.Tensor) -> torch.Tensor:
        """IABN soft-shrink (official utils/iabn.py): normalise each instance by
        its own spatial stats soft-shrunk toward the anchor (b_mean, b_var) by
        `iabn_k` standard-errors. The anchor is the current-batch statistic in
        train mode and the EMA running statistic in eval — exactly as official.
        """
        C = x.shape[1]
        spatial = list(range(2, x.ndim))
        w_shape = (1, C) + (1,) * len(spatial)

        if not spatial:
            x_n = (x - b_mean.view(*w_shape)) / (b_var.view(*w_shape) + self.eps).sqrt()
            return x_n * self.weight.view(*w_shape) + self.bias.view(*w_shape)

        # s_mu = sqrt((σ²+ε)/n): standard error of the mean over the n = H·W
        # spatial elements; s_sigma2 the SE of the variance. Deviations of the
        # per-instance stat from the anchor smaller than k·SE are pulled to the
        # anchor, larger ones kept. `gate_threshold` == NOTE's `iabn_k`.
        i_mean = x.mean(dim=spatial)                       # (B, C)
        i_var  = x.var( dim=spatial, unbiased=True)        # (B, C)
        n = 1
        for _d in spatial:
            n *= x.shape[_d]
        s_mu     = ((b_var + self.eps) / n).sqrt().unsqueeze(0)
        s_sigma2 = ((b_var + self.eps) * (2.0 / max(n - 1, 1)) ** 0.5).unsqueeze(0)
        k = self.gate_threshold
        d_mean = i_mean - b_mean.unsqueeze(0)
        d_var  = i_var  - b_var.unsqueeze(0)
        m_mean = b_mean.unsqueeze(0) + (
            F.relu(d_mean - k * s_mu) - F.relu(-(d_mean + k * s_mu))
        )
        m_var  = b_var.unsqueeze(0) + (
            F.relu(d_var - k * s_sigma2) - F.relu(-(d_var + k * s_sigma2))
        )
        m_var  = F.relu(m_var)
        s_shape = x.shape[:2] + (1,) * len(spatial)
        x_n = (x - m_mean.view(*s_shape)) / (m_var.view(*s_shape) + self.eps).sqrt()
        return x_n * self.weight.view(*w_shape) + self.bias.view(*w_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            # Eval: anchor = EMA running stats (official `--use_learned_stats`,
            # `not self.training` branch). Each instance soft-shrunk toward the
            # running stat -> batch-composition-independent prediction. No update.
            return self._iabn_softshrink(x, self.running_mean, self.running_var)

        # Train (official train branch): anchor = current-BATCH stat (var_mean
        # over [0, spatial]), AND update the EMA running stats (official's
        # discarded `_ = self._bn(x)` side-effect). Robustness comes NOT from a
        # running anchor here but from running adaptation on the *balanced* PBRS
        # memory (so the batch is class-balanced) and predicting in eval mode.
        spatial = list(range(2, x.ndim))
        if not spatial or x.shape[0] == 1:
            return self._iabn_softshrink(x, self.running_mean, self.running_var)
        b_mean = x.mean(dim=[0] + spatial)                 # batch anchor (w/ grad)
        b_var  = x.var(dim=[0] + spatial, unbiased=True)
        with torch.no_grad():
            mom = self.bn_momentum
            self.running_mean.mul_(1.0 - mom).add_(b_mean.detach(), alpha=mom)
            self.running_var.mul_(1.0 - mom).add_(b_var.detach(), alpha=mom)
        if self.use_checkpoint:
            # Gradient checkpointing: recompute IABN activations during backward
            # instead of storing them. Reduces peak memory ~3x on ResNet-50.
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            return _ckpt(self._iabn_softshrink, x, b_mean, b_var, use_reentrant=False)
        return self._iabn_softshrink(x, b_mean, b_var)


def _set_submodule(root: nn.Module, name: str, new: nn.Module) -> None:
    parent = root
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new)


def _replace_bn_with_iabn(backbone: nn.Module, gate_threshold: float,
                          bn_momentum: float = 0.01) -> None:
    names = [n for n, m in backbone.named_modules() if isinstance(m, BN_LAYERS)]
    for name in names:
        bn = backbone.get_submodule(name)
        device = (bn.running_mean.device if bn.running_mean is not None
                  else next(iter(bn.parameters()), torch.empty(0)).device)
        iabn = _IABN(bn, gate_threshold, bn_momentum).to(device)
        _set_submodule(backbone, name, iabn)


# ---------------------------------------------------------------------------
# PBRS memory
# ---------------------------------------------------------------------------

class _PBRSMemory:
    """Prediction-Balanced Reservoir Sampling — faithful to official NOTE
    (`utils/memory.py PBRS`).

    A single fixed-TOTAL-capacity bank (not a per-class budget). Eviction keeps
    the memory class-balanced: when a sample of a *minority* class arrives and
    the bank is full, evict a random sample of one of the *largest* classes;
    when the arriving class is already (one of) the largest, decide via a
    time-uniform reservoir (`u ≤ m_c / n_c`) whether to replace one of its own.

    (The previous per-class-budget version held `per_class_size·num_classes`
    slots — 2000 at ImageNet's 1000 classes — so a 64-sample replay touched ≤64
    of 1000 classes and the "balance" was meaningless; that compounded the
    IABN-anchor collapse.)
    """

    def __init__(self, capacity: int, num_classes: int):
        self.capacity = max(1, capacity)
        self.num_classes = num_classes
        self.data: list[tuple[torch.Tensor, int]] = []
        self.counter: list[int] = [0] * num_classes   # n_c: total seen per class

    def _occupancy_per_class(self) -> list[int]:
        occ = [0] * self.num_classes
        for _, c in self.data:
            occ[c] += 1
        return occ

    def _largest_classes(self, occ: list[int]) -> list[int]:
        mx = max(occ)
        return [c for c, o in enumerate(occ) if o == mx and o > 0]

    def _evict_random_of(self, cls: int) -> None:
        idxs = [i for i, (_, c) in enumerate(self.data) if c == cls]
        self.data.pop(random.choice(idxs))

    def add(self, sample: torch.Tensor, label: int) -> None:
        c = max(0, min(self.num_classes - 1, label))
        self.counter[c] += 1
        s = sample.detach().cpu()
        if len(self.data) < self.capacity:
            self.data.append((s, c))
            return
        occ = self._occupancy_per_class()
        largest = self._largest_classes(occ)
        if c not in largest:
            # minority class arriving -> make room by evicting a majority sample
            self._evict_random_of(random.choice(largest))
            self.data.append((s, c))
        else:
            # arriving class is already largest -> time-uniform reservoir
            m_c = occ[c]
            n_c = self.counter[c]
            if random.random() <= m_c / n_c:
                self._evict_random_of(c)
                self.data.append((s, c))
            # else: reject the new sample

    def sample(self, n: int,
               device: torch.device) -> Optional[torch.Tensor]:
        """Return ≤n samples drawn uniformly from the (balanced) bank, or None."""
        if not self.data:
            return None
        k = min(n, len(self.data))
        chosen = random.sample(self.data, k)
        return torch.stack([s for s, _ in chosen]).to(device)

    def reset(self) -> None:
        self.data = []
        self.counter = [0] * self.num_classes


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

@register_adapter("note", task_type="classification")
class NOTEClassification(TTAMethod):
    """NOTE classification adapter.

    Protocol: continual (reset_policy=never) with Dirichlet-sampled streams.
    The memory bank is intentionally not cleared on domain boundaries —
    accumulated balanced representations help stabilise IABN batch stats
    across the entire correlated stream.
    """

    task_type = "classification"
    is_online = True
    requires_gradient = True
    requires_source_data = False
    tta_param_selector = "bn_affine"

    def __init__(self, model: SourceModel, config: dict[str, Any]):
        super().__init__(model, config)
        self.lr             = float(config.get("lr", 1e-4))
        # Official gotcha: `--weight_decay 0` is falsy and never overrides the
        # conf.py opt -> Adam actually uses wd=5e-4 on CIFAR-10/100, wd=0 on
        # ImageNet. Set explicitly per dataset in the configs.
        self.weight_decay   = float(config.get("weight_decay", 0.0))
        self.steps          = int(config.get("steps", 1))
        self.gate_threshold = float(config.get("gate_threshold", 1.0))
        self.bn_momentum    = float(config.get("bn_momentum", 0.01))
        self.replay_size    = int(config.get("replay_size", 64))
        _mbs = config.get("max_batch_size")
        if _mbs is not None:
            self.max_batch_size = int(_mbs)
        use_ckpt = bool(config.get("use_checkpoint", False))
        self._use_layer_ckpt = bool(config.get("use_layer_checkpoint", False))
        self.num_classes    = int(
            config.get("num_classes") or model.spec.num_classes or 1000
        )
        # Official NOTE: a single fixed-TOTAL-capacity PBRS bank (memory_size=64),
        # not a per-class budget. `per_class_size` kept as a back-compat alias.
        memory_size = int(
            config.get("memory_size", config.get("per_class_size", 64))
        )

        self.backbone = backbone_of(model)
        _replace_bn_with_iabn(self.backbone, self.gate_threshold, self.bn_momentum)
        self.backbone.train()
        self.backbone.requires_grad_(False)

        params: list[nn.Parameter] = []
        for m in self.backbone.modules():
            if isinstance(m, _IABN):
                m.use_checkpoint = use_ckpt
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
                params += [m.weight, m.bias]
        if not params:
            raise RuntimeError(
                "NOTE found no IABN layers. The source model needs at least "
                "one BatchNorm layer."
            )

        # Official NOTE optimises with Adam (lr 1e-4), not SGD+momentum.
        self.optimizer = torch.optim.Adam(
            params, lr=self.lr, weight_decay=self.weight_decay
        )
        self._source_state = clone_state(self.backbone)
        self._pristine_opt  = copy.deepcopy(self.optimizer.state_dict())
        self.memory = _PBRSMemory(memory_size, self.num_classes)

    def _forward_adapt(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for adaptation, with optional layer-level gradient checkpointing."""
        if not self._use_layer_ckpt:
            return self.model(x)
        b = self.backbone
        _resnet_attrs = ("conv1", "bn1", "relu", "maxpool",
                         "layer1", "layer2", "layer3", "layer4", "avgpool", "fc")
        if not all(hasattr(b, a) for a in _resnet_attrs):
            return self.model(x)
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        h = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        h = _ckpt(b.layer1, h, use_reentrant=False)
        h = _ckpt(b.layer2, h, use_reentrant=False)
        h = _ckpt(b.layer3, h, use_reentrant=False)
        h = _ckpt(b.layer4, h, use_reentrant=False)
        return b.fc(torch.flatten(b.avgpool(h), 1))

    def adapt_and_predict(self, x: torch.Tensor) -> ClassificationPrediction:
        # Step 1 — pseudo-labels in EVAL mode (IABN instance-aware, running-stat
        # anchored, batch-composition-independent). Official predicts via
        # evaluation_online with net.eval(), never the EMA-updating train path.
        self.backbone.eval()
        with torch.no_grad():
            pseudo_labels = self.model(x).argmax(dim=-1)

        # Step 2 — add the current batch to the PBRS memory FIRST (official
        # order: store, then adapt on the bank).
        for i in range(x.shape[0]):
            self.memory.add(x[i], int(pseudo_labels[i].item()))

        # Step 3 — entropy minimisation on a class-BALANCED memory draw ONLY, in
        # TRAIN mode (this is the only forward that advances the IABN EMA running
        # stats, and it does so from the *balanced* memory, not the correlated
        # stream). Official NOTE never trains on the raw incoming batch: under
        # temporal correlation that batch is single-class-dominated.
        replay = self.memory.sample(self.replay_size, x.device)
        if replay is not None:
            self.backbone.train()
            for _ in range(self.steps):
                self.optimizer.zero_grad(set_to_none=True)
                loss = entropy_mean(self._forward_adapt(replay))
                loss.backward()
                self.optimizer.step()

        # Step 4 — final prediction in EVAL mode (instance-aware, running-stat
        # anchored), independent of the current batch's composition.
        self.backbone.eval()
        with torch.no_grad():
            logits = self.model(x)
        return ClassificationPrediction(
            class_ids=logits.argmax(dim=-1).detach(),
            logits=logits.detach(),
        )

    def reset(self) -> None:
        self.backbone.load_state_dict(self._source_state, strict=False)
        self.optimizer.load_state_dict(self._pristine_opt)
        self.memory.reset()
