"""Small library of model architectures not in timm/torchvision that we
need for canonical TTA reproductions. Keep each upstream-faithful.
"""
from .wide_resnet import (
    Hendrycks2020AugMixWRNNet,
    WideResNet,
    wrn_40_2_augmix,
)

__all__ = ["WideResNet", "Hendrycks2020AugMixWRNNet", "wrn_40_2_augmix"]
