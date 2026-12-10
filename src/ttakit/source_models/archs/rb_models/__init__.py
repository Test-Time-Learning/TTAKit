"""Vendored RobustBench architectures (WideResNet, CIFAR ResNeXt) — arch code
only, from https://github.com/RobustBench/robustbench (MIT). Weights mirrored to
WNJXYK HF. Lets the harness build WRN-28-10 / ResNeXt-29 offline (no robustbench)."""
from .wide_resnet import WideResNet
from .resnext import Hendrycks2020AugMixResNeXtNet
__all__ = ["WideResNet", "Hendrycks2020AugMixResNeXtNet"]
