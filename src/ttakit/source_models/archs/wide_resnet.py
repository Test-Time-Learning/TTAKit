"""WideResNet used by RobustBench's `Hendrycks2020AugMix_WRN` CIFAR-10 model.

Copied verbatim (modulo formatting) from RobustBench's
`robustbench/model_zoo/architectures/wide_resnet.py` and
`robustbench/model_zoo/cifar10.py::Hendrycks2020AugMixWRNNet` so we can load
the upstream `state_dict` (including the `mu`/`sigma` normalization buffers)
without a runtime `robustbench` dependency.

The checkpoint normalizes inputs *internally* with `mu=sigma=0.5`, so the
framework's preprocessing pipeline should feed raw `[0, 1]` tensors (i.e.,
config-side `normalization_mean=[0,0,0]`, `normalization_std=[1,1,1]`).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _BasicBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride, dropRate=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.droprate = dropRate
        self.equalInOut = (in_planes == out_planes)
        self.convShortcut = (
            (not self.equalInOut)
            and nn.Conv2d(in_planes, out_planes, kernel_size=1,
                          stride=stride, padding=0, bias=False)
            or None
        )

    def forward(self, x):
        if not self.equalInOut:
            x = self.relu1(self.bn1(x))
        else:
            out = self.relu1(self.bn1(x))
        out = self.relu2(self.bn2(self.conv1(out if self.equalInOut else x)))
        if self.droprate > 0:
            out = F.dropout(out, p=self.droprate, training=self.training)
        out = self.conv2(out)
        return torch.add(x if self.equalInOut else self.convShortcut(x), out)


class _NetworkBlock(nn.Module):
    def __init__(self, nb_layers, in_planes, out_planes, block, stride, dropRate=0.0):
        super().__init__()
        layers = []
        for i in range(int(nb_layers)):
            layers.append(block(
                i == 0 and in_planes or out_planes,
                out_planes,
                i == 0 and stride or 1,
                dropRate,
            ))
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)


class WideResNet(nn.Module):
    """TRADES-style WideResNet (Zagoruyko & Komodakis, 2016 layout)."""

    def __init__(self, depth=28, num_classes=10, widen_factor=10,
                 sub_block1=False, dropRate=0.0, bias_last=True):
        super().__init__()
        nChannels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        assert (depth - 4) % 6 == 0, f"depth must satisfy (depth-4)%6==0, got {depth}"
        n = (depth - 4) / 6
        block = _BasicBlock
        self.conv1 = nn.Conv2d(3, nChannels[0], kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.block1 = _NetworkBlock(n, nChannels[0], nChannels[1], block, 1, dropRate)
        if sub_block1:
            self.sub_block1 = _NetworkBlock(n, nChannels[0], nChannels[1], block, 1, dropRate)
        self.block2 = _NetworkBlock(n, nChannels[1], nChannels[2], block, 2, dropRate)
        self.block3 = _NetworkBlock(n, nChannels[2], nChannels[3], block, 2, dropRate)
        self.bn1 = nn.BatchNorm2d(nChannels[3])
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(nChannels[3], num_classes, bias=bias_last)
        self.nChannels = nChannels[3]

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                fan = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / fan))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear) and m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        out = F.avg_pool2d(out, 8)
        out = out.view(-1, self.nChannels)
        return self.fc(out)


class Hendrycks2020AugMixWRNNet(WideResNet):
    """WRN-40-2 with an internal `(x - 0.5) / 0.5` normalization layer.

    State-dict key-compatible with RobustBench's `Hendrycks2020AugMix_WRN`.
    """

    def __init__(self, depth=40, widen_factor=2, num_classes=10):
        super().__init__(depth=depth, widen_factor=widen_factor,
                         num_classes=num_classes, sub_block1=False)
        self.register_buffer('mu',    torch.tensor([0.5] * 3).view(1, 3, 1, 1))
        self.register_buffer('sigma', torch.tensor([0.5] * 3).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mu) / self.sigma
        return super().forward(x)


def wrn_40_2_augmix(num_classes: int = 10) -> Hendrycks2020AugMixWRNNet:
    """RobustBench `Hendrycks2020AugMix_WRN` arch (WRN-40-2, internal norm)."""
    return Hendrycks2020AugMixWRNNet(depth=40, widen_factor=2, num_classes=num_classes)
