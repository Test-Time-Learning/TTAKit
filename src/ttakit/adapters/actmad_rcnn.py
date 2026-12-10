"""ActMAD for the Faster R-CNN family. Separate file so its ``adapter_code_hash``
is independent of the DETR detection variant. Subclasses ``ActMADDetection``
from ``actmad_det.py``.

ActMAD aligns per-channel activation statistics (mean/var) at every
BatchNorm-bearing layer to that layer's stored source ``running_mean``/
``running_var``. On torchvision Faster R-CNN those are **real** ``nn.BatchNorm2d``
buffers throughout the ResNet-FPN backbone (richer than DETR's FrozenBN), and
the gradient flows only into the upstream backbone (the detection head receives
none), exactly as ActMAD intends. Prediction is the detector's NMS'd output.
"""
from __future__ import annotations

import torch

from ..registry import register_adapter
from .actmad_det import ActMADDetection


@register_adapter("actmad", task_type="detection", arch="faster_rcnn")
class ActMADDetectionRCNN(ActMADDetection):
    task_type = "detection"

    def adapt_and_predict(self, x: torch.Tensor):
        for _ in range(self.steps):
            self._captured.clear()
            self.model(x)                       # forward -> hooks capture inputs
            loss = self._alignment_loss()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        with torch.no_grad():
            self.model(x)
        return self.model.predict()
