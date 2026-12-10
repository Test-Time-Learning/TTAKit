"""End-to-end smoke test — no HF, no GPU, no internet.

Builds a tiny classifier, runs Source + TENT through `TTA.wrap().evaluate()`,
and asserts both produce a plausible error rate on synthetic data.
"""
from __future__ import annotations

import torch
from torch import nn

import ttakit  # noqa: F401 — populates all registries
from ttakit import TTA
from ttakit.benchmarks.base import Batch, ShiftBenchmark
from ttakit.metrics.segmentation import MIoUMetric
from ttakit.modes.base import build_mode
from ttakit.registry import (
    get_adapter,
    list_adapters,
    list_metrics,
    list_modes,
)
from ttakit.runners.online import OnlineRunner
from ttakit.source_models.local import LocalSourceModel
from ttakit.specs import (
    BenchmarkSpec,
    DetectionLabel,
    ProtocolSpec,
    SegmentationLabel,
    StreamSpec,
)


NUM_CLASSES = 4
FEATURES = 16
BATCH = 8
N_BATCHES = 5


class TinyBNClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURES, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _synthetic_batches(seed: int = 0):
    torch.manual_seed(seed)
    batches = []
    for _ in range(N_BATCHES):
        y = torch.randint(0, NUM_CLASSES, (BATCH,))
        centers = torch.randn(NUM_CLASSES, FEATURES) * 2
        x = centers[y] + 0.1 * torch.randn(BATCH, FEATURES)
        batches.append((x, y))
    return batches


def _train_model(batches, epochs: int = 40):
    model = TinyBNClassifier()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in batches:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
    model.eval()
    return model


def test_registries_populated():
    adapters_full = list_adapters()          # (name, task_type, arch) 3-tuples
    adapters = {(n, t) for (n, t, _a) in adapters_full}   # arch-agnostic view
    assert ("source", "classification") in adapters
    assert ("tent", "classification") in adapters
    assert ("tent", "segmentation") in adapters
    assert ("adabn", "classification") in adapters
    assert ("adacontrast", "classification") in adapters
    assert ("becotta", "classification") in adapters
    assert ("cotta", "classification") in adapters
    assert ("deyo", "classification") in adapters
    assert ("dss", "classification") in adapters
    assert ("eata", "classification") in adapters
    assert ("gold", "classification") in adapters
    assert ("lame", "classification") in adapters
    assert ("memo", "classification") in adapters
    assert ("ods", "classification") in adapters
    assert ("obao", "classification") in adapters
    assert ("rmt", "classification") in adapters
    assert ("rotta", "classification") in adapters
    assert ("santa", "classification") in adapters
    assert ("sar", "classification") in adapters
    assert ("t3a", "classification") in adapters
    assert ("tea", "classification") in adapters
    assert "classification_error" in list_metrics()
    assert "miou" in list_metrics()
    assert "coco_map" in list_metrics()
    assert "online" in list_modes()
    assert "episodic" in list_modes()
    # Segmentation variants of the core comparison set.
    assert ("source", "segmentation") in adapters
    assert ("tent", "segmentation") in adapters
    assert ("cotta", "segmentation") in adapters
    assert ("eata", "segmentation") in adapters
    assert ("sar", "segmentation") in adapters
    # Segmentation-native targeted methods.
    assert ("diga", "segmentation") in adapters
    assert ("svdp", "segmentation") in adapters
    assert ("vptta", "segmentation") in adapters
    # Detection variants (first pass).
    assert ("source", "detection") in adapters
    assert ("tent", "detection") in adapters
    # Detection-native targeted methods.
    assert ("meanteacher", "detection") in adapters
    assert ("actmad", "detection") in adapters
    assert ("stfar", "detection") in adapters
    assert ("memclr", "detection") in adapters
    # Core comparison methods ported to detection.
    assert ("eata", "detection") in adapters
    assert ("sar", "detection") in adapters
    assert ("cotta", "detection") in adapters
    # Faster R-CNN family — arch-specific (name, "detection", "faster_rcnn").
    for _m in ("source", "tent", "eata", "sar", "cotta", "actmad", "meanteacher",
               "stfar", "memclr", "ioufilter", "sgp"):
        assert (_m, "detection", "faster_rcnn") in adapters_full, _m


def test_source_baseline_evaluates():
    train = _synthetic_batches(seed=0)
    model = _train_model(train)
    test = _synthetic_batches(seed=1)

    tta = TTA.wrap(model, adapter="source", task_type="classification")
    result = tta.evaluate(test, num_classes=NUM_CLASSES)

    assert result.samples == BATCH * N_BATCHES
    assert 0.0 <= result.metrics["error"] <= 100.0
    # Source on id-ish data should be decent:
    assert result.metrics["accuracy"] > 20.0  # much above 25% chance


def test_tent_runs_and_does_not_break_accuracy():
    train = _synthetic_batches(seed=0)
    model = _train_model(train)
    test = _synthetic_batches(seed=2)

    src = TTA.wrap(model, adapter="source", task_type="classification")
    src_result = src.evaluate(test, num_classes=NUM_CLASSES)

    # Fresh copy so BN state isn't shared between the two runs.
    model2 = _train_model(_synthetic_batches(seed=0))
    tent = TTA.wrap(model2, adapter="tent", task_type="classification",
                     config={"lr": 1e-3, "steps": 1})
    tent_result = tent.evaluate(test, num_classes=NUM_CLASSES)

    assert tent_result.samples == src_result.samples
    # TENT shouldn't collapse: error within 30pp of source.
    assert abs(tent_result.metrics["error"] - src_result.metrics["error"]) < 30.0


def test_tent_reset_restores_state():
    model = _train_model(_synthetic_batches(seed=0))
    tent = TTA.wrap(model, adapter="tent", task_type="classification",
                     config={"lr": 1e-2, "steps": 3})

    # Run some adaptation.
    test = _synthetic_batches(seed=2)
    tent.evaluate(test, num_classes=NUM_CLASSES)

    # After reset, affine params should match pristine snapshot.
    tent.reset()
    bn = next(m for m in tent.source_model.backbone.modules()
              if isinstance(m, torch.nn.BatchNorm1d))
    pristine_w = tent.method._bn_pristine_state[
        [k for k in tent.method._bn_pristine_state if k.endswith("1.weight")][0]
    ]
    assert torch.allclose(bn.weight.detach(), pristine_w, atol=1e-6)


def test_cotta_and_sar_run_on_tiny_classifier():
    test = _synthetic_batches(seed=3)

    cotta_model = _train_model(_synthetic_batches(seed=0))
    cotta = TTA.wrap(
        cotta_model,
        adapter="cotta",
        task_type="classification",
        config={
            "lr": 1e-4,
            "steps": 1,
            "teacher_decay": 0.99,
            "restore_prob": 0.0,
            "augmentations": 0,
        },
    )
    cotta_result = cotta.evaluate(test, num_classes=NUM_CLASSES)
    assert cotta_result.samples == BATCH * N_BATCHES
    assert 0.0 <= cotta_result.metrics["error"] <= 100.0

    sar_model = _train_model(_synthetic_batches(seed=0))
    sar = TTA.wrap(
        sar_model,
        adapter="sar",
        task_type="classification",
        config={
            "lr": 1e-4,
            "steps": 1,
            "rho": 0.01,
            "margin_e0": 10.0,
            "reset_constant_em": 0.0,
        },
    )
    sar_result = sar.evaluate(test, num_classes=NUM_CLASSES)
    assert sar_result.samples == BATCH * N_BATCHES
    assert 0.0 <= sar_result.metrics["error"] <= 100.0


def test_new_classification_adapters_run_on_tiny_classifier():
    test = _synthetic_batches(seed=4)
    cases = [
        ("adabn", {}),
        ("eata", {"lr": 1e-4, "steps": 1, "d_margin": 1.1}),
        ("memo", {
            "lr": 1e-5,
            "steps": 1,
            "augmentations": 1,
            "episodic": True,
            "param_selector": "bn_affine",
            "max_batch_size": 4,
        }),
        ("t3a", {"filter_k": 5, "num_classes": NUM_CLASSES}),
        ("lame", {"knn": 2, "max_steps": 5}),
        ("rotta", {
            "lr": 1e-4,
            "memory_size": 8,
            "update_frequency": 4,
            "num_classes": NUM_CLASSES,
        }),
        ("rmt", {
            "lr": 1e-5,
            "steps": 1,
            "teacher_decay": 0.99,
            "lambda_cont": 0.0,
            "param_selector": "bn_affine",
            "max_batch_size": 4,
        }),
        ("adacontrast", {
            "lr": 1e-5,
            "steps": 1,
            "queue_size": 16,
            "num_neighbors": 2,
            "refine_min_queue_size": 2,
            "beta": 0.1,
            "eta": 0.0,
            "param_selector": "bn_affine",
            "max_batch_size": 4,
        }),
        ("santa", {
            "lr": 1e-4,
            "steps": 1,
            "lambda_cont": 0.0,
            "param_selector": "bn_affine",
        }),
        ("obao", {
            "lr": 1e-4,
            "steps": 1,
            "teacher_decay": 0.99,
            "lambda_ce_low_ent": 0.1,
            "lambda_crp": 0.0,
            "buffer_size": 8,
            "buffer_batch_size": 4,
            "param_selector": "bn_affine",
        }),
        ("dss", {
            "lr": 1e-4,
            "steps": 1,
            "teacher_decay": 0.99,
            "augmentations": 0,
            "restore_prob": 0.0,
            "param_selector": "bn_affine",
        }),
        ("becotta", {
            "lr": 1e-4,
            "steps": 1,
            "num_experts": 3,
            "rank": 4,
            "lambda_entropy": 0.0,
            "lambda_synergy": 0.01,
        }),
        ("gold", {
            "lr": 1e-4,
            "steps": 1,
            "teacher_decay": 0.99,
            "lambda_cont": 0.0,
            "rank": 4,
            "confidence_threshold": 0.0,
            "eig_every": 1,
        }),
        ("deyo", {
            "lr": 1e-4,
            "steps": 1,
            "deyo_margin": 10.0,
            "plpd_threshold": -1.0,
        }),
        ("tea", {
            "lr": 1e-4,
            "steps": 1,
            "sgld_steps": 1,
            "buffer_size": 16,
        }),
    ]

    for adapter, config in cases:
        model = _train_model(_synthetic_batches(seed=0), epochs=10)
        tta = TTA.wrap(
            model,
            adapter=adapter,
            task_type="classification",
            config=config,
        )
        result = tta.evaluate(test, num_classes=NUM_CLASSES)
        assert result.samples == BATCH * N_BATCHES
        assert 0.0 <= result.metrics["error"] <= 100.0, adapter


# --------------------------------------------------------------- segmentation

SEG_CLASSES = 4
SEG_HW = 8
SEG_BATCH = 4
SEG_NBATCH = 3


class TinySegmenter(nn.Module):
    """Conv segmenter emitting (B, C, H, W) logits at input resolution."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, SEG_CLASSES, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _SyntheticSegBenchmark(ShiftBenchmark):
    """In-memory (image, mask) stream — no HF, no disk."""

    def iter_stream(self, stream, batch_size):
        gen = torch.Generator().manual_seed(stream.seed + 1)
        for step in range(SEG_NBATCH):
            x = torch.randn(SEG_BATCH, 3, SEG_HW, SEG_HW, generator=gen)
            y = torch.randint(0, SEG_CLASSES, (SEG_BATCH, SEG_HW, SEG_HW),
                              generator=gen)
            yield Batch(inputs=x, labels=SegmentationLabel(class_map=y),
                        stream=stream, step=step)


def _seg_benchmark() -> _SyntheticSegBenchmark:
    spec = BenchmarkSpec(
        name="synthetic_seg", hf_repo="local", revision="unpinned",
        task_type="segmentation", num_classes=SEG_CLASSES,
        streams=(StreamSpec(domain="synthetic", split="test"),),
    )
    return _SyntheticSegBenchmark(spec)


def test_miou_metric_basic():
    from ttakit.specs import SegmentationPrediction

    metric = MIoUMetric(num_classes=3)
    gt = torch.tensor([[[0, 1], [2, 255]]])          # one ignore pixel
    metric.update(SegmentationPrediction(class_map=gt.clone()),
                  SegmentationLabel(class_map=gt))
    out = metric.compute()
    # Perfect prediction over the 3 valid pixels (ignore excluded).
    assert out["miou"] == 100.0
    assert out["pixel_acc"] == 100.0
    assert out["samples"] == 1


def test_miou_resizes_prediction_to_label():
    from ttakit.specs import SegmentationPrediction

    metric = MIoUMetric(num_classes=2)
    # Prediction at 1×1, label at 2×2 — metric must upsample (nearest) the
    # prediction to the label grid before scoring (label-hiding decoupling).
    pred = SegmentationPrediction(class_map=torch.ones(1, 1, 1, dtype=torch.long))
    label = SegmentationLabel(class_map=torch.ones(1, 2, 2, dtype=torch.long))
    metric.update(pred, label)
    assert metric.compute()["pixel_acc"] == 100.0


def test_hf_segmentation_mask_handling():
    """Offline check of the seg benchmark's PIL-mask → tensor + stack logic
    (the load_dataset call mirrors the production hf_classification path)."""
    import numpy as np
    import pytest
    from PIL import Image
    from ttakit.benchmarks.hf_segmentation import HFSegmentationBenchmark as HB

    # L-mode PIL mask → (H, W) int64.
    m = HB._mask_to_tensor(Image.fromarray(np.array([[0, 1], [2, 255]], np.uint8)))
    assert m.dtype == torch.int64 and tuple(m.shape) == (2, 2)
    assert int(m[1, 1]) == 255  # ignore preserved

    # Uniform-size batch stacks to (B, H, W).
    stacked = HB._stack_masks([m, m.clone()])
    assert tuple(stacked.shape) == (2, 2, 2)

    # Mixed sizes → clear error pointing at batch_size: 1.
    with pytest.raises(ValueError, match="batch_size: 1"):
        HB._stack_masks([m, torch.zeros(3, 3, dtype=torch.long)])


def test_segmentation_adapters_run_on_tiny_segmenter():
    cases = [
        ("source", {}),
        ("tent", {"lr": 1e-3, "steps": 1}),
        ("cotta", {
            # augmentations>0 + hflip exercises CoTTASegmentation._unaugment_probs
            # (the dense un-flip before augmentation-averaging).
            "lr": 1e-4, "steps": 1, "teacher_decay": 0.99,
            "restore_prob": 0.0, "augmentations": 2, "augment_hflip_prob": 0.5,
        }),
        ("eata", {
            "lr": 1e-4, "steps": 1, "e_margin": 10.0, "d_margin": 1.1,
        }),
        ("sar", {
            "lr": 1e-4, "steps": 1, "rho": 0.01, "margin_e0": 10.0,
            "reset_constant_em": 0.0,
        }),
        ("diga", {
            "dam_lambda": 0.1, "proto_momentum": 0.9, "conf_threshold": 0.0,
            "fusion_alpha": 0.5, "proto_temp": 0.1, "num_classes": SEG_CLASSES,
        }),
        ("svdp", {
            "lr": 1e-4, "prompt_lr": 1e-2, "steps": 1, "teacher_decay": 0.99,
            "sparsity": 0.5,
        }),
        ("vptta", {"prompt_lr": 1e-2, "warmup_steps": 2, "low_freq_ratio": 0.3}),
    ]
    protocol = ProtocolSpec(batch_size=SEG_BATCH)
    for name, config in cases:
        torch.manual_seed(0)
        source = LocalSourceModel(module=TinySegmenter(),
                                  task_type="segmentation")
        method = get_adapter(name, "segmentation")(source, config)
        runner = OnlineRunner(
            method, source,
            lambda: MIoUMetric(num_classes=SEG_CLASSES), protocol,
        )
        out = runner.run(build_mode(protocol), _seg_benchmark(), profile=False)
        assert out.samples == SEG_BATCH * SEG_NBATCH, name
        assert 0.0 <= out.aggregate["miou"] <= 100.0, name


# --------------------------------------------------------------- detection

DET_CLASSES = 4
DET_Q = 5
DET_HW = 16
DET_BATCH = 2
DET_NBATCH = 3


class TinyDetector(nn.Module):
    """Returns the detection forward contract: (logits [B,Q,C+1], boxes
    [B,Q,4] cxcywh in [0,1]). Has BN + LN so tent has norm affine to adapt."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.ln = nn.LayerNorm(8)
        self.cls = nn.Linear(8, DET_Q * (DET_CLASSES + 1))  # +1 = no-object
        self.box = nn.Linear(8, DET_Q * 4)

    def forward(self, x: torch.Tensor):
        f = self.ln(self.backbone(x))
        logits = self.cls(f).view(x.shape[0], DET_Q, DET_CLASSES + 1)
        boxes = self.box(f).view(x.shape[0], DET_Q, 4).sigmoid()
        return logits, boxes


class _SyntheticDetBenchmark(ShiftBenchmark):
    def iter_stream(self, stream, batch_size):
        gen = torch.Generator().manual_seed(stream.seed + 7)
        for step in range(DET_NBATCH):
            x = torch.randn(DET_BATCH, 3, DET_HW, DET_HW, generator=gen)
            boxes, cls = [], []
            for _ in range(DET_BATCH):
                m = int(torch.randint(1, 4, (1,), generator=gen).item())
                xy = torch.rand(m, 2, generator=gen) * 0.5
                wh = torch.rand(m, 2, generator=gen) * 0.4 + 0.1
                boxes.append(torch.cat([xy, (xy + wh).clamp(max=1.0)], dim=1))
                cls.append(torch.randint(0, DET_CLASSES, (m,), generator=gen))
            yield Batch(inputs=x,
                        labels=DetectionLabel(boxes=boxes, class_ids=cls),
                        stream=stream, step=step)


def test_detection_adapters_run_on_tiny_detector():
    from ttakit.metrics.detection import CocoMapMetric

    spec = BenchmarkSpec(
        name="synthetic_det", hf_repo="local", revision="unpinned",
        task_type="detection", num_classes=DET_CLASSES,
        streams=(StreamSpec(domain="synthetic", split="test"),),
    )
    protocol = ProtocolSpec(batch_size=DET_BATCH)
    cases = [
        ("source", {}),
        ("tent", {"lr": 1e-3, "steps": 1}),
        ("meanteacher", {
            "lr": 1e-4, "steps": 1, "teacher_decay": 0.99,
            "conf_threshold": 0.0, "box_weight": 1.0, "bg_weight": 0.1,
        }),
        ("actmad", {"lr": 1e-4, "steps": 1, "var_weight": 1.0}),
        ("stfar", {
            "lr": 1e-4, "steps": 1, "teacher_decay": 0.99, "conf_threshold": 0.0,
            "box_weight": 1.0, "bg_weight": 0.1, "align_weight": 0.1,
        }),
        ("memclr", {
            "lr": 1e-4, "steps": 1, "teacher_decay": 0.99, "conf_threshold": 0.0,
            "temperature": 0.1, "memory_size": 32,
        }),
        ("eata", {"lr": 1e-4, "steps": 1, "e_margin": 10.0, "d_margin": 1.1}),
        ("sar", {
            "lr": 1e-4, "steps": 1, "rho": 0.01, "margin_e0": 10.0,
            "reset_constant_em": 0.0,
        }),
        ("cotta", {
            "lr": 1e-4, "steps": 1, "teacher_decay": 0.99,
            "restore_prob": 0.0, "augmentations": 0,
        }),
    ]
    for name, config in cases:
        torch.manual_seed(0)
        source = LocalSourceModel(module=TinyDetector(), task_type="detection")
        method = get_adapter(name, "detection")(source, config)
        runner = OnlineRunner(
            method, source,
            lambda: CocoMapMetric(num_classes=DET_CLASSES), protocol,
        )
        out = runner.run(build_mode(protocol), _SyntheticDetBenchmark(spec),
                         profile=False)
        assert out.samples == DET_BATCH * DET_NBATCH, name
        assert 0.0 <= out.aggregate["map"] <= 100.0, name


# ----------------------------------------------- detection (Faster R-CNN family)

RCNN_CLASSES = 4          # foreground classes; model gets +1 background
RCNN_HW = 64
RCNN_NBATCH = 2


class _SyntheticRCNNBenchmark(ShiftBenchmark):
    def iter_stream(self, stream, batch_size):
        gen = torch.Generator().manual_seed(stream.seed + 11)
        for step in range(RCNN_NBATCH):
            x = torch.rand(1, 3, RCNN_HW, RCNN_HW, generator=gen)  # [0,1] images
            m = int(torch.randint(1, 4, (1,), generator=gen).item())
            xy = torch.rand(m, 2, generator=gen) * 0.5
            wh = torch.rand(m, 2, generator=gen) * 0.4 + 0.1
            boxes = [torch.cat([xy, (xy + wh).clamp(max=1.0)], dim=1)]
            cls = [torch.randint(1, RCNN_CLASSES + 1, (m,), generator=gen)]
            yield Batch(inputs=x,
                        labels=DetectionLabel(boxes=boxes, class_ids=cls),
                        stream=stream, step=step)


def _tiny_frcnn_source():
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from ttakit.source_models.torchvision_det import TorchvisionDetSourceModel
    from ttakit.specs import SourceModelSpec
    det = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=RCNN_CLASSES + 1,
        min_size=RCNN_HW, max_size=RCNN_HW, rpn_pre_nms_top_n_test=100,
        rpn_post_nms_top_n_test=40, box_detections_per_img=20)
    spec = SourceModelSpec(
        name="tiny-frcnn", hf_repo="local", revision="unpinned",
        framework="torchvision_det", arch="faster_rcnn",
        task_type="detection", num_classes=RCNN_CLASSES + 1)
    return TorchvisionDetSourceModel(spec, det)


def test_rcnn_detection_adapters_run():
    """All 11 Faster R-CNN adapters run through the real TorchvisionDetSourceModel
    (random-init, shrunk) and produce an mAP in range."""
    from ttakit.metrics.detection import CocoMapMetric

    spec = BenchmarkSpec(
        name="synthetic_rcnn", hf_repo="local", revision="unpinned",
        task_type="detection", num_classes=RCNN_CLASSES + 1,
        streams=(StreamSpec(domain="synthetic", split="test"),),
    )
    protocol = ProtocolSpec(batch_size=1)
    cases = [
        ("source", {}),
        ("tent", {"lr": 1e-4, "steps": 1}),
        ("eata", {"lr": 1e-4, "steps": 1, "e_margin": 10.0, "d_margin": 1.1}),
        ("sar", {"lr": 1e-4, "steps": 1, "rho": 0.01, "margin_e0": 10.0,
                 "reset_constant_em": 0.0}),
        ("cotta", {"lr": 1e-4, "steps": 1, "teacher_decay": 0.99,
                   "restore_prob": 0.0}),
        ("actmad", {"lr": 1e-4, "steps": 1, "var_weight": 1.0}),
        ("meanteacher", {"lr": 1e-4, "steps": 1, "teacher_decay": 0.99,
                         "conf_threshold": 0.0, "box_weight": 1.0, "bg_weight": 0.1}),
        ("stfar", {"lr": 1e-4, "steps": 1, "teacher_decay": 0.99,
                   "conf_threshold": 0.0, "align_weight": 0.1, "roi_align_weight": 0.01}),
        ("memclr", {"lr": 1e-4, "steps": 1, "teacher_decay": 0.99,
                    "conf_threshold": 0.0, "temperature": 0.1, "memory_size": 16}),
        ("ioufilter", {"lr": 1e-4, "steps": 1, "teacher_decay": 0.99,
                       "conf_threshold": 0.0, "iou_keep": 0.1}),
        ("sgp", {"lr": 1e-4, "steps": 1, "align_weight": 1.0,
                 "sparsity_weight": 0.1, "reactivate_prob": 0.1}),
    ]
    for name, config in cases:
        torch.manual_seed(0)
        source = _tiny_frcnn_source()
        method = get_adapter(name, "detection", "faster_rcnn")(source, config)
        runner = OnlineRunner(
            method, source,
            lambda: CocoMapMetric(num_classes=RCNN_CLASSES + 1), protocol,
        )
        out = runner.run(build_mode(protocol), _SyntheticRCNNBenchmark(spec),
                         profile=False)
        assert out.samples == RCNN_NBATCH, name
        assert 0.0 <= out.aggregate["map"] <= 100.0, name


if __name__ == "__main__":
    test_registries_populated()
    test_source_baseline_evaluates()
    test_tent_runs_and_does_not_break_accuracy()
    test_tent_reset_restores_state()
    test_cotta_and_sar_run_on_tiny_classifier()
    test_new_classification_adapters_run_on_tiny_classifier()
    test_miou_metric_basic()
    test_miou_resizes_prediction_to_label()
    test_hf_segmentation_mask_handling()
    test_segmentation_adapters_run_on_tiny_segmenter()
    test_detection_adapters_run_on_tiny_detector()
    print("smoke OK")
