"""Frozen, hashable specs — the data model for every TTA run.

Specs are the five axes that together identify a run: source model,
benchmark (with its sampling), protocol (mode + reset policy), stream,
and seed. Every spec is a frozen dataclass so its `hash()` is stable
and safe to embed in result filenames. Swap a single field, get a
different hash, get a different leaderboard row.

`task_type` is a first-class axis that flows through every spec and
every plugin registration — adapters, benchmarks, metrics, and loaders
all key on `(name, task_type)` or inspect it explicitly.

----

规范对象（specs）—— 所有 TTA 实验的数据模型。

五个维度共同唯一确定一次运行：source model、benchmark（含其采样配置）、
protocol（模式 + 重置策略）、stream、seed。每个 spec 都是 frozen dataclass，
因此它的 `hash()` 稳定可重复，可以安全地编码进结果文件名。任一字段变化 →
hash 变化 → leaderboard 上对应另一行。

`task_type` 是一等维度，贯穿所有 spec 和插件注册——adapter/benchmark/metric/
loader 都用 `(name, task_type)` 键或显式地检查 task_type。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import torch

# TaskType is the v1 classification/detection/segmentation enum. New
# task families (depth, pose, video, NLP) are added by extending this
# Literal and registering the matching MetricComputer / Prediction /
# Label dataclasses. No core changes needed.
#
# TaskType 是 v1 的任务枚举（分类/检测/分割）。新增任务族（深度估计、姿态、
# 视频、NLP 等）只需扩展这个 Literal 并注册对应的 MetricComputer/Prediction/
# Label dataclass，无需改动核心代码。
TaskType = Literal["classification", "detection", "segmentation"]


def _stable_hash(obj) -> str:
    """Deterministic 12-char sha256 prefix of an object's JSON form.

    `sort_keys=True` makes dict ordering irrelevant; `default=str`
    lets us fold nested dataclasses / tuples uniformly. The result is
    a short, filename-safe identifier.

    对对象的 JSON 形式取 sha256，截取前 12 个十六进制字符。
    `sort_keys=True` 保证字典顺序不影响结果；`default=str` 用字符串序列化
    兜底嵌套的 dataclass / tuple。结果是一个短的、可安全做文件名的标识。
    """
    payload = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# ------------------------------------------------------------------ specs

@dataclass(frozen=True)
class SourceModelSpec:
    """Description of a pre-trained model under test.

    Every field is part of the hash — two CLIP checkpoints sharing a
    weight file but differing in `normalization_mean` are different
    source models as far as the leaderboard is concerned.

    被测预训练模型的描述。每个字段都参与 hash —— 两个共享权重文件但
    `normalization_mean` 不同的 CLIP 模型，对 leaderboard 而言是不同的
    source model。
    """
    # Human-readable short name, e.g. "augmix-wrn40-cifar10".
    # 人类可读短名。
    name: str
    # HF Hub repo id, pinned by `revision` (tag), never `main`.
    # HF Hub 仓库 ID，用 `revision`（tag）锁版本，不允许 `main`。
    hf_repo: str
    # Git tag on the HF repo ("v1.0" / "v1.1" / ...). Required.
    # HF 仓库上的 git tag（"v1.0" / "v1.1" 等），必填。
    revision: str
    # Which loader in `src/ttakit/source_models/` handles this model.
    # 指定由 `src/ttakit/source_models/` 下哪个 loader 加载。
    framework: Literal["timm", "transformers", "torchvision", "open_clip",
                        "ultralytics", "torchvision_hf", "local"] = "timm"
    task_type: TaskType = "classification"
    # Architecture name for non-timm loaders (torchvision_hf / open_clip / ...).
    # 非 timm 加载器所需的架构名称。
    arch: Optional[str] = None
    # Raw timm model identifier (e.g. "resnet50"); only meaningful when
    # framework == "timm".
    # 直接传给 timm 的模型名；仅在 framework == "timm" 时使用。
    timm_model_name: Optional[str] = None
    # Input tensor size (assume square). 32 for CIFAR, 224 for ImageNet.
    # 输入张量边长（方形）。CIFAR 用 32，ImageNet 用 224。
    input_size: int = 224
    num_classes: int = 1000
    # Preprocessing normalization (channels). Part of the hash — a CLIP
    # model with different norms is a different source model.
    # 预处理归一化参数（每通道）。参与 hash —— 归一化不同的同权重 CLIP 会被
    # 视为不同 source model。
    normalization_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalization_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def hash(self) -> str:
        return _stable_hash(dataclasses.asdict(self))


@dataclass(frozen=True)
class StreamSpec:
    """One `(domain, severity, split)` tuple — a single evaluation stream.

    A benchmark is a tuple of StreamSpecs. `StreamSpec.id` is used as
    the per-stream key in result JSONs and in progress output.

    一个 `(domain, severity, split)` 元组 —— 一条评估流。
    benchmark 由若干 StreamSpec 组成。`StreamSpec.id` 作为 per-stream
    结果 JSON 的键和进度输出的标识。
    """
    # Corruption / shift type name: "gaussian_noise", "fog", "snow", ...
    # 腐化类型名："gaussian_noise" / "fog" / "snow" ...
    domain: str
    # HF dataset split name, typically "severity_5" for CIFAR-*-C.
    # HF dataset 的 split 名，CIFAR-*-C 通常是 "severity_5"。
    split: str
    # HF dataset config name (per-corruption config for CIFAR-*-C).
    # HF dataset 的 config 名（CIFAR-*-C 每种腐化一个 config）。
    config_name: Optional[str] = None
    # Corruption severity 1..5 (None for clean or non-severity benchmarks).
    # 腐化等级 1..5（无 severity 的基准为 None）。
    severity: Optional[int] = None
    # Per-stream seed — drives SamplingSpec determinism.
    # 该流的随机种子 —— 驱动 SamplingSpec 的确定性。
    seed: int = 0

    @property
    def id(self) -> str:
        """Short, filename-safe stream identifier ("gaussian_noise_sev5").

        短而可作文件名的流标识（例如 "gaussian_noise_sev5"）。
        """
        sev = f"_sev{self.severity}" if self.severity is not None else ""
        return f"{self.domain}{sev}"


@dataclass(frozen=True)
class SamplingSpec:
    """How a stream is sampled from its underlying dataset partition.

    Orthogonal to ProtocolSpec (which is about ordering/reset). NOTE-style
    class imbalance and ODS-style tweak-one shifts live here — they change
    *what the stream looks like*, not *when the adapter resets*.

    - ``uniform``    : i.i.d. shuffle, baseline.
    - ``dirichlet``  : temporal correlation via Dir(alpha) class proportions;
                       small alpha = strongly correlated (NOTE, CoTTA, RoTTA).
    - ``tweak_one``  : ODS tweak-one shift — a fixed set of k classes appears
                       gamma× more often in each domain, with the selection
                       varying per domain (seeded by ``tweak_one_seed``).

    ----

    描述一条 stream 如何从其数据分区中抽样得到。与 ProtocolSpec（控制顺序/
    重置）正交。NOTE 风格的类别不平衡、ODS 风格的 tweak-one 位移都属于这里
    —— 它们改变的是"流长什么样"，不是"adapter 什么时候重置"。

    - ``uniform``    ：i.i.d. 打乱，基线。
    - ``dirichlet``  ：通过 Dir(alpha) 得到类别比例，实现时间相关性；
                       alpha 越小越相关（NOTE/CoTTA/RoTTA）。
    - ``tweak_one``  ：ODS 的 tweak-one label shift —— 每个 domain 选出 k 个
                       "热类"，它们出现的频率是冷类的 gamma 倍；热类选择
                       由 ``tweak_one_seed`` + ``stream.domain`` 确定。
    """
    type: Literal["uniform", "dirichlet", "tweak_one"] = "uniform"
    # dirichlet: concentration α. Small = clumpy, large = uniform-like.
    # dirichlet 的浓度参数 α。越小越成簇，越大越趋近均匀。
    dirichlet_alpha: Optional[float] = None
    # tweak_one (ODS): number of hot classes per domain.
    # tweak_one (ODS)：每个 domain 的热类个数。
    tweak_one_k: Optional[int] = None
    # tweak_one (ODS): frequency multiplier for hot classes (gamma >= 1).
    # tweak_one (ODS)：热类的频率倍数（gamma >= 1）。
    tweak_one_gamma: Optional[float] = None
    # tweak_one (ODS): seed for per-domain hot-class selection. Same
    # domain across seeds picks the same hot classes (reproducibility).
    # tweak_one (ODS)：每 domain 热类选择的 seed。同一 domain 在不同 seed
    # 间会选出相同的热类，以保证可复现。
    tweak_one_seed: int = 0
    # Optional explicit ODS hot-class map: ((domain, (classes...)), ...).
    # When present it overrides random per-domain hot-class selection.
    # 可选的 ODS 热类映射：((domain, (classes...)), ...)。设置后覆盖随机的
    # 每 domain 热类选择。
    tweak_one_hot_classes: Optional[tuple[tuple[str, tuple[int, ...]], ...]] = None

    def hash(self) -> str:
        return _stable_hash(dataclasses.asdict(self))


@dataclass(frozen=True)
class BenchmarkSpec:
    """A pinned benchmark: dataset identity + streams + sampling.

    `sampling` lives here (not on ProtocolSpec) because it describes
    the data the adapter sees, not the adapter's evaluation rules.

    一个被锁版本的 benchmark：数据集身份 + streams + 采样配置。
    `sampling` 挂在这里而不是 ProtocolSpec，因为它描述的是 adapter 看到的
    数据，而不是 adapter 的评估规则。
    """
    # Name of the benchmark LOADER (registry key), not the dataset.
    # E.g. "hf_classification" — one loader handles many datasets.
    # benchmark 加载器的注册键，不是数据集名称。例如 "hf_classification"
    # 一个 loader 可以服务多个数据集。
    name: str
    hf_repo: str
    revision: str
    task_type: TaskType
    num_classes: int
    # Optional class-name tuple — used by per-class metrics for human-
    # readable rows. Frozen as tuple so BenchmarkSpec stays hashable.
    # 可选的类别名元组 —— 供 per-class 指标打印人类可读行。用 tuple 以保持
    # BenchmarkSpec 可哈希。
    class_names: Optional[tuple[str, ...]] = None
    image_column: str = "image"
    label_column: str = "label"
    # Concrete streams this benchmark iterates (a tuple so the spec
    # stays hashable — don't pass lists at construction time).
    # 该 benchmark 会遍历的具体 streams。用 tuple 以保持 spec 可哈希 ——
    # 构造时不要传 list。
    streams: tuple[StreamSpec, ...] = ()
    sampling: SamplingSpec = field(default_factory=SamplingSpec)

    def hash(self) -> str:
        return _stable_hash(dataclasses.asdict(self))


@dataclass(frozen=True)
class ProtocolSpec:
    """Evaluation protocol — merged adapter-facing + stream-ordering knobs.

    The TTA literature calls the combined thing "protocol" ("online /
    episodic / continual with batch_size=64, 1 adapt step"), so we keep
    the two halves in one spec:

      - adapter-facing: batch_size, adapt_steps_per_batch, max_batch_size
      - stream-ordering: mode, reset_policy, domain/severity filters, ...

    Sampling distribution (Dirichlet, tweak-one, ...) lives on BenchmarkSpec,
    not here — it describes the data, not the adapter's evaluation rules.

    ----

    评估协议 —— 把 "对 adapter 的旋钮" 和 "对 stream 的排序旋钮" 合并到
    一起。TTA 文献里经常直接说 "protocol"（"online/episodic/continual，
    batch_size=64，1 步更新"），所以我们把这两半放进同一个 spec：

      - adapter 相关：batch_size、adapt_steps_per_batch、max_batch_size
      - stream 排序：mode、reset_policy、domain/severity 筛选……

    采样分布（Dirichlet、tweak-one 等）挂在 BenchmarkSpec 上，不在这里 ——
    因为它描述的是数据本身，不是 adapter 的评估规则。
    """
    # === adapter-facing ===
    # Protocol batch size — this is the "atomic" unit the mode driver
    # slices streams with; metrics are updated once per such batch.
    # 协议级 batch size —— 这是 mode driver 切流的"原子"单位；每个这样的
    # batch 会更新一次指标。
    batch_size: int
    # TTA update steps per batch (before re-forwarding for prediction).
    # 每个 batch 内的 TTA 更新步数（更新完再前向一次用于预测）。
    adapt_steps_per_batch: int = 1
    # Method-level cap (if the protocol batch exceeds it, the runner
    # chunks it into sub-batches transparently).
    # 方法层 batch 上限（当协议 batch 超过此值时，runner 会透明地切块）。
    max_batch_size: Optional[int] = None

    # === stream ordering ===
    # "online"   : single-stream-at-a-time, reset per `reset_policy`.
    # "episodic" : reset at every batch (TENT episodic setting).
    # "continual": all streams concatenated, never reset by default (CoTTA).
    # "gradual"  : severity ramps up/down over time (CoTTA gradual).
    # "interleaved": batches mix across domains (RoTTA).
    # "custom"   : dispatch via `custom_builder`.
    #
    # "online"     ：逐流评估，按 reset_policy 重置。
    # "episodic"   ：每 batch 重置（TENT 的 episodic 设定）。
    # "continual"  ：所有流拼接，默认不重置（CoTTA）。
    # "gradual"    ：severity 随时间渐变（CoTTA gradual）。
    # "interleaved"：batch 内跨 domain 混合（RoTTA）。
    # "custom"     ：通过 `custom_builder` 自定义。
    mode: Literal["online", "episodic", "continual",
                   "gradual", "interleaved", "custom"] = "online"
    reset_policy: Literal["never", "per_domain", "per_stream",
                           "every_n"] = "per_stream"
    # Used only when reset_policy == "every_n".
    # 仅在 reset_policy == "every_n" 时有意义。
    reset_every_n: Optional[int] = None

    # mode-specific knobs (ignored by modes that do not consume them):
    # 特定模式才用的旋钮（其它模式会忽略）：
    # "gradual_up"     : 1→2→3→4→5。
    # "gradual_cycle"  : 1→2→3→4→5→4→3→2→1。
    severity_schedule: Literal["direct", "gradual_up",
                                "gradual_cycle"] = "direct"
    # For `interleaved` mode: do we mix domains at batch or sample granularity.
    # interleaved 模式下：以 batch 还是 sample 为粒度混合 domain。
    interleave_granularity: Literal["batch", "sample"] = "batch"

    # stream filters (allow-lists; None means "all"):
    # stream 过滤（允许列表；None 表示"全部"）：
    domains: Optional[tuple[str, ...]] = None
    severities: Optional[tuple[int, ...]] = None
    # Optional cap on samples per scheduled stream/domain. Useful for smoke tests.
    # 每个被调度 stream/domain 的样本数上限。主要用于冒烟测试。
    per_domain_samples: Optional[int] = None

    # Protocol-level seed — note this is different from StreamSpec.seed
    # which drives sampling. The orchestrator also seeds torch/numpy/
    # random with the top-level `seeds:` in the reproduction YAML.
    # 协议级 seed —— 与驱动采样的 StreamSpec.seed 不同。顶层复现 YAML 里的
    # `seeds:` 会由 orchestrator 用来播种 torch/numpy/random。
    seed: int = 0
    custom_builder: Optional[str] = None
    # Dotted-path of custom mode builder and its params (as a tuple of
    # (key, value) pairs to stay hashable).
    # 自定义 mode 构造器的 dotted path 及其参数（用 (key, value) 元组列表
    # 保持可哈希）。
    custom_params: tuple[tuple[str, Any], ...] = ()

    def hash(self) -> str:
        return _stable_hash(dataclasses.asdict(self))


# ----------------------------------------------------------- predictions
#
# Per-task Prediction / Label dataclasses. Adapters return a Prediction
# matching their `task_type`; the runner feeds `(Prediction, Label)` to
# the MetricComputer.
#
# 分任务的 Prediction / Label dataclass。Adapter 返回与其 `task_type`
# 对应的 Prediction；runner 把 `(Prediction, Label)` 喂给 MetricComputer。

@dataclass
class ClassificationPrediction:
    # Argmax class id per sample. / 每样本 argmax 得到的类别 id。
    class_ids: torch.Tensor              # (B,) int64
    # Optional logits for downstream metrics (ECE, top-k).
    # 可选的 logits，供下游指标（ECE、top-k）使用。
    logits: Optional[torch.Tensor] = None  # (B, C) float32


@dataclass
class ClassificationLabel:
    class_ids: torch.Tensor              # (B,) int64


@dataclass
class DetectionPrediction:
    # Per-image lists — not stacked tensors — because N_i varies.
    # 按图像切分的 list（不是堆叠张量），因为每图目标数 N_i 不同。
    boxes: list                          # list[Tensor(N_i, 4)] xyxy
    class_ids: list                      # list[Tensor(N_i,)]
    scores: list                         # list[Tensor(N_i,)]
    # Optional instance masks. None for bbox-only detectors.
    # 可选的实例 mask。仅框检测器下为 None。
    masks: Optional[list] = None         # list[Tensor(N_i, H, W)] or None


@dataclass
class DetectionLabel:
    boxes: list                          # list[Tensor(N_i, 4)]
    class_ids: list                      # list[Tensor(N_i,)]
    masks: Optional[list] = None


@dataclass
class SegmentationPrediction:
    # Hard class map per pixel. / 每像素的硬类别图。
    class_map: torch.Tensor              # (B, H, W) int64


@dataclass
class SegmentationLabel:
    # ignore_index=255 by convention — metrics must mask it out.
    # 约定 ignore_index=255 —— 指标计算需跳过这些像素。
    class_map: torch.Tensor              # (B, H, W) int64; ignore_index=255
