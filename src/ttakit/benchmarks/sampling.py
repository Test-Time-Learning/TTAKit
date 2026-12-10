"""Sampling index builders for :class:`SamplingSpec`.

Given a stream's class labels and a SamplingSpec, produce an ordered
list of dataset indices that the benchmark iterator will walk in order.
Each builder returns *exactly* ``N`` indices where ``N = len(labels)``,
so the stream length is invariant to sampling — only the composition
changes.

  - ``uniform``    : random permutation, seeded by ``StreamSpec.seed``.
  - ``dirichlet``  : class proportions ``p ~ Dir(alpha, ..., alpha)``;
                     low alpha → clumped class blocks (NOTE / CoTTA /
                     RoTTA temporal correlation).
  - ``tweak_one``  : ``k`` "hot" classes selected per domain
                     (deterministic in ``tweak_one_seed + domain``), or
                     supplied explicitly via ``tweak_one_hot_classes``;
                     hot classes appear gamma× more often than cold
                     classes (ODS label shift).

All builders are deterministic given ``(stream.seed, sampling fields,
stream.domain)``. The benchmark hash covers sampling, so different
sampling specs legitimately create different runs — not a breaking
reordering of the "same" run.

----

:class:`SamplingSpec` 的索引构造器。

给定一条流的标签列表和 SamplingSpec，返回一组有序的数据集索引 —— benchmark
迭代器会按这个顺序取样本。每个构造器*严格*返回 ``N = len(labels)`` 个索引，
所以改变采样方式不会改变流长度，只改变"组成"。

  - ``uniform``    ：随机置换，seed 由 ``StreamSpec.seed`` 决定。
  - ``dirichlet``  ：类别比例 ``p ~ Dir(alpha, ..., alpha)``；alpha 越小，
                     类别块越成簇（对应 NOTE/CoTTA/RoTTA 的时间相关性）。
  - ``tweak_one``  ：每 domain 选 ``k`` 个"热类"（由
                     ``tweak_one_seed + domain`` 确定），或通过
                     ``tweak_one_hot_classes`` 显式指定；热类出现频率是冷类
                     的 gamma 倍（对应 ODS 的 label shift）。

所有构造器在给定 ``(stream.seed, sampling 字段, stream.domain)`` 的条件下是
确定性的。benchmark hash 覆盖了 sampling，所以不同 sampling 配置属于不同运行
—— 不是把"同一次运行"打乱了顺序。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..specs import SamplingSpec, StreamSpec


def build_indices(labels: Sequence[int],
                   stream: StreamSpec,
                   sampling: SamplingSpec,
                   run_seed: int = 0) -> list[int]:
    """Dispatch on :class:`SamplingSpec.type` and return a len(labels)-long
    permutation of indices into ``labels``.

    This is the single entrypoint benchmarks call; adding a new sampling
    type means adding one branch here and one private ``_builder``.

    ----

    按 :class:`SamplingSpec.type` 分派，返回对 ``labels`` 的长度为
    ``len(labels)`` 的索引置换。benchmark 只调用这一个入口；新增采样类型
    等于：在这里加一个分支 + 实现一个私有 ``_builder``。
    """
    if sampling.type == "uniform":
        return _uniform(labels, stream.seed, run_seed)
    if sampling.type == "dirichlet":
        if sampling.dirichlet_alpha is None or sampling.dirichlet_alpha <= 0:
            raise ValueError(
                "SamplingSpec.dirichlet_alpha must be a positive float "
                "when type='dirichlet'."
            )
        return _dirichlet(labels, stream.seed, sampling.dirichlet_alpha, run_seed)
    if sampling.type == "tweak_one":
        if sampling.tweak_one_k is None or sampling.tweak_one_gamma is None:
            raise ValueError(
                "SamplingSpec.tweak_one_{k,gamma} must be set when "
                "type='tweak_one'."
            )
        return _tweak_one(labels, stream, sampling, run_seed)
    raise ValueError(f"Unknown SamplingSpec.type={sampling.type!r}")


def _draw_rng(stream_seed: int, run_seed: int) -> np.random.Generator:
    """RNG for the sample DRAW, folding the per-run ``run_seed`` into the
    per-stream ``stream.seed``.

    ``stream.seed`` lives in the (hashable) BenchmarkSpec and is therefore
    fixed across seeds — leaving it alone keeps every seed in the same
    leaderboard group. The run seed is mixed in here at draw time so that each
    of the 5 leaderboard seeds genuinely re-samples the stream (different
    order, different Dirichlet/tweak realization), which is what the multi-seed
    protocol is supposed to measure. A two-element seed lets NumPy's
    SeedSequence do the mixing.

    把每次运行的 ``run_seed`` 折进每条流的 ``stream.seed``。``stream.seed`` 在
    可哈希的 BenchmarkSpec 里、跨 seed 固定（保证同组），run_seed 只在抽样时
    混入，让 5 个 seed 真正重新采样这条流——这才是多 seed 协议本该测的方差。
    """
    return np.random.default_rng([int(stream_seed), int(run_seed)])


# ---------------------------------------------------------------- uniform

def _uniform(labels: Sequence[int], seed: int, run_seed: int = 0) -> list[int]:
    """Baseline i.i.d. shuffle. TENT / EATA / SAR default.

    基线 i.i.d. 打乱。TENT / EATA / SAR 的默认设定。
    """
    rng = _draw_rng(seed, run_seed)
    idx = np.arange(len(labels))
    rng.shuffle(idx)
    return idx.tolist()


# -------------------------------------------------------------- dirichlet

def _dirichlet(labels: Sequence[int], seed: int, alpha: float,
                run_seed: int = 0) -> list[int]:
    """Bucket-and-draw sampling with Dirichlet class proportions.

    Algorithm:

    1. Bucket indices by class (with within-class shuffling for
       reproducibility).
    2. Draw a single ``Dir(alpha, ..., alpha)`` to get the class
       proportions for the whole stream.
    3. Sample one index at a time: pick a class by current proportions,
       pop an index from that class's bucket. When a class exhausts,
       dynamically renormalize over the remaining live classes.

    This yields clumpier label sequences than "multinomial-over-classes
    per sample" — for small alpha, you see long runs of the same class.

    ----

    基于桶抽样 + Dirichlet 类别比例的采样。

    算法：

    1. 按类别把索引分桶（桶内随机打乱保证可复现）。
    2. 抽一次 ``Dir(alpha, ..., alpha)`` 得到整条流的类别比例。
    3. 一次一个索引：按当前比例挑一个类别，从它的桶里弹出一个索引；
       某个类桶空了就对剩余活类重新归一化。

    相比 "每个样本做一次 multinomial" 的做法，这种方式产生更成簇的标签序列
    —— alpha 小的时候同类会连着出现很长一段。
    """
    rng = _draw_rng(seed, run_seed)
    labels_arr = np.asarray(labels)
    classes = np.unique(labels_arr)
    n_classes = len(classes)

    # Per-class index buckets, shuffled within-class. This fixes the
    # order in which samples from the same class appear — crucial for
    # reproducibility across re-runs of the same seed.
    # 按类别的索引桶，桶内打乱一次。这固定了"同类样本"内部的出现顺序，
    # 对跨次运行的可复现性至关重要。
    buckets: dict[int, list[int]] = {}
    for c in classes:
        inds = np.flatnonzero(labels_arr == c).tolist()
        rng.shuffle(inds)
        buckets[int(c)] = inds

    # Whole-stream Dirichlet draw. One shot, not per-sample.
    # 整条流的 Dirichlet 抽样，一次性得到类别比例（不是逐样本抽）。
    proportions = rng.dirichlet([alpha] * n_classes)

    out: list[int] = []
    remaining = len(labels_arr)
    while remaining > 0:
        # Renormalize over classes that still have samples. A class
        # that has been fully consumed drops to 0 weight.
        # 只在还有样本的类上归一化；已被取空的类权重置 0。
        mass = np.array([
            proportions[i] if buckets[int(c)] else 0.0
            for i, c in enumerate(classes)
        ])
        total = mass.sum()
        if total <= 0:
            # Degenerate fallback — should be unreachable unless every
            # alpha rounded to zero. Drain an arbitrary live bucket.
            # 退化兜底 —— 基本不可达，除非所有 alpha 都被舍入成 0。
            # 直接从任意活桶里取一个。
            live = [int(c) for c in classes if buckets[int(c)]]
            out.append(buckets[live[0]].pop())
            remaining -= 1
            continue
        mass /= total
        pick = rng.choice(n_classes, p=mass)
        c = int(classes[pick])
        out.append(buckets[c].pop())
        remaining -= 1

    return out


# --------------------------------------------------------------- tweak_one

def _tweak_one(labels: Sequence[int], stream: StreamSpec,
                sampling: SamplingSpec, run_seed: int = 0) -> list[int]:
    """ODS-style label shift via k "hot" classes per domain.

    Hot-class selection is seeded by ``(tweak_one_seed, stream.domain)``
    so all seeds of the same domain share the same hot set (for
    reproducibility), but different domains pick different hot classes
    (so each domain experiences a different label-shift).

    ----

    ODS 风格的 label shift：每 domain 选 k 个"热类"。

    热类选择由 ``(tweak_one_seed, stream.domain)`` 播种 —— 同 domain 的不同
    seed 会选出相同的热类（保证可复现），但不同 domain 会选出不同的热类
    （让每个 domain 承受不同的 label shift）。
    """
    labels_arr = np.asarray(labels)
    classes = np.unique(labels_arr)
    n_classes = len(classes)
    # Clamp k to total class count — tweaking 20 classes when only 10
    # exist is equivalent to "all classes hot", which we silently
    # handle here instead of erroring out.
    # 把 k 限到类别总数 —— 当只有 10 个类却要 tweak 20 时，等价于"全热"，
    # 这里静默处理而不是报错。
    k = min(sampling.tweak_one_k, n_classes)

    explicit = _explicit_hot_classes(sampling, stream.domain)
    if explicit is not None:
        hot = set(int(c) for c in explicit if int(c) in set(classes.tolist()))
        if not hot:
            raise ValueError(
                f"tweak_one_hot_classes for domain={stream.domain!r} has no "
                f"classes present in this stream."
            )
    else:
        # Deterministic hot-class selection per domain. Distinct from the
        # stream-sample RNG so seeds and hot classes decouple cleanly.
        # 按 domain 确定性选出热类。与"流内采样 RNG"隔离，让 seed 和热类解耦。
        sel_seed = _mix_seed(sampling.tweak_one_seed, stream.domain)
        sel_rng = np.random.default_rng(sel_seed)
        hot = set(int(c) for c in sel_rng.choice(classes, size=k, replace=False))

    # Per-class weights. Hot classes get gamma×, cold classes get 1×.
    # Normalized into a probability vector.
    # 每类的权重：热类乘 gamma，冷类乘 1，归一化为概率向量。
    gamma = float(sampling.tweak_one_gamma)
    weights = np.array([
        gamma if int(c) in hot else 1.0
        for c in classes
    ])
    weights /= weights.sum()

    # Same bucket-and-draw loop as dirichlet — the only difference is
    # the source of the class-level weights. The hot-class SELECTION above
    # stays fixed across seeds (it defines the benchmark's label shift); only
    # the DRAW folds in run_seed so each seed re-samples.
    # 与 dirichlet 完全一致的"桶 + 抽"循环，区别仅在于权重来源不同。上面的
    # 热类"选择"跨 seed 固定（它定义了 benchmark 的 label shift）；只有这里的
    # "抽样"混入 run_seed，让每个 seed 重新采样。
    rng = _draw_rng(stream.seed, run_seed)
    buckets: dict[int, list[int]] = {}
    for c in classes:
        inds = np.flatnonzero(labels_arr == c).tolist()
        rng.shuffle(inds)
        buckets[int(c)] = inds

    out: list[int] = []
    remaining = len(labels_arr)
    while remaining > 0:
        mass = np.array([
            weights[i] if buckets[int(c)] else 0.0
            for i, c in enumerate(classes)
        ])
        total = mass.sum()
        if total <= 0:
            live = [int(c) for c in classes if buckets[int(c)]]
            out.append(buckets[live[0]].pop())
            remaining -= 1
            continue
        mass /= total
        pick = rng.choice(n_classes, p=mass)
        c = int(classes[pick])
        out.append(buckets[c].pop())
        remaining -= 1
    return out


# ------------------------------------------------------------------ utils

def _mix_seed(base: int, tag: str) -> int:
    """Fold a string tag into an integer seed deterministically.

    We avoid Python's built-in ``hash()`` because it's randomized
    across interpreter runs (``PYTHONHASHSEED``). A tiny DJB-style
    rolling hash plus a Knuth multiplicative mix gives a stable 32-bit
    seed suitable for numpy's default_rng.

    ----

    把字符串 tag 折叠进一个确定性整数 seed。

    不用 Python 的内置 ``hash()`` —— 它在不同解释器实例间会被随机化
    （受 ``PYTHONHASHSEED`` 影响）。这里用一个简单的 DJB 风格滚动哈希 +
    Knuth 乘法混合，生成稳定的 32 位 seed，可直接给 numpy default_rng。
    """
    h = 0
    for ch in tag:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return (base * 2654435761 + h) & 0xFFFFFFFF


def _explicit_hot_classes(sampling: SamplingSpec,
                          domain: str) -> tuple[int, ...] | None:
    if sampling.tweak_one_hot_classes is None:
        return None
    mapping = dict(sampling.tweak_one_hot_classes)
    return mapping.get(domain)
