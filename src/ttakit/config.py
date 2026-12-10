"""YAML config loader — four sub-configs into one :class:`RunConfig`.

A reproduction YAML points to four sub-configs by path:

.. code-block:: yaml

    source_model: configs/source_models/augmix_wrn40_cifar10.yaml
    benchmark:    configs/benchmarks/cifar10_c.yaml
    adapter:      configs/adapters/tent.yaml
    protocol:     configs/protocols/online_batch64.yaml

Each sub-config can also be inlined as a dict (useful for tests or
programmatic overrides). The merged :class:`ProtocolSpec` owns both
adapter-facing knobs (``batch_size``, ``adapt_steps_per_batch``) and
stream-ordering (``mode``, ``reset_policy``, ...); sampling (Dirichlet,
tweak-one, ...) is nested under the benchmark sub-config.

HF repo IDs (e.g. ``WNJXYK/TTA-CIFAR-10-C``) are hard-coded in the
sub-configs — no templating, no ``user.yaml``, no env-var expansion.

----

YAML 配置加载器 —— 把四个子配置合并成一个 :class:`RunConfig`。

复现 YAML 用路径指向四个子配置（见上）。每个子配置也可以直接内联为 dict
（用于测试或程序化覆盖）。合并后的 :class:`ProtocolSpec` 同时持有 adapter
相关（``batch_size`` / ``adapt_steps_per_batch``）和 stream 排序
（``mode`` / ``reset_policy`` ...）的旋钮；采样（Dirichlet / tweak-one
等）则嵌套在 benchmark 子配置下。

HF 仓库 ID（如 ``WNJXYK/TTA-CIFAR-10-C``）直接硬编码在子配置里 —— 没有
模板、没有 ``user.yaml``、没有环境变量展开。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .specs import (
    BenchmarkSpec,
    ProtocolSpec,
    SamplingSpec,
    SourceModelSpec,
    StreamSpec,
)


def _load_yaml(path: Path) -> dict:
    """Read a YAML file into a dict. Empty file → empty dict.

    读取 YAML 为 dict；空文件返回空 dict。
    """
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


# ---------------------------------------------------------------- specs

def _streams_from_list(lst) -> tuple[StreamSpec, ...]:
    """Turn a list of stream dicts into a tuple of :class:`StreamSpec`.

    Frozen dataclass → tuple (not list) so :class:`BenchmarkSpec` stays
    hashable.

    把 stream dict 列表转换成 :class:`StreamSpec` 元组。使用 tuple（非 list）
    让 :class:`BenchmarkSpec` 保持可哈希。
    """
    return tuple(StreamSpec(**item) for item in (lst or ()))


def load_source_model_spec(raw: dict) -> SourceModelSpec:
    """Build :class:`SourceModelSpec` from a raw dict.

    Coerces ``normalization_mean`` / ``normalization_std`` from list to
    tuple — YAML parses them as lists, but the spec is frozen and needs
    hashable fields.

    ----

    用原始 dict 构造 :class:`SourceModelSpec`。把 ``normalization_mean`` /
    ``normalization_std`` 从 list 强制转 tuple —— YAML 解析成 list，但
    frozen spec 要求字段可哈希。
    """
    raw = dict(raw)
    for k in ("normalization_mean", "normalization_std"):
        if k in raw and isinstance(raw[k], list):
            raw[k] = tuple(raw[k])
    return SourceModelSpec(**raw)


def load_sampling_spec(raw: dict | None) -> SamplingSpec:
    """Build :class:`SamplingSpec` from a raw dict (or empty default).

    Omitting ``sampling:`` in a benchmark YAML is equivalent to
    ``type: uniform`` — the most common case.

    用 dict 构造 :class:`SamplingSpec`；dict 为空/None 时返回默认
    ``uniform``。benchmark YAML 不写 ``sampling:`` 等价于
    ``type: uniform`` —— 这是最常见情况。
    """
    if not raw:
        return SamplingSpec()
    raw = dict(raw)
    hot = raw.get("tweak_one_hot_classes")
    if isinstance(hot, dict):
        raw["tweak_one_hot_classes"] = tuple(
            (str(domain), tuple(int(c) for c in classes))
            for domain, classes in sorted(hot.items())
        )
    return SamplingSpec(**raw)


def load_benchmark_spec(raw: dict) -> BenchmarkSpec:
    """Build :class:`BenchmarkSpec`, including nested streams + sampling.

    构造 :class:`BenchmarkSpec`，并解析嵌套的 streams + sampling。
    """
    raw = dict(raw)
    raw["streams"] = _streams_from_list(raw.get("streams"))
    # Coerce class_names list → tuple for hashability.
    # class_names 从 list 转 tuple，保持可哈希。
    if "class_names" in raw and isinstance(raw["class_names"], list):
        raw["class_names"] = tuple(raw["class_names"])
    raw["sampling"] = load_sampling_spec(raw.get("sampling"))
    return BenchmarkSpec(**raw)


def load_protocol_spec(raw: dict) -> ProtocolSpec:
    """Build :class:`ProtocolSpec`, coercing list fields → tuples.

    ``domains`` / ``severities`` appear in YAML as lists; the spec is
    frozen so we need tuples. ``custom_params`` may appear as a dict
    and we pack it into a tuple of pairs.

    ----

    构造 :class:`ProtocolSpec`，把 list 字段强制转成 tuple。``domains`` /
    ``severities`` 在 YAML 里是 list，frozen spec 要求 tuple。
    ``custom_params`` 可能以 dict 形式出现，这里把它压平成键值对元组。
    """
    raw = dict(raw)
    for k in ("domains", "severities"):
        if k in raw and isinstance(raw[k], list):
            raw[k] = tuple(raw[k])
    if "custom_params" in raw and isinstance(raw["custom_params"], dict):
        raw["custom_params"] = tuple(raw["custom_params"].items())
    return ProtocolSpec(**raw)


# ------------------------------------------------------------- top-level

@dataclass
class RunConfig:
    """Fully-resolved reproduction config — what the orchestrator consumes.

    完整解析后的复现配置 —— orchestrator 直接消费这个对象。
    """
    source_model: SourceModelSpec
    benchmark: BenchmarkSpec
    protocol: ProtocolSpec
    # Adapter name (registry key). Kept separate from adapter_config
    # because the registry lookup happens per seed (one adapter
    # instance per seed).
    # adapter 注册名。与 adapter_config 分开存放：注册查询每 seed 进行一次
    # （每 seed 实例化一份 adapter）。
    adapter: str
    # The adapter's hyperparameter dict (everything except "name").
    # adapter 的超参 dict（除 "name" 外的所有字段）。
    adapter_config: dict
    # Tuple of integer seeds — orchestrator loops over these.
    # 整数 seed 元组 —— orchestrator 遍历它们。
    seeds: tuple[int, ...]
    # Human-readable identifiers derived from the leaf YAML filename
    # (e.g. ``cifar10_c`` / ``online_batch64``). Used to compose
    # result filenames; ``inline`` when a sub-config is given as a
    # dict instead of a path.
    # 来源 YAML 文件 basename 的可读 ID（如 ``cifar10_c`` /
    # ``online_batch64``），用于拼出结果文件名；子配置以 dict 内联时
    # 取值为 ``inline``。
    benchmark_id: str = "inline"
    protocol_id: str = "inline"


def _resolve(path_or_inline: Any, base: Path) -> dict:
    """Accept either a path-relative-to-base or an inline dict.

    Lets tests inline sub-configs while production YAMLs stay file-based.

    同时接受"相对 base 的路径"或"内联 dict"。让测试可以直接内联子配置，
    而生产 YAML 继续走文件路径。
    """
    if isinstance(path_or_inline, dict):
        return path_or_inline
    p = Path(path_or_inline)
    if not p.is_absolute():
        p = base / p
    return _load_yaml(p)


def _resolve_id(path_or_inline: Any) -> str:
    """Leaf YAML basename (without ``.yaml``) — used as a human-readable id
    in result filenames. Returns ``"inline"`` when the sub-config is given
    as a dict instead of a path.

    叶子 YAML 的 basename（去掉 ``.yaml``），作为结果文件名里的可读 ID；
    若子配置以 dict 形式内联，返回 ``"inline"``。
    """
    if isinstance(path_or_inline, dict):
        return "inline"
    return Path(path_or_inline).stem


def load_run_config(path: str | Path) -> RunConfig:
    """Load a reproduction YAML and fully resolve all sub-configs.

    Path resolution: sub-config paths in the YAML are resolved relative
    to the repo root — we walk up from the reproduction YAML until we
    find a directory containing ``configs/``. This makes ``ttakit run
    configs/reproductions/foo.yaml`` and ``ttakit run /abs/path/foo.yaml``
    both work without requiring a CWD pinned to the repo root.

    ----

    加载一份复现 YAML，并把所有子配置完整解析出来。

    路径解析：YAML 里的子配置路径是"相对 repo 根"的 —— 我们从复现 YAML 所
    在目录向上查，直到找到含 ``configs/`` 的目录。这样 ``ttakit run
    configs/reproductions/foo.yaml`` 和 ``ttakit run /abs/path/foo.yaml`` 都
    能用，不要求 CWD 在 repo 根目录。
    """
    path = Path(path).resolve()
    raw = _load_yaml(path)

    # All refs are resolved relative to the repo root (the parent of
    # the reproductions/ directory by convention). Walk up at most 4
    # levels — enough for "configs/reproductions/foo.yaml" and also
    # for deeper per-project layouts.
    # 所有引用相对 repo 根解析。向上最多查 4 层 —— 够 "configs/reproductions/
    # foo.yaml" 用，也够更深的项目布局用。
    root = path
    for _ in range(4):
        if (root.parent / "configs").exists():
            root = root.parent
            break
        root = root.parent

    adapter_raw = _resolve(raw["adapter"], root)
    return RunConfig(
        source_model=load_source_model_spec(_resolve(raw["source_model"], root)),
        benchmark=load_benchmark_spec(_resolve(raw["benchmark"], root)),
        protocol=load_protocol_spec(_resolve(raw["protocol"], root)),
        adapter=adapter_raw["name"],
        # Everything in the adapter YAML except "name" is the
        # hyperparameter dict passed to the TTAMethod constructor.
        # adapter YAML 里除 "name" 之外的所有键值对，就是传给 TTAMethod
        # 构造器的超参 dict。
        adapter_config={k: v for k, v in adapter_raw.items() if k != "name"},
        seeds=tuple(raw.get("seeds", [0])),
        benchmark_id=_resolve_id(raw["benchmark"]),
        protocol_id=_resolve_id(raw["protocol"]),
    )
