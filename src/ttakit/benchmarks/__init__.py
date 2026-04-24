from .base import Batch, ShiftBenchmark, load_benchmark

try:
    from . import hf_classification  # noqa: F401
except ImportError:
    pass
from . import local  # always available

__all__ = ["Batch", "ShiftBenchmark", "load_benchmark"]
