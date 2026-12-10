from .base import Batch, ShiftBenchmark, load_benchmark

try:
    from . import hf_classification  # noqa: F401
except ImportError:
    pass
try:
    from . import hf_segmentation  # noqa: F401
except ImportError:
    pass
try:
    from . import hf_detection  # noqa: F401
except ImportError:
    pass
from . import local  # always available

__all__ = ["Batch", "ShiftBenchmark", "load_benchmark"]
