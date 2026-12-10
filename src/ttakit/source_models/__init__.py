from .base import SourceModel, load_source_model

# Register loaders on import.
try:
    from . import timm_hf  # noqa: F401
except ImportError:
    # timm may not be installed in Library-only environments.
    pass
try:
    from . import torchvision_hf  # noqa: F401
except ImportError:
    pass
try:
    from . import torchvision_det  # noqa: F401  (Faster R-CNN detection family)
except ImportError:
    pass
try:
    from . import transformers_hf  # noqa: F401
except ImportError:
    # transformers may not be installed in Library-only environments.
    pass
from . import local  # always available

__all__ = ["SourceModel", "load_source_model"]
