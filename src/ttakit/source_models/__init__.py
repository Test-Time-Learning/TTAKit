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
from . import local  # always available

__all__ = ["SourceModel", "load_source_model"]
