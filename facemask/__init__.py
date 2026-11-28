from .config import CLASSES

__all__ = ["CLASSES", "MaskDetector"]
__version__ = "3.0.0"


def MaskDetector(*args, **kwargs):  # noqa: N802 - lazy import keeps TF out of `import facemask`
    from .pipeline import MaskDetector as _M
    return _M(*args, **kwargs)
