"""Graph-level kernel fusion for decode-sized chains (see compile.py)."""

from .backend import PreparedRegion, discover, prepare_model

__all__ = ["PreparedRegion", "discover", "prepare_model"]
