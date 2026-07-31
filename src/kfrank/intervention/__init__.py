"""Metric-aligned file and line intervention primitives used by KFRank."""

from .exact import build_file_a0, build_line_a0
from .sparse_c2 import C2Selection

__all__ = ["C2Selection", "build_file_a0", "build_line_a0"]
