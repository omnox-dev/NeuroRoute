"""NeuroRoute in-process SDK and CLI."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if _BACKEND_DIR.exists() and str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from .sdk import NeuroRoute  # noqa: E402

__version__ = "0.1.0"
__all__ = ["NeuroRoute", "__version__"]
