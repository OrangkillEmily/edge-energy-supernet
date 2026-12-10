"""Utilities for reproducible random seed configuration across CPU, GPU, and Edge environments."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix random seeds for reproducible experiments across Python, NumPy, and PyTorch.

    PyTorch import is wrapped in a ``try/except ImportError`` block so that scripts
    can run cleanly on lightweight Edge deployments (e.g., Docker or Termux) where
    only ``onnxruntime`` is installed without ``torch``.

    Args:
        seed: Non-negative integer seed value. Defaults to 42.
        deterministic: If True, configures cuDNN for deterministic execution and
            disables cuDNN auto-tuner benchmarking. Defaults to True.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
