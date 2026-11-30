# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""Device resolution helper for CUDA and Apple Silicon Metal (MPS)."""

from __future__ import annotations
import torch

def get_device() -> torch.device:
    """Return 'cuda' if NVIDIA GPU is present, 'mps' if Apple Silicon GPU is present, else 'cpu'."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()

__all__ = ["get_device", "DEVICE"]
