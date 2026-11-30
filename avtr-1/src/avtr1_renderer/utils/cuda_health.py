# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""Device healthcheck with Apple Silicon MPS & CUDA support."""

from __future__ import annotations

import torch
from avtr1_renderer.utils.asyncio import run_in_thread
from avtr1_renderer.utils.device import get_device

class CudaHealthChecker:
    def __init__(self) -> None:
        self.device = get_device()
        self._stream = torch.cuda.Stream() if self.device.type == "cuda" else None

    def _probe(self) -> None:
        if self.device.type == "cuda":
            with torch.cuda.stream(self._stream):
                x = torch.empty(1, device="cuda")
                x.fill_(1.0)
                x.add_(1.0)
            self._stream.synchronize()
        elif self.device.type == "mps":
            x = torch.empty(1, device="mps")
            x.fill_(1.0)
            x.add_(1.0)
            torch.mps.synchronize()
        else:
            x = torch.empty(1, device="cpu")
            x.fill_(1.0)
            x.add_(1.0)

    async def check(self) -> None:
        await run_in_thread(self._probe)
