# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""AVTR1 encode + decode I/O contracts.

Two engines on the speech->motion path:

- ``Avtr1Encode`` runs once per chunk and produces five attention-ready
  condition tensors (kp tokens + past context split into bulk and last-N
  + speech/listen audio embeddings).
- ``Avtr1Decode`` runs ``n_ode_steps`` times per chunk to integrate the
  flow-matching ODE; the decoder output is the velocity ``v(x, t)``.

CFG (classifier-free guidance) is internal to the decode TRT engine. The
per-condition weight tensors (``w_self`` / ``w_other`` / ``w_kp``, each
shape ``(latent_dim,)`` = ``(512,)``) are engine inputs so the caller
can retune guidance strength per request without rebuilding.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from avtr1_renderer.runtime import InferenceEngine


@dataclass(slots=True)
class Avtr1EncodeInput:
    past_cond: torch.Tensor      # (1, past_size, nfeats=42)   normalised
    audio_cond: torch.Tensor     # (1, 85, 2048)               speech || listen HuBERT
    kp_cond: torch.Tensor        # (1, 1, 129)                 normalised
    past_times: torch.Tensor     # (1, past_size//chunk, 1)    all 1.0 at inference


@dataclass(slots=True)
class Avtr1EncodeOutput:
    kp_tokens: torch.Tensor      # (1, 1, latent_dim=512)
    past_context: torch.Tensor   # (1, past_size - chunk_size, 512)
    past_last: torch.Tensor      # (1, chunk_size, 512)
    audio_self: torch.Tensor     # (1, 85, 512)
    audio_other: torch.Tensor    # (1, 85, 512)


@dataclass(slots=True)
class Avtr1DecodeInput:
    x: torch.Tensor              # (1, chunk_size, nfeats)
    kp_tokens: torch.Tensor
    past_context: torch.Tensor
    past_last: torch.Tensor
    audio_self: torch.Tensor
    audio_other: torch.Tensor
    w_self: torch.Tensor         # (latent_dim,) per-coord CFG weight (self audio)
    w_other: torch.Tensor        # (latent_dim,) per-coord CFG weight (other audio)
    w_kp: torch.Tensor           # (latent_dim,) per-coord CFG weight (kp / median)
    t: torch.Tensor              # (1, 1) ODE step in [0, 1]


@dataclass(slots=True)
class Avtr1DecodeOutput:
    output: torch.Tensor         # (1, chunk_size, nfeats) -- flow-field velocity v(x, t)


Avtr1EncodeEngine = InferenceEngine[Avtr1EncodeInput, Avtr1EncodeOutput]
Avtr1DecodeEngine = InferenceEngine[Avtr1DecodeInput, Avtr1DecodeOutput]


class PyTorchAvtr1EncodeEngine:
    def __init__(self, scripted: torch.jit.ScriptModule) -> None:
        self.scripted = scripted

    def allocate_outputs(self) -> Avtr1EncodeOutput:
        device = next(self.scripted.parameters()).device
        return Avtr1EncodeOutput(
            kp_tokens=torch.empty((1, 1, 512), dtype=torch.float32, device=device),
            past_context=torch.empty((1, 70, 512), dtype=torch.float32, device=device),
            past_last=torch.empty((1, 5, 512), dtype=torch.float32, device=device),
            audio_self=torch.empty((1, 85, 512), dtype=torch.float32, device=device),
            audio_other=torch.empty((1, 85, 512), dtype=torch.float32, device=device),
        )

    def __call__(
        self, inp: Avtr1EncodeInput, out: Avtr1EncodeOutput | None = None
    ) -> Avtr1EncodeOutput:
        kp, past_context, past_last, audio_self, audio_other = self.scripted.encode_conditions(
            past_cond=inp.past_cond,
            audio_cond=inp.audio_cond,
            kp_cond=inp.kp_cond,
            past_times=inp.past_times,
        )
        if out is not None:
            out.kp_tokens.copy_(kp)
            out.past_context.copy_(past_context)
            out.past_last.copy_(past_last)
            out.audio_self.copy_(audio_self)
            out.audio_other.copy_(audio_other)
            return out
        return Avtr1EncodeOutput(
            kp_tokens=kp,
            past_context=past_context,
            past_last=past_last,
            audio_self=audio_self,
            audio_other=audio_other,
        )


class PyTorchAvtr1DecodeEngine:
    def __init__(self, scripted: torch.jit.ScriptModule) -> None:
        self.scripted = scripted

    def allocate_outputs(self) -> Avtr1DecodeOutput:
        device = next(self.scripted.parameters()).device
        return Avtr1DecodeOutput(
            output=torch.empty((1, 5, 42), dtype=torch.float32, device=device),
        )

    def __call__(
        self, inp: Avtr1DecodeInput, out: Avtr1DecodeOutput | None = None
    ) -> Avtr1DecodeOutput:
        v = self.scripted(
            x=inp.x,
            kp=inp.kp_tokens,
            past_context=inp.past_context,
            past_last=inp.past_last,
            audio_self=inp.audio_self,
            audio_other=inp.audio_other,
            t=inp.t,
            self_weights=inp.w_self,
            other_weights=inp.w_other,
            kp_weights=inp.w_kp,
        )
        if out is not None:
            out.output.copy_(v)
            return out
        return Avtr1DecodeOutput(output=v)


__all__ = [
    "Avtr1EncodeInput",
    "Avtr1EncodeOutput",
    "Avtr1DecodeInput",
    "Avtr1DecodeOutput",
    "Avtr1EncodeEngine",
    "Avtr1DecodeEngine",
    "PyTorchAvtr1EncodeEngine",
    "PyTorchAvtr1DecodeEngine",
]
