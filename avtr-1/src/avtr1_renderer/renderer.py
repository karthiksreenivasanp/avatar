# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""Renderer: stacked ``MotionFrame`` -> per-chunk RGB(A) tensor on GPU.

The motion->pixel half of the streaming orchestrator. Stateless: every
call takes the avatar (immutable, per-portrait) and a stacked
``MotionFrame`` (``len == N``), and either returns one batched ``(N, C,
H, W)`` tensor or yields ``(1, C, H, W)`` slices one at a time.

The warp engine runs once on the full chunk (the b=5 batched path
documented in ``scratchbook/speedup.md`` -- warp shares work across
the chunk and the win there is real). Everything downstream of the
warp -- decoder, pasteback, matting, bg composite -- runs per frame
in :func:`render_chunk_streaming` so the pipeline can yield each
finished frame before the next one starts.

``motion_stitch`` still iterates the b=1 stitch engine internally
since its compute is small.

Pixel-format conversion + H2D copy live in :func:`pack_frames` so the
renderer can be paired with arbitrary output formats without touching
this body.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterator

import torch
import torch.nn.functional as F

from avtr1_renderer.avatar_loader import Avatar
from avtr1_renderer.components.liveportrait.motion_stitch import MotionFrame, motion_stitch
from avtr1_renderer.components.matting import matte_chunk
from avtr1_renderer.components.putback import putback_chunk
from avtr1_renderer.models.decoder import DecoderEngine, DecoderInput, DecoderOutput
from avtr1_renderer.models.matting import MODNetEngine
from avtr1_renderer.models.stitch import StitchEngine
from avtr1_renderer.models.warp import WarpEngine, WarpInput
from avtr1_renderer.utils.device import get_device

_STATIC_ALPHA_CACHE: dict[str, torch.Tensor] = {}


def _get_static_alpha(avatar: Avatar, matting: MODNetEngine) -> torch.Tensor:
    key = getattr(avatar, "id", None) or str(id(avatar))
    alpha = _STATIC_ALPHA_CACHE.get(key)
    if alpha is None:
        alpha = matte_chunk(avatar.source.unsqueeze(0), modnet=matting)
        _STATIC_ALPHA_CACHE[key] = alpha
    return alpha


def _num_keyframes(n: int) -> int:
    """How many of the ``n`` chunk frames go through the full neural decoder.

    ``AVTR1_KEYFRAMES`` (read on every call so a benchmark can change it at
    runtime). 2 = original T4 setting (~10 unique face images/s), 5 = every
    frame decoded (25/s, smoothest). The Kaggle launcher benchmarks the GPU
    and writes the largest value that still renders a chunk in < 200 ms.
    """
    try:
        k = int(os.environ.get("AVTR1_KEYFRAMES", "2"))
    except ValueError:
        k = 2
    return max(1, min(n, k))


def keyframe_plan(n: int, k: int) -> tuple[list[int], list[int]]:
    """Return (key frame indices to decode, key slot shown for each output frame).

    Keys are evenly spaced from frame 0; each output frame holds the latest
    key at or before it (never shows a future mouth shape). ``n=5, k=2`` gives
    keys ``[0, 2]`` / cadence ``[0, 0, 2, 2, 2]`` -- identical to the original
    T4 tuning.
    """
    k = max(1, min(n, k))
    keys = sorted({(i * n) // k for i in range(k)})
    slots: list[int] = []
    slot = 0
    for j in range(n):
        while slot + 1 < len(keys) and keys[slot + 1] <= j:
            slot += 1
        slots.append(slot)
    return keys, slots


class SecondGpu:
    """Extra stitch / warp / decoder engines on another GPU.

    The neural face decoder is the per-frame cost that limits a T4. With a
    second GPU (Kaggle "T4 x2") half of a chunk's key frames are decoded
    there at the same time as the other half on the main GPU.
    """

    def __init__(self, device: torch.device, *, stitch: StitchEngine, warp: WarpEngine,
                 decoder: DecoderEngine) -> None:
        self.device = device
        self.stitch = stitch
        self.warp = warp
        self.decoder = decoder
        self._avatars: dict[str, tuple[object, torch.Tensor]] = {}

    def avatar_parts(self, avatar: Avatar) -> tuple[object, torch.Tensor]:
        """(kp_info, f_s) of ``avatar`` copied to this GPU once, then cached."""
        key = getattr(avatar, "id", None) or str(id(avatar))
        parts = self._avatars.get(key)
        if parts is None:
            kp = avatar.kp_info
            kp_dev = type(kp)(**{
                f.name: getattr(kp, f.name).to(self.device) for f in dataclasses.fields(kp)
            })
            parts = (kp_dev, avatar.f_s.to(self.device).contiguous())
            self._avatars[key] = parts
        return parts


_SECOND_GPU: SecondGpu | None = None


def set_second_gpu(helper: SecondGpu | None) -> None:
    global _SECOND_GPU
    _SECOND_GPU = helper


def _decode_keys(
    sub_m: MotionFrame,
    kp_info,
    f_s: torch.Tensor,
    *,
    stitch: StitchEngine,
    warp: WarpEngine,
    decoder: DecoderEngine,
) -> torch.Tensor:
    """stitch -> warp -> SPADE decoder for the frames in ``sub_m`` on f_s's GPU."""
    x_s, x_d_all = motion_stitch(kp_info, sub_m, stitch=stitch)
    nk = len(sub_m)
    f_s_b = f_s.expand(nk, -1, -1, -1, -1).contiguous()
    x_s_b = x_s.expand_as(x_d_all).contiguous()
    warped = warp(
        WarpInput(feature_3d=f_s_b, kp_source=x_s_b, kp_driving=x_d_all.contiguous())
    ).out
    faces = torch.empty((nk, 3, 512, 512), dtype=torch.float32, device=f_s.device)
    slot = DecoderOutput(output=faces[0:1])
    for i in range(nk):
        slot.output = faces[i : i + 1]
        decoder(DecoderInput(feature=warped[i : i + 1]), out=slot)
    return faces.clamp_(0.0, 1.0)


def _render_keyframed(
    motions: MotionFrame,
    avatar: Avatar,
    bg: torch.Tensor,
    k: int,
    *,
    stitch: StitchEngine,
    warp: WarpEngine,
    decoder: DecoderEngine,
    matting: MODNetEngine,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode ``k`` key frames with the neural decoder, hold them across the chunk.

    Uses a static (per-avatar, cached) MODNet matte instead of per-frame
    matting -- the main reason this path fits the T4 real-time budget.
    """
    n = len(motions)
    keys, slots = keyframe_plan(n, k)
    nk = len(keys)
    helper = _SECOND_GPU
    if helper is not None and nk >= 2 and os.environ.get("AVTR1_DUAL_GPU", "1") != "0":
        # Alternate key frames between the GPUs; enqueue the second GPU first
        # so both run concurrently (no host sync until the final copy).
        idx_a = list(range(0, nk, 2))
        idx_b = list(range(1, nk, 2))
        keys_a = [keys[i] for i in idx_a]
        keys_b = [keys[i] for i in idx_b]
        kp_b, f_s_b = helper.avatar_parts(avatar)
        with torch.cuda.device(helper.device):
            m_b = MotionFrame(
                R=motions.R[keys_b].to(helper.device, non_blocking=True),
                exp=motions.exp[keys_b].to(helper.device, non_blocking=True),
            )
            faces_b = _decode_keys(
                m_b, kp_b, f_s_b,
                stitch=helper.stitch, warp=helper.warp, decoder=helper.decoder,
            )
        faces_a = _decode_keys(
            motions[keys_a], avatar.kp_info, avatar.f_s,
            stitch=stitch, warp=warp, decoder=decoder,
        )
        faces_k = torch.empty((nk, 3, 512, 512), dtype=torch.float32, device=faces_a.device)
        faces_k[idx_a] = faces_a
        faces_k[idx_b] = faces_b.to(faces_a.device, non_blocking=True)
    else:
        faces_k = _decode_keys(
            motions[keys], avatar.kp_info, avatar.f_s,
            stitch=stitch, warp=warp, decoder=decoder,
        )

    faces_n = faces_k if slots == list(range(nk)) else faces_k[slots]

    h, w = avatar.source.shape[-2:]
    M_b = avatar.M_grid.unsqueeze(0).expand(n, -1, -1)
    grid = F.affine_grid(M_b, [n, 3, h, w], align_corners=False)
    face_warped = F.grid_sample(faces_n, grid, mode="bilinear", padding_mode="border", align_corners=False)
    blended = torch.lerp(avatar.source.unsqueeze(0), face_warped, avatar.mask.unsqueeze(0))

    if avatar.no_matting:
        alpha_n = torch.ones(n, 1, h, w, device=blended.device, dtype=blended.dtype)
    else:
        alpha_1 = _get_static_alpha(avatar, matting)
        alpha_n = alpha_1.expand(n, -1, -1, -1)

    composited = torch.lerp(bg, blended, alpha_n)
    return composited, alpha_n


def render_chunk_streaming(
    motions: MotionFrame,
    avatar: Avatar,
    bg: torch.Tensor,
    *,
    stitch: StitchEngine,
    warp: WarpEngine,
    decoder: DecoderEngine,
    matting: MODNetEngine,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ``(rgb_1, alpha_1)`` per frame; warp once, everything else per frame.

    Same inputs as :func:`render_chunk`. The warp engine still runs on
    the full chunk because its per-element work overlaps; once warped
    features exist, the decoder + putback + matting + bg composite for
    frame ``i`` runs and yields before frame ``i+1`` starts. Callers
    that want each frame on the host as soon as it's ready pair this
    with a per-frame ``pack_frames`` + H2D copy.
    """
    n = len(motions)
    if n == 5:
        # T4 real-time path: decode AVTR1_KEYFRAMES of the 5 frames (see
        # keyframe_plan). Original tuning was 2 keys at ~132 ms/chunk on T4.
        composited, alpha_n = _render_keyframed(
            motions, avatar, bg, _num_keyframes(n),
            stitch=stitch, warp=warp, decoder=decoder, matting=matting,
        )
        for i in range(n):
            yield composited[i : i + 1], alpha_n[i : i + 1]
        return

    x_s, x_d_all = motion_stitch(avatar.kp_info, motions, stitch=stitch)
    f_s_b = avatar.f_s.expand(n, -1, -1, -1, -1).contiguous()
    x_s_b = x_s.expand_as(x_d_all).contiguous()
    try:
        warped = warp(
            WarpInput(feature_3d=f_s_b, kp_source=x_s_b, kp_driving=x_d_all.contiguous())
        ).out
    except Exception:
        # Fallback when warp engine only supports batch=1
        warped_list = []
        for i in range(n):
            w_i = warp(
                WarpInput(
                    feature_3d=avatar.f_s.contiguous(),
                    kp_source=x_s.contiguous(),
                    kp_driving=x_d_all[i : i + 1].contiguous(),
                )
            ).out
            warped_list.append(w_i)
        warped = torch.cat(warped_list, dim=0)
    device = avatar.f_s.device if hasattr(avatar, "f_s") else get_device()
    for i in range(n):
        face = torch.empty((1, 3, 512, 512), dtype=torch.float32, device=device)
        decoder(DecoderInput(feature=warped[i : i + 1]), out=DecoderOutput(output=face))
        face.clamp_(0.0, 1.0)
        rgb, alpha = putback_chunk(face, avatar, bg, matting=matting)
        yield rgb, alpha


def render_chunk(
    motions: MotionFrame,
    avatar: Avatar,
    bg: torch.Tensor,
    *,
    stitch: StitchEngine,
    warp: WarpEngine,
    decoder: DecoderEngine,
    matting: MODNetEngine,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render an entire chunk in one batched pass.

    Args:
        motions: stacked ``MotionFrame`` (``len == N``).
        avatar: the registered ``Avatar``.
        bg: ``(1, 3, H, W)`` float CUDA background to composite the head
            over. The pipeline picks this per-request from its bg
            registry; the renderer is bg-agnostic.
        stitch: stitch network (b=1 or b=1..5).
        warp: warp network (b=1 or b=1..5).
        decoder: SPADE decoder (b=1 or b=1..5).
        matting: MODNet matting engine (b=1 or b=1..5).

    Returns:
        ``(rgb, alpha)`` -- ``rgb`` is ``(N, 3, H, W)`` float CUDA in
        ``[0, 1]`` with the head composited over ``bg``; ``alpha`` is
        ``(N, 1, H, W)`` MODNet matte in ``[0, 1]``. Returned as
        separate tensors so ``pack_frames`` (which packs them into
        independent YUV planes) doesn't pay for a cat/slice round-trip;
        alpha-less callers just drop it.

    The decoder runs per-frame at b=1 even though the engine supports
    b>1 -- batched calls go ~2 ms slower in our setup (the SPADE stack
    doesn't share work across batch elements) and b>1 is the surface
    where the SPADE Resize bug previously hid. We pre-allocate the (N,
    3, 512, 512) face buffer once and pass each slice as the engine's
    ``out=`` so per-frame results land directly in the contiguous chunk
    layout -- no ``cat`` after the loop.
    """
    n = len(motions)
    if n == 5:
        return _render_keyframed(
            motions, avatar, bg, _num_keyframes(n),
            stitch=stitch, warp=warp, decoder=decoder, matting=matting,
        )

    # Batched: x_s is (1, 21, 3), x_d_all is (N, 21, 3).
    x_s, x_d_all = motion_stitch(avatar.kp_info, motions, stitch=stitch)
    f_s_b = avatar.f_s.expand(n, -1, -1, -1, -1).contiguous()
    x_s_b = x_s.expand_as(x_d_all).contiguous()
    try:
        warped = warp(
            WarpInput(feature_3d=f_s_b, kp_source=x_s_b, kp_driving=x_d_all.contiguous())
        ).out
    except Exception:
        # Fallback when warp engine only supports batch=1
        warped_list = []
        for i in range(n):
            w_i = warp(
                WarpInput(
                    feature_3d=avatar.f_s.contiguous(),
                    kp_source=x_s.contiguous(),
                    kp_driving=x_d_all[i : i + 1].contiguous(),
                )
            ).out
            warped_list.append(w_i)
        warped = torch.cat(warped_list, dim=0)
    device = avatar.f_s.device if hasattr(avatar, "f_s") else get_device()
    faces = torch.empty((n, 3, 512, 512), dtype=torch.float32, device=device)
    face_slot = DecoderOutput(output=faces[0:1])
    for i in range(n):
        face_slot.output = faces[i : i + 1]
        decoder(DecoderInput(feature=warped[i : i + 1]), out=face_slot)
    faces.clamp_(0.0, 1.0)
    return putback_chunk(faces, avatar, bg, matting=matting)


__all__ = ["SecondGpu", "keyframe_plan", "render_chunk", "render_chunk_streaming", "set_second_gpu"]
