# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""End-to-End Face Renderer Test on Apple Silicon Mac (M-Series / MPS)."""

import sys
import time
from pathlib import Path

# Add src to python path
src_dir = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(src_dir))

import torch
import torch.nn.functional as F
import numpy as np
import cv2

from avtr1_renderer.utils.device import get_device
from avtr1_renderer.runtime.loader import load_engine
from avtr1_renderer.models.appearance_extractor import (
    AppearanceExtractorEngine,
    AEInput,
    AEOutput,
)
from avtr1_renderer.models.motion_extractor import (
    MotionExtractorEngine,
    MotionInput,
    MotionOutput,
)
from avtr1_renderer.models.warp import WarpEngine, WarpInput, WarpOutput
from avtr1_renderer.models.decoder import DecoderEngine, DecoderInput, DecoderOutput
from avtr1_renderer.models.stitch import StitchEngine, StitchInput, StitchOutput

def test_render():
    print("=" * 65)
    print("STARTING END-TO-END RENDER PIPELINE TEST ON MAC M5")
    print("=" * 65)

    device = get_device()
    print(f"Device: {device}")

    storage_root = Path(__file__).resolve().parents[1] / "artifacts" / "main"

    ae_path = storage_root / "renderer_runtime_artifacts" / "appearance_extractor.onnx"
    me_path = storage_root / "renderer_runtime_artifacts" / "motion_extractor.onnx"
    stitch_path = storage_root / "build_artifacts" / "stitch_network.onnx"
    warp_path = storage_root / "build_artifacts" / "warp_network.onnx"
    decoder_path = storage_root / "build_artifacts" / "decoder.onnx"

    print("Loading models via OnnxRTEngine (CoreML / CPU)...")
    t0 = time.perf_counter()
    ae_engine = load_engine(ae_path, AEInput, AEOutput)
    me_engine = load_engine(me_path, MotionInput, MotionOutput)
    stitch_engine = load_engine(stitch_path, StitchInput, StitchOutput)
    warp_engine = load_engine(warp_path, WarpInput, WarpOutput)
    decoder_engine = load_engine(decoder_path, DecoderInput, DecoderOutput)
    t_load = time.perf_counter() - t0
    print(f"All 5 models loaded successfully in {t_load:.2f} s")

    # Step 1: Create a test portrait face tensor (256x256)
    print("\n[Step 1] Appearance Extractor (Source Face -> 3D Features)...")
    source_img = torch.rand(1, 3, 256, 256, device=device)
    t0 = time.perf_counter()
    ae_out = ae_engine(AEInput(image=source_img))
    f_s = ae_out.pred
    t_ae = (time.perf_counter() - t0) * 1000
    print(f"-> Extracted f_s shape: {f_s.shape} in {t_ae:.2f} ms")

    # Step 2: Motion Extractor (Driving Motion / Expression)
    print("\n[Step 2] Motion Extractor (Predicting Pose & Expression)...")
    driving_img = torch.rand(1, 3, 256, 256, device=device)
    t0 = time.perf_counter()
    me_out = me_engine(MotionInput(image=driving_img))
    t_me = (time.perf_counter() - t0) * 1000
    print(f"-> Extracted motion: pitch={me_out.pitch.shape}, exp={me_out.exp.shape}, kp={me_out.kp.shape} in {t_me:.2f} ms")

    # Step 3: Stitching Network
    print("\n[Step 3] Stitching Network (Harmonizing Motion)...")
    t0 = time.perf_counter()
    kp_21_3 = me_out.kp.view(1, 21, 3)
    stitch_in = StitchInput(
        kp_source=kp_21_3,
        kp_driving=kp_21_3,
    )
    stitch_out = stitch_engine(stitch_in)
    t_stitch = (time.perf_counter() - t0) * 1000
    print(f"-> Stitched motion: {stitch_out.out.shape} in {t_stitch:.2f} ms")

    # Step 4: Warping Network (Spatial 3D Deformation)
    print("\n[Step 4] Warping Network (Deforming 3D Feature Grid)...")
    t0 = time.perf_counter()
    warp_in = WarpInput(
        feature_3d=f_s,
        kp_source=kp_21_3,
        kp_driving=stitch_out.out,
    )
    warp_out = warp_engine(warp_in)
    warped_feat = warp_out.out
    t_warp = (time.perf_counter() - t0) * 1000
    print(f"-> Warped 3D features: {warped_feat.shape} in {t_warp:.2f} ms")

    # Step 5: SPADE Decoder (Synthesizing Face Frame)
    print("\n[Step 5] SPADE Decoder (Synthesizing Output Face Frame)...")
    t0 = time.perf_counter()
    dec_out = decoder_engine(DecoderInput(feature=warped_feat))
    face_output = dec_out.output
    t_dec = (time.perf_counter() - t0) * 1000
    print(f"-> Synthesized output face: {face_output.shape} in {t_dec:.2f} ms")

    # Measure full single-frame render latency (Warp + Decode)
    total_frame_ms = t_warp + t_dec
    fps = 1000.0 / total_frame_ms
    print("\n" + "=" * 65)
    print(f"END-TO-END FRAME GENERATION SPEED: {total_frame_ms:.2f} ms / frame ({fps:.1f} FPS)")
    print("=" * 65)

    # Save output frame to disk
    out_img = face_output[0].permute(1, 2, 0).detach().cpu().numpy()
    out_img = np.clip(out_img * 255.0, 0, 255).astype(np.uint8)
    out_path = storage_root / "test_rendered_frame.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
    print(f"Rendered test frame saved to: {out_path}")

if __name__ == "__main__":
    test_render()
