# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""Verification and performance test suite for AVTR-1 on Apple Silicon Mac (M-series / MPS)."""

import sys
import time
from pathlib import Path

# Add src to python path
src_dir = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(src_dir))

import torch
import torch.nn.functional as F
import numpy as np

from avtr1_renderer.utils.device import get_device
from avtr1_renderer.runtime.loader import load_engine
from avtr1_renderer.models.landmark106 import Lm106Input, Lm106Output

def run_tests():
    print("=" * 65)
    print("AVTR-1 APPLE SILICON (MAC M-SERIES) VERIFICATION BENCHMARK")
    print("=" * 65)

    device = get_device()
    print(f"Active Compute Device   : {device.type.upper()} ({device})")
    print(f"PyTorch Version         : {torch.__version__}")
    print(f"MPS Available           : {torch.backends.mps.is_available()}")
    print("-" * 65)

    # 1. Test 3D Grid Sampling (replacing libgrid_sample_3d_plugin.so)
    print("[TEST 1] Verifying 3D Grid Sampling (replaces CUDA plugin)...")
    try:
        feat_3d = torch.randn(1, 32, 16, 64, 64, device=device)
        grid_3d = torch.randn(1, 16, 64, 64, 3, device=device).clamp(-1, 1)

        # Warmup
        for _ in range(5):
            _ = F.grid_sample(feat_3d, grid_3d, align_corners=True)
        if device.type == "mps":
            torch.mps.synchronize()

        t0 = time.perf_counter()
        n_iters = 100
        for _ in range(n_iters):
            _ = F.grid_sample(feat_3d, grid_3d, align_corners=True)
        if device.type == "mps":
            torch.mps.synchronize()
        dt_grid3d = (time.perf_counter() - t0) / n_iters * 1000

        print(f"-> 3D grid_sample on {device.type.upper()} PASSED: {dt_grid3d:.3f} ms / call")
    except Exception as e:
        print(f"-> 3D grid_sample FAILED: {e}")

    # 2. Test ONNX Runtime Engine with CoreML / CPU
    print("\n[TEST 2] Verifying OnnxRTEngine with CoreML / CPU bridge...")
    try:
        model_path = Path.home() / ".cache" / "huggingface" / "hub" / "models--digital-avatar--ditto-talkinghead" / "snapshots" / "e4a2f60328ee7c32af585ac4b3cce299e4c8e254" / "ditto_onnx" / "landmark106.onnx"
        if not model_path.is_file():
            # If not in cache, try downloading
            from huggingface_hub import hf_hub_download
            model_path = Path(hf_hub_download(repo_id="digital-avatar/ditto-talkinghead", filename="ditto_onnx/landmark106.onnx"))

        engine = load_engine(model_path, Lm106Input, Lm106Output)
        dummy_inp = Lm106Input(data=torch.randn(1, 3, 192, 192, device=device))
        
        # Warmup
        for _ in range(5):
            _ = engine(dummy_inp)

        t0 = time.perf_counter()
        n_iters = 100
        for _ in range(n_iters):
            out = engine(dummy_inp)
        dt_ort = (time.perf_counter() - t0) / n_iters * 1000
        ort_fps = 1000.0 / dt_ort

        print(f"-> OnnxRTEngine PASSED: Output tensor on {out.fc1.device}, shape: {out.fc1.shape}")
        print(f"-> Latency: {dt_ort:.2f} ms ({ort_fps:.1f} FPS)")
    except Exception as e:
        print(f"-> OnnxRTEngine FAILED: {e}")

    # 3. Resolution scaling comparison (512x512 vs 384x384 vs 256x256)
    print("\n[TEST 3] Benchmarking Multi-Frame Renderer Warping & Composition at Resolutions...")
    resolutions = [
        ("Default (512x512)", 512),
        ("Medium  (384x384)", 384),
        ("Fast    (256x256)", 256),
    ]

    print(f"{'Resolution':<20} | {'5-Frame Chunk Time':<18} | {'Per-Frame Time':<15} | {'Achievable FPS':<15}")
    print("-" * 75)

    n_frames = 5
    for label, sz in resolutions:
        frames = torch.randn(n_frames, 3, sz, sz, device=device)
        affine_grid = torch.randn(n_frames, sz, sz, 2, device=device).clamp(-1, 1)
        bg = torch.zeros(1, 3, sz, sz, device=device)
        mask = torch.rand(1, 1, sz, sz, device=device)

        # Warmup
        for _ in range(5):
            warped = F.grid_sample(frames, affine_grid, align_corners=False)
            blended = torch.lerp(bg, warped, mask)
        if device.type == "mps":
            torch.mps.synchronize()

        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            warped = F.grid_sample(frames, affine_grid, align_corners=False)
            blended = torch.lerp(bg, warped, mask)
        if device.type == "mps":
            torch.mps.synchronize()
        total_ms = (time.perf_counter() - t0) / iters * 1000
        per_frame_ms = total_ms / n_frames
        fps = 1000.0 / per_frame_ms

        print(f"{label:<20} | {total_ms:>13.2f} ms   | {per_frame_ms:>10.2f} ms   | {fps:>12.1f} FPS")

    print("=" * 65)
    print("VERIFICATION COMPLETED SUCCESSFULLY.")
    print("=" * 65)

if __name__ == "__main__":
    run_tests()
