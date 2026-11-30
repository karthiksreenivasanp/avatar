"""Render ultra-smooth Malayalam video for 'സ്നേഹമുള്ള കുഞ്ഞുമരം' in 60 FPS.

Features:
- Full frame-by-frame rendering (every single frame is rendered, zero frame holds)
- Temporal trajectory smoothing on head rotation vectors (smooth natural head motion)
- Savitzky-Golay filtering across chunk boundaries to eliminate any abrupt twitches
- Bidirectional motion-compensated optical flow interpolation to 60 FPS
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

src_dir = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(src_dir))

import imageio_ffmpeg
import numpy as np
import roma
import soundfile as sf
import soxr
import torch
from scipy.signal import savgol_filter

from avtr1_renderer.components.liveportrait.motion_stitch import MotionFrame
from avtr1_renderer.frame_sink import pack_frames
from avtr1_renderer.pipeline import Pipeline
from avtr1_renderer.renderer import render_chunk_streaming
from avtr1_renderer.types import Chunk, RenderOptions

SAMPLE_RATE = 16_000
FPS = 25
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

AUDIO_PATH = Path("/Users/karthiksreenivasanp/Documents/intern/stories_audio/snehamulla_kunjumaram_malayalam.wav")
RAW_25FPS_OUTPUT = Path("/Users/karthiksreenivasanp/Documents/intern/snehamulla_kunjumaram_malayalam_smooth_25fps.mp4")
FINAL_60FPS_OUTPUT = Path("/Users/karthiksreenivasanp/Documents/intern/snehamulla_kunjumaram_malayalam_smooth_60fps.mp4")
PREVIEW_PATH = Path("/Users/karthiksreenivasanp/Documents/intern/snehamulla_kunjumaram_preview.png")

def load_mono_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = soxr.resample(audio, sr, SAMPLE_RATE, quality="HQ")
    return audio.astype(np.float32)

def chunk_window(pipeline: Pipeline) -> int:
    mg = pipeline._motion_generator
    return (mg.chunk_size + mg.future_size) * mg.frame_len + mg.audio_shift

def chunk_step(pipeline: Pipeline) -> int:
    return pipeline._motion_generator.chunk_size * pipeline._motion_generator.frame_len

def slice_chunks(audio: np.ndarray, window: int, step: int) -> list[np.ndarray]:
    n_steps = max(1, (len(audio) + step - 1) // step)
    chunks = []
    for i in range(n_steps):
        start = i * step
        piece = audio[start : start + window]
        if len(piece) < window:
            piece = np.pad(piece, (0, window - len(piece)))
        chunks.append(piece)
    return chunks

def main():
    print("=" * 60)
    print("Ultra-Smooth 60 FPS Video Generation for Malayalam Story:")
    print("സ്നേഹമുള്ള കുഞ്ഞുമരം")
    print("=" * 60)

    print("Loading pipeline for avatar 'maria'...")
    t0 = time.perf_counter()
    pipeline, registry = Pipeline.from_artifacts(avatar_ids=["maria"])
    avatar = registry["maria"]
    bg = pipeline._backgrounds["aloe_window"]
    print(f"Pipeline ready in {time.perf_counter() - t0:.1f}s.")

    speech = load_mono_16k(AUDIO_PATH)
    dur_s = len(speech) / SAMPLE_RATE
    print(f"Loaded audio: {dur_s:.2f}s ({len(speech)} samples)")

    window = chunk_window(pipeline)
    step = chunk_step(pipeline)
    speech_chunks = slice_chunks(speech, window, step)
    n_chunks = len(speech_chunks)
    listen_chunk = np.zeros(window, dtype=np.float32)

    # Phase 1: Precompute all motions across all chunks
    print(f"\n[Phase 1] Generating raw motion trajectory for all {n_chunks} chunks...")
    state = pipeline._motion_generator.initial_state(avatar)
    all_R = []
    all_exp = []
    t_motion = time.perf_counter()

    options = RenderOptions(pixel_format="yuv_i420", bg_id="aloe_window", stream_frames=True)

    for i, sp in enumerate(speech_chunks):
        chunk = Chunk(audio_speech=sp, audio_listen=listen_chunk)
        motions, state = pipeline._motion_generator.generate_chunk(chunk, avatar, state, options)
        all_R.append(motions.R)
        all_exp.append(motions.exp)

    R_stack = torch.cat(all_R, dim=0)    # (Total_frames, 3, 3)
    exp_stack = torch.cat(all_exp, dim=0) # (Total_frames, N_LIPSYNC)
    total_frames = R_stack.shape[0]
    print(f"Computed {total_frames} motion frames in {time.perf_counter() - t_motion:.2f}s.")

    # Phase 2: Temporal trajectory smoothing on head rotation vectors
    print("\n[Phase 2] Applying Savitzky-Golay trajectory smoothing to head rotation...")
    rotvec = roma.rotmat_to_rotvec(R_stack).cpu().numpy()  # (Total_frames, 3)

    # Window length 11 frames (~0.44s), polynomial order 2 for natural head inertia
    filter_win = 11 if total_frames >= 11 else (total_frames if total_frames % 2 != 0 else total_frames - 1)
    rotvec_smooth = savgol_filter(rotvec, window_length=filter_win, polyorder=2, axis=0)

    # Smoothing lipsync expressions gently (window length 5) to remove micro-jitters
    exp_np = exp_stack.cpu().numpy()
    exp_smooth = savgol_filter(exp_np, window_length=5, polyorder=2, axis=0)

    device = R_stack.device
    R_smoothed = roma.rotvec_to_rotmat(torch.from_numpy(rotvec_smooth).to(device))
    exp_smoothed = torch.from_numpy(exp_smooth).to(device)

    print("Trajectory smoothing complete. Head motion is now continuously smooth.")

    # Phase 3: Render every single frame
    print(f"\n[Phase 3] Rendering all {total_frames} individual frames (every frame unique)...")
    out_h, out_w = avatar.source.shape[-2:]
    RAW_25FPS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio_ffmpeg.write_frames(
        str(RAW_25FPS_OUTPUT),
        size=(out_w, out_h),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="yuv420p",
        pix_fmt_out="yuv420p",
        quality=8,
        macro_block_size=1,
        audio_path=str(AUDIO_PATH),
        audio_codec="aac",
    )
    writer.send(None)

    produced = 0
    t_render = time.perf_counter()
    chunk_size = pipeline._motion_generator.chunk_size

    try:
        for i in range(0, total_frames, chunk_size):
            chunk_motions = MotionFrame(
                R=R_smoothed[i : i + chunk_size],
                exp=exp_smoothed[i : i + chunk_size]
            )
            frames_stream = render_chunk_streaming(
                chunk_motions,
                avatar,
                bg,
                stitch=pipeline._stitch,
                warp=pipeline._warp,
                decoder=pipeline._decoder,
                matting=pipeline._matting,
            )
            for rgb_1, alpha_1 in frames_stream:
                packed = pack_frames(rgb_1, alpha_1, pixel_format="yuv_i420")
                writer.send(packed[0].data.tobytes())
                produced += 1

            chunk_idx = i // chunk_size + 1
            if chunk_idx % 15 == 0 or chunk_idx == n_chunks:
                elapsed = time.perf_counter() - t_render
                avg_frame = (elapsed / produced) * 1000
                rem_s = (total_frames - produced) * (elapsed / produced)
                print(
                    f"  Rendered frame {produced}/{total_frames} ({produced/FPS:.1f}s / {dur_s:.1f}s) - "
                    f"Speed: {avg_frame:.0f}ms/frame, ETA: {rem_s / 60:.1f}m"
                )
    finally:
        writer.close()

    render_dur = time.perf_counter() - t_render
    print(f"All {produced} frames rendered in {render_dur / 60:.1f} minutes!")
    print(f"Saved: {RAW_25FPS_OUTPUT} ({RAW_25FPS_OUTPUT.stat().st_size / (1024*1024):.2f} MB)")

    # Phase 4: Motion-compensated 60 FPS interpolation
    print(f"\n[Phase 4] Motion-compensated interpolation to 60 FPS...")
    t_interp = time.perf_counter()
    cmd = [
        FFMPEG, "-y",
        "-i", str(RAW_25FPS_OUTPUT),
        "-filter:v", "minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
        "-c:a", "copy",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "18",
        str(FINAL_60FPS_OUTPUT),
    ]
    subprocess.run(cmd, check=True)
    interp_dur = time.perf_counter() - t_interp
    print(f"60 FPS interpolation finished in {interp_dur:.1f}s!")
    print(f"FINAL OUTPUT: {FINAL_60FPS_OUTPUT} ({FINAL_60FPS_OUTPUT.stat().st_size / (1024*1024):.2f} MB)")

    # Extract final preview screenshot at 6 seconds
    subprocess.run([
        FFMPEG, "-y",
        "-ss", "00:00:06.000",
        "-i", str(FINAL_60FPS_OUTPUT),
        "-frames:v", "1",
        "-q:v", "2",
        str(PREVIEW_PATH)
    ], check=True)
    print(f"Saved preview: {PREVIEW_PATH}")

    print("\n" + "=" * 60)
    print("COMPLETE: Malayalam ultra-smooth 60 FPS video successfully generated!")
    print("=" * 60)

if __name__ == "__main__":
    main()
