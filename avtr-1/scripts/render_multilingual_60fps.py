"""Render remaining 3 languages (Malayalam, Hindi, Marathi) and interpolate to 60 FPS."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

src_dir = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(src_dir))

import imageio_ffmpeg
import numpy as np
import soundfile as sf
import soxr

from avtr1_renderer.pipeline import Pipeline
from avtr1_renderer.types import Chunk, RenderOptions

SAMPLE_RATE = 16_000
FPS = 25
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

TASKS = [
    {
        "lang": "Malayalam",
        "code": "ml-IN",
        "audio": Path("/Users/karthiksreenivasanp/Documents/intern/stories_audio/malayalam.wav"),
        "raw_video": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_malayalam_25fps.mp4"),
        "output_60fps": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_malayalam_60fps.mp4"),
    },
    {
        "lang": "Hindi",
        "code": "hi-IN",
        "audio": Path("/Users/karthiksreenivasanp/Documents/intern/stories_audio/hindi.wav"),
        "raw_video": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_hindi_25fps.mp4"),
        "output_60fps": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_hindi_60fps.mp4"),
    },
    {
        "lang": "Marathi",
        "code": "mr-IN",
        "audio": Path("/Users/karthiksreenivasanp/Documents/intern/stories_audio/marathi.wav"),
        "raw_video": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_marathi_25fps.mp4"),
        "output_60fps": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_marathi_60fps.mp4"),
    },
]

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

def interpolate_to_60fps(src_mp4: Path, dst_mp4: Path) -> None:
    print(f"Interpolating {src_mp4.name} to 60 FPS motion-compensated video...")
    cmd = [
        FFMPEG, "-y",
        "-i", str(src_mp4),
        "-filter:v", "minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
        "-c:a", "copy",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "18",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"Saved 60 FPS video: {dst_mp4} ({dst_mp4.stat().st_size / (1024*1024):.2f} MB)")

def render_and_interpolate(pipeline: Pipeline, avatar, task: dict) -> None:
    lang = task["lang"]
    audio_path = task["audio"]
    raw_video = task["raw_video"]
    out_60fps = task["output_60fps"]

    print(f"\n==================================================")
    print(f"Processing {lang} ({task['code']})...")
    print(f"==================================================")

    speech = load_mono_16k(audio_path)
    window = chunk_window(pipeline)
    step = chunk_step(pipeline)
    speech_chunks = slice_chunks(speech, window, step)
    listen_chunk = np.zeros(window, dtype=np.float32)

    out_h, out_w = avatar.source.shape[-2:]
    raw_video.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio_ffmpeg.write_frames(
        str(raw_video),
        size=(out_w, out_h),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="yuv420p",
        pix_fmt_out="yuv420p",
        quality=8,
        macro_block_size=1,
        audio_path=str(audio_path),
        audio_codec="aac",
    )
    writer.send(None)

    options = RenderOptions(pixel_format="yuv_i420", bg_id="aloe_window", stream_frames=True)
    state = None

    try:
        for i, sp in enumerate(speech_chunks):
            chunk = Chunk(audio_speech=sp, audio_listen=listen_chunk)
            state, frames_iter = pipeline.process_chunk(avatar, chunk, state, options)
            for frame in frames_iter:
                writer.send(frame.data.tobytes())
            if (i + 1) % 25 == 0 or i == len(speech_chunks) - 1:
                print(f"[{lang}] Rendered {i + 1}/{len(speech_chunks)} chunks...")
    finally:
        writer.close()

    interpolate_to_60fps(raw_video, out_60fps)

def main():
    print("Initializing pipeline for Malayalam, Hindi, Marathi 60 FPS generation...")
    pipeline, registry = Pipeline.from_artifacts(avatar_ids=["maria"])
    avatar = registry["maria"]

    for task in TASKS:
        render_and_interpolate(pipeline, avatar, task)

    print("\nALL MULTILINGUAL 60 FPS VIDEOS COMPLETED!")

if __name__ == "__main__":
    main()
