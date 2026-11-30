"""Batch offline render for 'The Kind Little Boy' in 4 languages:
- English
- Malayalam
- Hindi
- Marathi

Uses AVTR-1 / LivePortrait pipeline with Sarvam AI audio.
"""

from __future__ import annotations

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

TASKS = [
    {
        "lang": "English",
        "code": "en-IN",
        "audio": Path("/Users/karthiksreenivasanp/Documents/intern/stories_audio/english.wav"),
        "output": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_english.mp4"),
    },
    {
        "lang": "Malayalam",
        "code": "ml-IN",
        "audio": Path("/Users/karthiksreenivasanp/Documents/intern/stories_audio/malayalam.wav"),
        "output": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_malayalam.mp4"),
    },
    {
        "lang": "Hindi",
        "code": "hi-IN",
        "audio": Path("/Users/karthiksreenivasanp/Documents/intern/stories_audio/hindi.wav"),
        "output": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_hindi.mp4"),
    },
    {
        "lang": "Marathi",
        "code": "mr-IN",
        "audio": Path("/Users/karthiksreenivasanp/Documents/intern/stories_audio/marathi.wav"),
        "output": Path("/Users/karthiksreenivasanp/Documents/intern/the_kind_little_boy_marathi.mp4"),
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

def render_story(pipeline: Pipeline, avatar, task: dict) -> None:
    lang = task["lang"]
    audio_path = task["audio"]
    out_path = task["output"]

    print(f"\n==================================================")
    print(f"Starting rendering for {lang} ({task['code']})...")
    print(f"Audio source: {audio_path}")
    print(f"Output video: {out_path}")
    print(f"==================================================")

    speech = load_mono_16k(audio_path)
    dur_s = len(speech) / SAMPLE_RATE
    print(f"Audio duration: {dur_s:.2f}s ({len(speech)} samples)")

    window = chunk_window(pipeline)
    step = chunk_step(pipeline)
    frames_per_chunk = pipeline._motion_generator.chunk_size

    speech_chunks = slice_chunks(speech, window, step)
    n_chunks = len(speech_chunks)
    listen_chunk = np.zeros(window, dtype=np.float32)

    out_h, out_w = avatar.source.shape[-2:]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio_ffmpeg.write_frames(
        str(out_path),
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
    produced = 0
    t_start = time.perf_counter()

    try:
        for i, sp in enumerate(speech_chunks):
            chunk = Chunk(audio_speech=sp, audio_listen=listen_chunk)
            state, frames_iter = pipeline.process_chunk(avatar, chunk, state, options)
            for frame in frames_iter:
                writer.send(frame.data.tobytes())
                produced += 1
            if (i + 1) % 15 == 0 or i == n_chunks - 1:
                elapsed = time.perf_counter() - t_start
                avg_chunk = (elapsed / (i + 1)) * 1000
                rem_s = (n_chunks - (i + 1)) * (elapsed / (i + 1))
                print(
                    f"[{lang}] Chunk {i + 1}/{n_chunks} "
                    f"({produced} frames, {produced / FPS:.1f}s / {dur_s:.1f}s) - "
                    f"Avg: {avg_chunk:.0f}ms/chunk, ETA: {rem_s / 60:.1f}m"
                )
    finally:
        writer.close()

    total_time = time.perf_counter() - t_start
    print(f"SUCCESS: Rendered {lang} video ({produced} frames, {produced / FPS:.1f}s) in {total_time / 60:.1f} minutes!")
    print(f"Saved: {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")

def main():
    print("Initializing AVTR-1 / LivePortrait pipeline once for all stories...")
    t0 = time.perf_counter()
    pipeline, registry = Pipeline.from_artifacts(avatar_ids=["maria"])
    avatar = registry["maria"]
    print(f"Pipeline ready in {time.perf_counter() - t0:.1f}s.")

    for task in TASKS:
        render_story(pipeline, avatar, task)

    print("\nALL 4 STORIES RENDERED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
