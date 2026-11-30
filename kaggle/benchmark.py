"""Pick the smoothest real-time setting this GPU can sustain.

Each 5-frame chunk covers 200 ms of video. The renderer must finish a chunk
well under 200 ms (the streamer also needs time for HTTP transfer and VP8
encoding), otherwise the live video stutters.

AVTR1_KEYFRAMES = how many of the 5 frames go through the neural face decoder
(5 = every frame, smoothest; 2 = the original T4 tuning). This script measures
per-chunk latency for 5, 4, 3, 2, 1 and picks the largest value whose p90 stays
inside the budget (AVTR1_CHUNK_BUDGET_MS, default 160 ms).

Run with the renderer (pixi "default") env, cwd = avtr-1/:

    AVTR1_LOCAL_STORAGE=/tmp/avtr/storage .pixi/envs/default/bin/python ../kaggle/benchmark.py out.json
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1] / "avtr-1"
sys.path.insert(0, str(PROJ / "src"))

SR = 16_000


def _load(path: Path) -> np.ndarray:
    import soundfile as sf
    import soxr

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        audio = soxr.resample(audio, sr, SR, quality="HQ")
    return audio.astype(np.float32)


def _tile(a: np.ndarray, n: int) -> np.ndarray:
    reps = n // max(1, len(a)) + 1
    return np.tile(a, reps)[:n]


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    budget = float(os.environ.get("AVTR1_CHUNK_BUDGET_MS", "160"))
    n_measure = int(os.environ.get("AVTR1_BENCH_CHUNKS", "40"))
    avatar_id = os.environ.get("AVTR1_BENCH_AVATAR", "maria")
    bg_id = os.environ.get("AVTR1_BENCH_BG", "aloe_window")

    import torch

    from avtr1_renderer.pipeline import Pipeline
    from avtr1_renderer.types import Chunk, RenderOptions

    print(f"GPU: {torch.cuda.get_device_name()}   budget p90 <= {budget:.0f} ms/chunk")
    t0 = time.perf_counter()
    pipeline, registry = Pipeline.from_artifacts(avatar_ids=[avatar_id])
    print(f"Pipeline loaded in {time.perf_counter() - t0:.1f}s")
    from avtr1_renderer import renderer as _r
    dual = _r._SECOND_GPU is not None
    print(f"GPUs visible: {torch.cuda.device_count()}   dual-GPU decode: {'ON' if dual else 'off'}")
    avatar = registry[avatar_id]
    if bg_id not in pipeline._backgrounds:
        bg_id = sorted(b for b in pipeline._backgrounds if b != "transparent")[0]

    mg = pipeline._motion_generator
    window = (mg.chunk_size + mg.future_size) * mg.frame_len + mg.audio_shift
    step = mg.chunk_size * mg.frame_len

    candidates = [5, 4, 3, 2, 1]
    total_chunks = 12 + n_measure * len(candidates)
    n_samples = total_chunks * step + window
    speech = _tile(_load(PROJ / "example" / "speaker_1.ogg"), n_samples)
    listen = _tile(_load(PROJ / "example" / "speaker_2.ogg"), n_samples)

    options = RenderOptions(pixel_format="yuv_i420", bg_id=bg_id, stream_frames=True)
    state = None
    pos = 0

    def run_chunk() -> float:
        nonlocal state, pos
        sp = speech[pos : pos + window]
        ls = listen[pos : pos + window]
        pos += step
        t = time.perf_counter()
        state, frames = pipeline.process_chunk(avatar, Chunk(audio_speech=sp, audio_listen=ls), state, options)
        for f in frames:  # same work as the HTTP API: render + pack + copy to host
            f.data.tobytes()
        return (time.perf_counter() - t) * 1000.0

    # Warm-up (TensorRT autotuning caches, CUDA allocator, clocks).
    os.environ["AVTR1_KEYFRAMES"] = "5"
    for _ in range(12):
        run_chunk()

    results: dict[str, dict[str, float]] = {}
    chosen = None
    for k in candidates:
        os.environ["AVTR1_KEYFRAMES"] = str(k)
        times = sorted(run_chunk() for _ in range(n_measure))
        p50 = statistics.median(times)
        p90 = times[int(0.9 * (len(times) - 1))]
        results[str(k)] = {"p50_ms": round(p50, 1), "p90_ms": round(p90, 1), "max_ms": round(times[-1], 1)}
        verdict = "OK" if p90 <= budget else "too slow"
        print(f"  keyframes={k}  p50={p50:6.1f} ms  p90={p90:6.1f} ms  max={times[-1]:6.1f} ms  -> {verdict}")
        if chosen is None and p90 <= budget:
            chosen = k

    realtime = chosen is not None
    if chosen is None:
        chosen = 1
        print("WARNING: even keyframes=1 is over budget on this GPU -- live video will stutter.")
    unique_fps = 25 * chosen / 5
    print(f"\nSelected AVTR1_KEYFRAMES={chosen}  (~{unique_fps:.0f} new face images/s, video 25 fps)")
    report = {
        "gpu": torch.cuda.get_device_name(),
        "budget_ms": budget,
        "results": results,
        "keyframes": chosen,
        "realtime": realtime,
        "dual_gpu": dual,
    }
    if out_path:
        out_path.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
