# read file from videos, sample 20 frames (equally spaced) for each video
# save the frames to a new directory
# Run: conda activate mainenv && python step1_sample_frames.py

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

VIDEOS_DIR = Path(__file__).resolve().parent / "videos"
OUTPUT_DIR = Path(__file__).resolve().parent / "sampled_frames"
NUM_FRAMES = 20
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def frame_indices(total: int, k: int) -> np.ndarray:
    """Return k equally spaced frame indices in [0, total - 1]."""
    if total <= 0:
        return np.array([], dtype=np.int64)
    if total <= k:
        return np.arange(total, dtype=np.int64)
    return np.linspace(0, total - 1, k, dtype=np.int64)


def sample_video_frames(video_path: Path, out_subdir: Path, k: int = NUM_FRAMES) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open: {video_path}", file=sys.stderr)
        return 0

    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Some codecs report 0 or unreliable counts; count by reading if needed
    if reported <= 0:
        n = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            n += 1
        cap.release()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return 0
        total = n
    else:
        total = reported

    indices = frame_indices(total, k)
    out_subdir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    saved = 0

    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        out_path = out_subdir / f"{stem}_frame_{i:02d}_f{int(idx):06d}.jpg"
        cv2.imwrite(str(out_path), frame)
        saved += 1

    cap.release()
    return saved


def main() -> None:
    if not VIDEOS_DIR.is_dir():
        print(f"Videos directory not found: {VIDEOS_DIR}", file=sys.stderr)
        sys.exit(1)

    videos = sorted(
        p
        for p in VIDEOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        print(f"No video files in {VIDEOS_DIR}", file=sys.stderr)
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in videos:
        out_dir = OUTPUT_DIR / path.stem
        n = sample_video_frames(path, out_dir)
        print(f"{path.name}: saved {n} frames -> {out_dir}")


if __name__ == "__main__":
    main()
