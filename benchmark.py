# Benchmark: runs the original 2-step pipeline (step2 + step3) and the new fused
# pipeline (pipeline_fused) on the same video, then prints a side-by-side comparison
# of timing and results.
#
# Run: conda activate mainenv && python benchmark.py --video videos/dogvid1.mp4

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], label: str) -> tuple[float, int]:
    """Run a subprocess, stream stdout live, return (elapsed_seconds, returncode)."""
    print(f"\n{'─'*60}")
    print(f"  RUNNING: {label}")
    print(f"  CMD    : {' '.join(cmd)}")
    print(f"{'─'*60}")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print("  │ " + line, end="")
    proc.wait()
    elapsed = time.perf_counter() - t0
    return elapsed, proc.returncode


def load_json(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def normalise_dog_assignments(summary: dict) -> dict:
    """Return {dog_id: [{track_id, crops}]} regardless of which pipeline produced the summary."""
    if "dog_assignments" in summary:
        return summary["dog_assignments"]
    # step3 format: track_assignments is a flat list with dog_id per entry
    result: dict = {}
    for entry in summary.get("track_assignments", []):
        dog_id = str(entry["dog_id"])
        result.setdefault(dog_id, []).append(
            {"track_id": entry["track_id"], "crops": entry["crops"]}
        )
    return result


def format_dog_table(summary: dict) -> str:
    dog_assignments = normalise_dog_assignments(summary)
    lines = []
    for dog_id, tracks in sorted(dog_assignments.items(), key=lambda x: int(x[0])):
        tids = [t["track_id"] for t in tracks]
        sizes = [t["crops"] for t in tracks]
        lines.append(f"    Dog {dog_id}: tracks {tids}  (crops: {sizes})")
    return "\n".join(lines) if lines else "    (no assignments)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark original 2-step pipeline vs fused single-pass pipeline"
    )
    parser.add_argument("--video", type=Path, default=PROJECT_ROOT / "videos" / "dogvid1.mp4",
                        help="Video file to benchmark on")
    parser.add_argument("--stride", type=int, default=3,
                        help="Frame stride for the fused pipeline (default: 3)")
    parser.add_argument("--python", type=str, default=sys.executable,
                        help="Python interpreter to use (default: current interpreter)")
    args = parser.parse_args()

    video_path = args.video.resolve()
    if not video_path.is_file():
        print(f"Video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    py = args.python
    video_str = str(video_path)

    print("=" * 60)
    print("  BENCHMARK: Original pipeline vs Fused pipeline")
    print(f"  Video : {video_path.name}")
    print(f"  Fused stride : {args.stride}")
    print("=" * 60)

    # ----------------------------------------------------------------
    # Original pipeline: step2 (full video) + step3
    # ----------------------------------------------------------------
    t_step2, rc2 = run(
        [py, str(PROJECT_ROOT / "step2_yolo.py"), "--video", video_str],
        label="step2_yolo.py  (YOLO + ByteTrack, every frame)",
    )
    if rc2 != 0:
        print("\nstep2 failed — aborting.", file=sys.stderr)
        sys.exit(1)

    t_step3, rc3 = run(
        [py, str(PROJECT_ROOT / "step3_reid.py")],
        label="step3_reid.py  (Re-ID + clustering)",
    )
    if rc3 != 0:
        print("\nstep3 failed — aborting.", file=sys.stderr)
        sys.exit(1)

    t_original_total = t_step2 + t_step3

    # ----------------------------------------------------------------
    # Fused pipeline
    # ----------------------------------------------------------------
    t_fused, rc_f = run(
        [py, str(PROJECT_ROOT / "pipeline_fused.py"), "--video", video_str,
         "--stride", str(args.stride)],
        label=f"pipeline_fused.py  (stride={args.stride})",
    )
    if rc_f != 0:
        print("\nFused pipeline failed — aborting.", file=sys.stderr)
        sys.exit(1)

    # ----------------------------------------------------------------
    # Load result JSONs
    # ----------------------------------------------------------------
    orig_summary_path = PROJECT_ROOT / "output" / "reid_summary" / f"{video_path.stem}.json"
    fused_summary_path = PROJECT_ROOT / "output" / "fused_summary" / f"{video_path.stem}.json"

    orig = load_json(orig_summary_path)
    fused = load_json(fused_summary_path)

    ft = fused.get("timings", {})

    # ----------------------------------------------------------------
    # Side-by-side comparison
    # ----------------------------------------------------------------
    print("\n")
    print("=" * 60)
    print("  RESULTS COMPARISON")
    print("=" * 60)

    orig_count = orig.get("distinct_dog_count", "N/A")
    fused_count = fused.get("distinct_dog_count", "N/A")
    match = "✓  MATCH" if orig_count == fused_count else "✗  MISMATCH"

    col = 28
    print(f"  {'':>{col}}  {'Original':^14}  {'Fused':^14}")
    print(f"  {'─'*col}  {'─'*14}  {'─'*14}")

    def row(label, v1, v2):
        print(f"  {label:>{col}}  {str(v1):^14}  {str(v2):^14}")

    row("Distinct dogs", orig_count, fused_count)
    row("Frames processed",
        orig.get("total_frames", "?"),
        f"{fused.get('frames_processed','?')}/{fused.get('total_frames','?')}")
    row("Tracks used",
        orig.get("n_bytetrack_tracks", "?"),
        fused.get("n_bytetrack_tracks_used", "?"))
    orig_crops = sum(t["crops"] for t in orig.get("track_assignments", []))
    row("Crops embedded", orig_crops, fused.get("total_crops", "?"))

    print(f"  {'─'*col}  {'─'*14}  {'─'*14}")
    row("step2 / tracking (s)", f"{t_step2:.1f}s", f"{ft.get('tracking_s','?')}s")
    row("step3 / embedding (s)", f"{t_step3:.1f}s", f"{ft.get('embedding_s','?')}s")
    row("TOTAL pipeline (s)", f"{t_original_total:.1f}s", f"{t_fused:.1f}s")

    speedup = t_original_total / t_fused if t_fused > 0 else float("inf")
    print(f"  {'─'*col}  {'─'*14}  {'─'*14}")
    print(f"  {'Speedup':>{col}}  {'1.0×':^14}  {speedup:.2f}×")
    print(f"  {'Result':>{col}}  {match:^30}")
    print("=" * 60)

    print("\n  Dog assignments — Original:")
    print(format_dog_table(orig))

    print("\n  Dog assignments — Fused:")
    print(format_dog_table(fused))

    print()


if __name__ == "__main__":
    main()
