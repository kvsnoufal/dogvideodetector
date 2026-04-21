# YOLO12 + ByteTrack on sampled frames OR full video files -> JSON, annotated images, summaries.
# Default weights: yolo12s.pt (COCO). Default detections: class "dog" only unless --all-classes.
# Sparse sampling breaks track continuity; use --video / --videos-dir for dense frames + better tracks.
# Run: conda activate mainenv && python step2_yolo.py

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_FRAMES_DIR = PROJECT_ROOT / "sampled_frames"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "output"
DEFAULT_EXTRACT_ROOT = PROJECT_ROOT / "full_video_frames"
DEFAULT_WEIGHTS = "yolo12s.pt"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# COCO class id for "dog"
COCO_DOG_CLASS_ID = 16


def sorted_images_in_dir(d: Path) -> list[Path]:
    """Immediate children only; sorted by path name."""
    out = [
        p
        for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(out)


def iter_video_sequences(frames_dir: Path) -> list[tuple[str, list[Path]]]:
    """
    Each subdirectory of frames_dir is one video sequence.
    Images placed directly under frames_dir form a single sequence named '__root__'.
    """
    sequences: list[tuple[str, list[Path]]] = []
    if not frames_dir.is_dir():
        return sequences

    for sub in sorted(p for p in frames_dir.iterdir() if p.is_dir()):
        imgs = sorted_images_in_dir(sub)
        if imgs:
            sequences.append((sub.name, imgs))

    root_imgs = sorted_images_in_dir(frames_dir)
    if root_imgs:
        sequences.append(("__root__", root_imgs))

    return sequences


def resolve_weights(weights: str) -> str:
    wp = Path(weights)
    if wp.is_file():
        return str(wp.resolve())
    return weights


def list_videos_in_dir(d: Path) -> list[Path]:
    if not d.is_dir():
        return []
    return sorted(
        p
        for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def run_tracker_on_video(
    model: YOLO,
    names: dict,
    video_path: Path,
    *,
    video_name: str,
    frames_export_root: Path,
    json_dir: Path,
    img_out_dir: Path,
    weights_str: str,
    track_kw: dict,
) -> tuple[int, set[int]]:
    """
    Track on every frame of a video; save extracted frames under frames_export_root/video_name/
    so downstream steps have image files (image_abs). Returns (n_frames, unique_track_ids).
    """
    stem = video_path.stem
    export_sub = frames_export_root / video_name
    export_sub.mkdir(parents=True, exist_ok=True)

    unique_ids: set[int] = set()
    n_frames = 0

    results_iter = model.track(source=str(video_path), stream=True, **track_kw)
    for frame_idx, result in enumerate(results_iter):
        img = getattr(result, "orig_img", None)
        if img is None:
            continue
        rel_name = f"{stem}_frame_{frame_idx:06d}_f{frame_idx:06d}.jpg"
        img_path = export_sub / rel_name
        cv2.imwrite(str(img_path), img)

        dets = detection_dicts_with_ids(result, names)
        for d in dets:
            if d["track_id"] is not None:
                unique_ids.add(int(d["track_id"]))

        rel_out = Path(video_name) / rel_name
        payload = {
            "video": video_name,
            "image": str(rel_out).replace("\\", "/"),
            "image_abs": str(img_path.resolve()),
            "video_source": str(video_path.resolve()),
            "frame_index": frame_idx,
            "weights": weights_str,
            "tracker": "bytetrack.yaml",
            "detections": dets,
        }
        json_path = json_dir / rel_out.with_suffix(".json")
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        plotted = result.plot()
        out_img = img_out_dir / rel_out
        out_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), plotted)

        n_frames += 1
        print(f"{video_name}/{rel_name}: {len(dets)} detections")

    return n_frames, unique_ids


def detection_dicts_with_ids(result, names: dict) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    dets: list[dict] = []
    ids_tensor = getattr(boxes, "id", None)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        class_name = names.get(cls, str(cls))
        tid: int | None = None
        if ids_tensor is not None and len(ids_tensor) > i:
            tid = int(ids_tensor[i])
        dets.append(
            {
                "track_id": tid,
                "class_id": cls,
                "class_name": class_name,
                "confidence": conf,
                "xyxy": [x1, y1, x2, y2],
            }
        )
    return dets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLO12 + ByteTrack on image folders (--frames-dir) or full videos (--video / --videos-dir)"
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=DEFAULT_FRAMES_DIR,
        help="Directory with per-video subfolders of images (default: ./sampled_frames). Ignored if --video or --videos-dir is set.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Single video file: run tracking on every frame (saves frames under --extract-to)",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=None,
        help="Directory of video files: process each video in full",
    )
    parser.add_argument(
        "--extract-to",
        type=Path,
        default=DEFAULT_EXTRACT_ROOT,
        help="Where to write extracted JPEG frames for full-video mode (default: ./full_video_frames). step3 reads image_abs from here.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=DEFAULT_WEIGHTS,
        help="YOLO weights file or Ultralytics hub name (default: yolo12s.pt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root (default: ./output)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (e.g. 960 or 1280)",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Do not restrict to COCO class dog (id %d)" % COCO_DOG_CLASS_ID,
    )
    args = parser.parse_args()

    if args.video is not None and args.videos_dir is not None:
        print("Use only one of --video or --videos-dir", file=sys.stderr)
        sys.exit(1)

    frames_dir = args.frames_dir.resolve()
    output_root = args.output.resolve()
    extract_root = args.extract_to.resolve()
    json_dir = output_root / "yolo_json"
    img_out_dir = output_root / "yolo_results"
    summary_dir = output_root / "yolo_summary"

    video_jobs: list[tuple[str, Path]] = []
    if args.video is not None:
        vp = args.video.resolve()
        if not vp.is_file():
            print(f"Video not found: {vp}", file=sys.stderr)
            sys.exit(1)
        video_jobs.append((vp.stem, vp))
    elif args.videos_dir is not None:
        vd = args.videos_dir.resolve()
        for vp in list_videos_in_dir(vd):
            video_jobs.append((vp.stem, vp))
        if not video_jobs:
            print(f"No videos ({', '.join(sorted(VIDEO_EXTENSIONS))}) in {vd}", file=sys.stderr)
            sys.exit(1)

    sequences = (
        []
        if video_jobs
        else iter_video_sequences(frames_dir)
    )
    if not video_jobs and not sequences:
        print(f"No image sequences under {frames_dir}", file=sys.stderr)
        sys.exit(1)

    weights_str = resolve_weights(args.weights)

    json_dir.mkdir(parents=True, exist_ok=True)
    img_out_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    if video_jobs:
        extract_root.mkdir(parents=True, exist_ok=True)

    track_kw: dict = {
        "tracker": "bytetrack.yaml",
        "persist": True,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "verbose": False,
    }
    if not args.all_classes:
        track_kw["classes"] = [COCO_DOG_CLASS_ID]

    if video_jobs:
        for video_name, video_path in video_jobs:
            model = YOLO(weights_str)
            names = dict(model.names) if hasattr(model, "names") else {}
            n_frames, unique_ids = run_tracker_on_video(
                model,
                names,
                video_path,
                video_name=video_name,
                frames_export_root=extract_root,
                json_dir=json_dir,
                img_out_dir=img_out_dir,
                weights_str=weights_str,
                track_kw=track_kw,
            )
            summary = {
                "video": video_name,
                "frames": n_frames,
                "unique_track_ids": sorted(unique_ids),
                "num_unique_dogs": len(unique_ids),
                "source_video": str(video_path),
                "extracted_frames_dir": str((extract_root / video_name).resolve()),
            }
            summary_path = summary_dir / f"{video_name}.json"
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(
                f"Summary {video_name}: {n_frames} frames, num_unique_track_ids={summary['num_unique_dogs']} "
                f"-> {summary_path}"
            )
        return

    for video_name, img_paths in sequences:
        model = YOLO(weights_str)
        names = dict(model.names) if hasattr(model, "names") else {}
        unique_ids: set[int] = set()
        n_frames = 0

        for img_path in img_paths:
            rel_within_video = img_path.relative_to(
                frames_dir / video_name if video_name != "__root__" else frames_dir
            )
            if video_name == "__root__":
                rel_within_video = img_path.relative_to(frames_dir)

            results = model.track(source=str(img_path), **track_kw)
            result = results[0]
            dets = detection_dicts_with_ids(result, names)

            for d in dets:
                if d["track_id"] is not None:
                    unique_ids.add(d["track_id"])

            rel_out = Path(video_name) / rel_within_video
            if video_name == "__root__":
                rel_out = rel_within_video

            payload = {
                "video": video_name,
                "image": str(rel_out).replace("\\", "/"),
                "image_abs": str(img_path),
                "weights": weights_str,
                "tracker": "bytetrack.yaml",
                "detections": dets,
            }
            json_path = json_dir / rel_out.with_suffix(".json")
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            plotted = result.plot()
            out_img = img_out_dir / rel_out
            out_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_img), plotted)

            n_frames += 1
            print(f"{video_name}/{rel_within_video}: {len(dets)} detections")

        summary = {
            "video": video_name,
            "frames": n_frames,
            "unique_track_ids": sorted(unique_ids),
            "num_unique_dogs": len(unique_ids),
        }
        summary_path = summary_dir / f"{video_name}.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"Summary {video_name}: num_unique_dogs={summary['num_unique_dogs']} "
            f"(track IDs are fragile with sparse frames) -> {summary_path}"
        )


if __name__ == "__main__":
    main()
