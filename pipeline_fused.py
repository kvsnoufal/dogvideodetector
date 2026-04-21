# Fused single-pass pipeline: YOLO12 + ByteTrack + Re-ID in one read of the video.
# Processes every --stride-th frame, crops dogs in-memory, embeds after tracking,
# then clusters track centroids to count distinct dogs.
#
# With --save-artifacts (default True), also writes step2-style outputs under
# --artifact-root (default ./output): fused_full_video_frames/, fused_yolo_json/,
# fused_yolo_results/, fused_yolo_summary/, fused_logs/, plus fused_summary/
# JSON and step3-style per-dog collages. Frames/JSON/plots exist only for frames
# where YOLO runs (every Nth frame); use --stride 1 for full-frame parity with step2.
#
# Run:  conda activate mainenv && python pipeline_fused.py --video videos/dogvid1.mp4
# Tune: --stride (higher = faster, fewer crops per track)
#       --distance-threshold / --min-crops-per-track  (same semantics as step3_reid.py)
#       --max-other-overlap  (skip crops heavily overlapped by other dogs; use 1.0 to disable)
#       --intra-track-split-threshold / --intra-track-min-crops  (split one ByteTrack into two)
#       --centroid-method / --trim-frac  (robust per-subtrack embedding aggregate)

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from tqdm import tqdm
from ultralytics import YOLO

from step3_reid import build_dog_collage

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "fused_summary"
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "output"
DEFAULT_WEIGHTS = "yolo12s.pt"
REID_MODEL_ID = "hf-hub:BVRA/MegaDescriptor-T-224"
COCO_DOG_CLASS_ID = 16
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

FUSED_FRAMES_DIRNAME = "fused_full_video_frames"
FUSED_YOLO_JSON_DIRNAME = "fused_yolo_json"
FUSED_YOLO_RESULTS_DIRNAME = "fused_yolo_results"
FUSED_YOLO_SUMMARY_DIRNAME = "fused_yolo_summary"
FUSED_LOGS_DIRNAME = "fused_logs"


def resolve_weights(weights: str) -> str:
    wp = Path(weights)
    if wp.is_file():
        return str(wp.resolve())
    return weights


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def get_detections(result, names: dict) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    ids_tensor = getattr(boxes, "id", None)
    dets = []
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        tid = int(ids_tensor[i]) if ids_tensor is not None and i < len(ids_tensor) else None
        dets.append({"track_id": tid, "class_id": cls, "class_name": names.get(cls, str(cls)),
                     "confidence": conf, "xyxy": [x1, y1, x2, y2]})
    return dets


def crop_pil(img_pil: Image.Image, xyxy: list[float]) -> Image.Image | None:
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_pil.width, x2), min(img_pil.height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return img_pil.crop((x1, y1, x2, y2))


def _bbox_area(xyxy: list[float]) -> float:
    x1, y1, x2, y2 = xyxy
    return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))


def _intersection_area(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def other_dog_overlap_fraction(self_xyxy: list[float], other_xyxys: list[list[float]]) -> float:
    """Sum of intersection areas with other boxes / area(self), capped at 1.0."""
    area = _bbox_area(self_xyxy)
    if area <= 0:
        return 0.0
    total = sum(_intersection_area(self_xyxy, o) for o in other_xyxys)
    return min(1.0, total / area)


# ---------------------------------------------------------------------------
# Re-ID helpers  (same as step3_reid.py)
# ---------------------------------------------------------------------------

def load_reid_model(device: torch.device):
    print(f"  Loading Re-ID model: {REID_MODEL_ID}")
    model = timm.create_model(REID_MODEL_ID, pretrained=True, num_classes=0).to(device).eval()
    cfg = resolve_data_config({}, model=model)
    transform = create_transform(**cfg)
    return transform, model


@torch.inference_mode()
def embed_crops(
    crops: list[Image.Image],
    transform,
    reid_model,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    all_embs: list[np.ndarray] = []
    for i in tqdm(range(0, len(crops), batch_size), desc="  Embedding crops", leave=False):
        batch = crops[i : i + batch_size]
        tensors = torch.stack([transform(img) for img in batch]).to(device)
        embs = reid_model(tensors).cpu().float().numpy()
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        all_embs.append(embs / np.where(norms == 0, 1.0, norms))
    return np.vstack(all_embs)


def aggregate_track_embedding(embs: np.ndarray, method: str, trim_frac: float) -> np.ndarray:
    """L2-normalized aggregate of per-crop embeddings (rows already unit-norm)."""
    if embs.size == 0:
        return np.zeros(0, dtype=np.float32)
    if len(embs) == 1:
        v = embs[0].astype(np.float64)
        n = np.linalg.norm(v)
        return (v / n).astype(np.float32) if n > 0 else embs[0]

    if method == "mean":
        v = embs.mean(axis=0)
    elif method == "median":
        v = np.median(embs, axis=0)
    elif method == "trimmed_mean":
        n = len(embs)
        k = max(1, int(round(n * trim_frac)))
        k = min(k, n - 1)
        prov = embs.mean(axis=0)
        pn = np.linalg.norm(prov)
        if pn <= 0:
            v = embs.mean(axis=0)
        else:
            prov_u = prov / pn
            sims = embs @ prov_u
            worst = np.argsort(sims)[:k]
            keep = np.ones(n, dtype=bool)
            keep[worst] = False
            v = embs[keep].mean(axis=0)
    else:
        raise ValueError(f"Unknown centroid method: {method}")

    norm = np.linalg.norm(v)
    out = (v / norm).astype(np.float32) if norm > 0 else v.astype(np.float32)
    return out


def build_track_centroids(
    track_crops: dict[int, list[Image.Image]],
    transform,
    reid_model,
    batch_size: int,
    device: torch.device,
    min_crops: int,
    centroid_method: str,
    trim_frac: float,
    *,
    intra_track_min_crops: int,
    intra_track_split_threshold: float,
) -> tuple[np.ndarray, list[int], list[int], dict[int, list[Image.Image]], dict[int, dict]]:
    """Per ByteTrack id: embed once, optional 2-way split, robust centroid per sub-track uid."""
    centroids: list[np.ndarray] = []
    track_uids: list[int] = []
    track_sizes: list[int] = []
    uid_crops: dict[int, list[Image.Image]] = {}
    uid_meta: dict[int, dict] = {}
    next_uid = 1

    for byte_tid in sorted(track_crops.keys()):
        crops = track_crops[byte_tid]
        if len(crops) < min_crops:
            continue

        embs = embed_crops(crops, transform, reid_model, batch_size, device)

        split_groups: list[tuple[list[Image.Image], np.ndarray]]
        if (
            intra_track_split_threshold > 0
            and len(crops) >= intra_track_min_crops
            and len(crops) >= 2
        ):
            labels = AgglomerativeClustering(
                n_clusters=2,
                metric="cosine",
                linkage="average",
            ).fit_predict(embs)
            idx0 = np.where(labels == 0)[0]
            idx1 = np.where(labels == 1)[0]
            c0 = aggregate_track_embedding(embs[idx0], "mean", 0.0)
            c1 = aggregate_track_embedding(embs[idx1], "mean", 0.0)
            cos_dist = float(1.0 - np.clip(np.dot(c0.astype(np.float64), c1.astype(np.float64)), -1.0, 1.0))
            if cos_dist > intra_track_split_threshold:
                split_groups = [
                    ([crops[i] for i in idx0.tolist()], embs[idx0]),
                    ([crops[i] for i in idx1.tolist()], embs[idx1]),
                ]
            else:
                split_groups = [(list(crops), embs)]
        else:
            split_groups = [(list(crops), embs)]

        for split_index, (sub_crops, sub_embs) in enumerate(split_groups):
            if len(sub_crops) < min_crops:
                continue
            uid = next_uid
            next_uid += 1
            uid_crops[uid] = sub_crops
            uid_meta[uid] = {"byte_track_id": int(byte_tid), "split_index": int(split_index)}
            agg = aggregate_track_embedding(sub_embs, centroid_method, trim_frac)
            centroids.append(agg)
            track_uids.append(uid)
            track_sizes.append(len(sub_crops))

    if not centroids:
        return np.array([]), [], [], {}, {}

    return np.array(centroids), track_uids, track_sizes, uid_crops, uid_meta


def cluster_centroids(centroids: np.ndarray, distance_threshold: float) -> np.ndarray:
    if len(centroids) == 1:
        return np.array([0])
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    return clustering.fit_predict(centroids)


# ---------------------------------------------------------------------------
# Main tracking + embedding loop
# ---------------------------------------------------------------------------

def process_video(
    video_path: Path,
    *,
    weights: str,
    weights_str: str,
    stride: int,
    conf: float,
    imgsz: int,
    transform,
    reid_model,
    batch_size: int,
    device: torch.device,
    min_crops: int,
    distance_threshold: float,
    max_other_overlap: float,
    intra_track_min_crops: int,
    intra_track_split_threshold: float,
    centroid_method: str,
    trim_frac: float,
    output_dir: Path,
    save_artifacts: bool,
    artifact_root: Path,
    collage_max_tiles: int,
    collage_thumb: int,
) -> dict:
    t_start = time.perf_counter()
    video_name = video_path.stem
    stem = video_name

    # --- Detection + crop collection ---
    yolo = YOLO(weights)
    names = dict(yolo.names) if hasattr(yolo, "names") else {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Cannot open video: {video_path}", file=sys.stderr)
        return {}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    track_crops: dict[int, list[Image.Image]] = defaultdict(list)
    unique_track_ids: set[int] = set()
    crops_skipped_occlusion = 0

    extract_sub = artifact_root / FUSED_FRAMES_DIRNAME / video_name
    json_base = artifact_root / FUSED_YOLO_JSON_DIRNAME
    img_out_base = artifact_root / FUSED_YOLO_RESULTS_DIRNAME
    summary_tracking_dir = artifact_root / FUSED_YOLO_SUMMARY_DIRNAME
    log_fp = None

    if save_artifacts:
        extract_sub.mkdir(parents=True, exist_ok=True)
        json_base.mkdir(parents=True, exist_ok=True)
        img_out_base.mkdir(parents=True, exist_ok=True)
        log_dir = artifact_root / FUSED_LOGS_DIRNAME
        log_dir.mkdir(parents=True, exist_ok=True)
        log_fp = open(log_dir / f"{video_name}.log", "w", encoding="utf-8")

    track_kw = {
        "tracker": "bytetrack.yaml",
        "persist": True,
        "conf": conf,
        "imgsz": imgsz,
        "classes": [COCO_DOG_CLASS_ID],
        "verbose": False,
    }

    processed_frames = 0
    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="  Tracking frames", unit="fr", leave=False)

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break

            pbar.update(1)

            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            # Run YOLO+ByteTrack on this frame
            results = yolo.track(source=bgr, **track_kw)
            result = results[0]

            img_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            dets = get_detections(result, names)
            tracked = [d for d in dets if d.get("track_id") is not None]
            for i, det in enumerate(tracked):
                tid = det.get("track_id")
                if tid is not None:
                    unique_track_ids.add(int(tid))
                others = [tracked[j]["xyxy"] for j in range(len(tracked)) if j != i]
                if max_other_overlap < 1.0 and other_dog_overlap_fraction(det["xyxy"], others) > max_other_overlap:
                    crops_skipped_occlusion += 1
                    continue
                crop = crop_pil(img_pil, det["xyxy"])
                if crop is not None:
                    track_crops[int(tid)].append(crop)

            if save_artifacts:
                rel_name = f"{stem}_frame_{frame_idx:06d}_f{frame_idx:06d}.jpg"
                img_path = extract_sub / rel_name
                cv2.imwrite(str(img_path), bgr)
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
                json_path = json_base / rel_out.with_suffix(".json")
                json_path.parent.mkdir(parents=True, exist_ok=True)
                json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

                plotted = result.plot()
                out_img = img_out_base / rel_out
                out_img.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_img), plotted)

                msg = f"{video_name}/{rel_name}: {len(dets)} detections"
                print(msg)
                if log_fp:
                    log_fp.write(msg + "\n")
                    log_fp.flush()

            processed_frames += 1
            frame_idx += 1
    finally:
        pbar.close()
        cap.release()
        if log_fp is not None:
            log_fp.close()

    t_after_tracking = time.perf_counter()

    total_crops = sum(len(v) for v in track_crops.values())
    print(f"  Tracked {processed_frames}/{total_frames} frames (stride={stride}), "
          f"{len(track_crops)} tracks, {total_crops} crops "
          f"(skipped {crops_skipped_occlusion} occluded crops, max_other_overlap={max_other_overlap})")

    summary_tracking_dir.mkdir(parents=True, exist_ok=True)
    tracking_summary = {
        "video": video_name,
        "frames": processed_frames,
        "unique_track_ids": sorted(unique_track_ids),
        "num_unique_dogs": len(unique_track_ids),
        "source_video": str(video_path.resolve()),
        "extracted_frames_dir": str(extract_sub.resolve()) if save_artifacts else "",
        "stride": stride,
        "save_artifacts": save_artifacts,
    }
    (summary_tracking_dir / f"{video_name}.json").write_text(
        json.dumps(tracking_summary, indent=2), encoding="utf-8"
    )

    # --- Embedding + optional intra-track split + clustering ---
    centroids, track_uids, track_sizes, uid_crops, uid_meta = build_track_centroids(
        track_crops,
        transform,
        reid_model,
        batch_size,
        device,
        min_crops,
        centroid_method,
        trim_frac,
        intra_track_min_crops=intra_track_min_crops,
        intra_track_split_threshold=intra_track_split_threshold,
    )

    t_after_embedding = time.perf_counter()

    if len(centroids) == 0:
        print("  No tracks survived min_crops filter.", file=sys.stderr)
        return {}

    labels = cluster_centroids(centroids, distance_threshold)
    distinct_count = len(set(labels))

    t_end = time.perf_counter()

    # --- Build summary ---
    dog_to_tracks: dict[int, list] = defaultdict(list)
    track_assignments: list[dict] = []
    for uid, sz, lb in zip(track_uids, track_sizes, labels):
        meta = uid_meta.get(int(uid), {})
        byte_tid = int(meta.get("byte_track_id", uid))
        split_ix = int(meta.get("split_index", 0))
        dog_to_tracks[int(lb)].append(
            {
                "track_uid": int(uid),
                "byte_track_id": byte_tid,
                "split_index": split_ix,
                "crops": sz,
            }
        )
        track_assignments.append(
            {
                "track_uid": int(uid),
                "byte_track_id": byte_tid,
                "split_index": split_ix,
                "crops": int(sz),
                "dog_id": int(lb),
            }
        )

    track_to_dog = {int(uid): int(lb) for uid, lb in zip(track_uids, labels)}
    dog_crops: dict[int, list[Image.Image]] = defaultdict(list)
    for uid in track_uids:
        dog_crops[track_to_dog[int(uid)]].extend(uid_crops[int(uid)])

    summary = {
        "video": video_name,
        "distinct_dog_count": distinct_count,
        "n_bytetrack_tracks_used": len(centroids),
        "total_tracks_seen": len(track_crops),
        "total_crops": total_crops,
        "crops_skipped_occlusion": crops_skipped_occlusion,
        "max_other_overlap": max_other_overlap,
        "intra_track_min_crops": intra_track_min_crops,
        "intra_track_split_threshold": intra_track_split_threshold,
        "centroid_method": centroid_method,
        "trim_frac": trim_frac,
        "frames_processed": processed_frames,
        "total_frames": total_frames,
        "stride": stride,
        "distance_threshold": distance_threshold,
        "min_crops_per_track": min_crops,
        "timings": {
            "tracking_s": round(t_after_tracking - t_start, 2),
            "embedding_s": round(t_after_embedding - t_after_tracking, 2),
            "clustering_s": round(t_end - t_after_embedding, 3),
            "total_s": round(t_end - t_start, 2),
        },
        "dog_assignments": dict(sorted(dog_to_tracks.items())),
        "track_assignments": track_assignments,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{video_name}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for dog_id, imgs in sorted(dog_crops.items()):
        collage = build_dog_collage(
            imgs,
            thumb_size=(collage_thumb, collage_thumb),
            max_tiles=collage_max_tiles,
        )
        if collage is None:
            continue
        collage_path = output_dir / f"{video_name}_dog{dog_id}_collage.jpg"
        collage.save(collage_path, quality=92)
        print(f"  Collage saved       : {collage_path}")

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fused YOLO+ByteTrack+Re-ID: one-pass video + optional step2-style "
        "artifacts and step3-style collages under --artifact-root / --output-dir"
    )
    parser.add_argument("--video", type=Path, required=True, help="Video file to process")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS)
    parser.add_argument("--stride", type=int, default=3,
                        help="Process every Nth frame (default: 3)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--distance-threshold", type=float, default=0.45)
    parser.add_argument("--min-crops-per-track", type=int, default=7,
                        help="Min crops to keep a track (default 7, scaled for stride=3)")
    parser.add_argument(
        "--max-other-overlap",
        type=float,
        default=0.2,
        help="Skip a crop when sum(intersection with other dog boxes)/area(self) exceeds this "
        "(default 0.2). Use 1.0 to disable occlusion filtering.",
    )
    parser.add_argument(
        "--intra-track-min-crops",
        type=int,
        default=8,
        help="Min crops on a ByteTrack id before attempting a 2-way appearance split (default 8)",
    )
    parser.add_argument(
        "--intra-track-split-threshold",
        type=float,
        default=0.30,
        help="If cosine distance between 2 cluster centroids exceeds this, split the track "
        "(default 0.30). Use 0 to disable splitting.",
    )
    parser.add_argument(
        "--centroid-method",
        type=str,
        choices=("mean", "median", "trimmed_mean"),
        default="trimmed_mean",
        help="How to aggregate per-crop embeddings into one vector per sub-track (default trimmed_mean)",
    )
    parser.add_argument(
        "--trim-frac",
        type=float,
        default=0.1,
        help="For trimmed_mean: fraction of worst-matching crops dropped before averaging (default 0.1)",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Fused summary JSON and per-dog collages (default: ./output/fused_summary)")
    parser.add_argument(
        "--save-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write frames, per-frame JSON, annotated images, and fused_logs (default: true). "
        "fused_yolo_summary is always written under --artifact-root. "
        "Use --no-save-artifacts to skip frames/JSON/plots/logs only; fused summary JSON and "
        "collages in --output-dir are always written.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Root for fused_* artifact dirs (default: ./output)",
    )
    parser.add_argument(
        "--collage-max-tiles",
        type=int,
        default=48,
        help="Max crops per dog collage (evenly subsampled)",
    )
    parser.add_argument(
        "--collage-thumb",
        type=int,
        default=160,
        help="Max width/height in pixels for each collage thumbnail",
    )
    args = parser.parse_args()

    video_path = args.video.resolve()
    if not video_path.is_file():
        print(f"Video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    weights_str = resolve_weights(args.weights)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    t0 = time.perf_counter()
    print("Loading Re-ID model…")
    transform, reid_model = load_reid_model(device)
    t_model = time.perf_counter()
    print(f"Model loaded in {t_model - t0:.1f}s\n")

    summary = process_video(
        video_path,
        weights=weights_str,
        weights_str=weights_str,
        stride=args.stride,
        conf=args.conf,
        imgsz=args.imgsz,
        transform=transform,
        reid_model=reid_model,
        batch_size=args.batch_size,
        device=device,
        min_crops=args.min_crops_per_track,
        distance_threshold=args.distance_threshold,
        max_other_overlap=args.max_other_overlap,
        intra_track_min_crops=args.intra_track_min_crops,
        intra_track_split_threshold=args.intra_track_split_threshold,
        centroid_method=args.centroid_method,
        trim_frac=args.trim_frac,
        output_dir=args.output_dir.resolve(),
        save_artifacts=args.save_artifacts,
        artifact_root=args.artifact_root.resolve(),
        collage_max_tiles=args.collage_max_tiles,
        collage_thumb=args.collage_thumb,
    )

    if not summary:
        sys.exit(1)

    t = summary["timings"]
    print(f"\n{'='*55}")
    print(f"Video          : {summary['video']}")
    print(f"Frames         : {summary['frames_processed']}/{summary['total_frames']} "
          f"(stride={summary['stride']})")
    print(f"Sub-tracks used: {summary['n_bytetrack_tracks_used']} / "
          f"{summary['total_tracks_seen']} byte tracks (min_crops≥{summary['min_crops_per_track']})")
    print(f"Crops embedded : {summary['total_crops']}")
    print(f"{'─'*55}")
    print(f"DISTINCT DOGS  : {summary['distinct_dog_count']}")
    print(f"{'─'*55}")
    for dog_id, tracks in summary["dog_assignments"].items():
        parts = [
            f"uid{t['track_uid']}(byte{t['byte_track_id']}.{t['split_index']})"
            for t in tracks
        ]
        sizes = [t["crops"] for t in tracks]
        print(f"  Dog {dog_id}: {' '.join(parts)}  (crops: {sizes})")
    print(f"{'─'*55}")
    print(f"Tracking time  : {t['tracking_s']}s")
    print(f"Embedding time : {t['embedding_s']}s")
    print(f"Clustering time: {t['clustering_s']}s")
    print(f"Pipeline total : {t['total_s']}s  (excl. model load)")
    print(f"{'='*55}")
    print(f"Summary saved  : {args.output_dir / (summary['video'] + '.json')}")
    if args.save_artifacts:
        ar = args.artifact_root.resolve()
        vn = summary["video"]
        print(f"Artifacts root : {ar}")
        print(f"  frames / json / plots: {FUSED_FRAMES_DIRNAME}/{vn}, "
              f"{FUSED_YOLO_JSON_DIRNAME}/{vn}, {FUSED_YOLO_RESULTS_DIRNAME}/{vn}")
        print(f"  tracking summary     : {FUSED_YOLO_SUMMARY_DIRNAME}/{vn}.json")
        print(f"  per-frame log        : {FUSED_LOGS_DIRNAME}/{vn}.log")


if __name__ == "__main__":
    main()
