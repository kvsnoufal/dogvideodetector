# Re-ID pipeline: reads step2 JSON detections, extracts appearance embeddings per dog crop,
# averages embeddings within each ByteTrack track (temporal grouping), then clusters track
# centroids to merge ID-splits and count distinct dogs.
#
# Run:  conda activate mainenv && python step3_reid.py
# Tune: --distance-threshold (lower = more clusters, higher = fewer clusters)
#       --min-crops-per-track  (drop tiny tracks that are likely false positives)

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_JSON_DIR = PROJECT_ROOT / "output" / "yolo_json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "reid_summary"

REID_MODEL_ID = "hf-hub:BVRA/MegaDescriptor-T-224"


def load_model(device: torch.device):
    print(f"Loading Re-ID model: {REID_MODEL_ID}")
    model = timm.create_model(REID_MODEL_ID, pretrained=True, num_classes=0).to(device).eval()
    cfg = resolve_data_config({}, model=model)
    transform = create_transform(**cfg)
    return transform, model


def collect_detections(json_dir: Path) -> list[dict]:
    records: list[dict] = []
    for jf in sorted(json_dir.rglob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        video = data.get("video", jf.parent.name)
        image_abs = data.get("image_abs", "")
        for det in data.get("detections", []):
            records.append(
                {
                    "video": video,
                    "image_abs": image_abs,
                    "xyxy": det["xyxy"],
                    "track_id": det.get("track_id"),
                    "confidence": det.get("confidence", 0.0),
                }
            )
    return records


def crop_dog(image_abs: str, xyxy: list[float]) -> Image.Image | None:
    p = Path(image_abs)
    if not p.is_file():
        return None
    try:
        img = Image.open(p).convert("RGB")
    except Exception:
        return None
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.width, x2), min(img.height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return img.crop((x1, y1, x2, y2))


@torch.inference_mode()
def extract_embeddings(
    crops: list[Image.Image],
    transform,
    model,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    all_embs: list[np.ndarray] = []
    for i in tqdm(range(0, len(crops), batch_size), desc="Extracting embeddings"):
        batch = crops[i : i + batch_size]
        tensors = torch.stack([transform(img) for img in batch]).to(device)
        embs = model(tensors).cpu().float().numpy()
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        all_embs.append(embs / norms)
    return np.vstack(all_embs)


def build_track_centroids(
    embeddings: np.ndarray,
    records: list[dict],
    min_crops: int,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Average embeddings within each ByteTrack track.

    Returns:
        centroids  – (n_tracks, dim) L2-normalised mean embeddings
        track_ids  – list of ByteTrack track IDs for each centroid
        track_sizes – number of crops that went into each centroid
    """
    groups: dict[int, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        tid = rec.get("track_id")
        if tid is None:
            continue
        groups[tid].append(i)

    centroids, track_ids, track_sizes = [], [], []
    for tid, idxs in sorted(groups.items()):
        if len(idxs) < min_crops:
            continue
        mean_emb = embeddings[idxs].mean(axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb /= norm
        centroids.append(mean_emb)
        track_ids.append(tid)
        track_sizes.append(len(idxs))

    return np.array(centroids), track_ids, track_sizes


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


def build_dog_collage(
    images: list[Image.Image],
    *,
    thumb_size: tuple[int, int] = (160, 160),
    max_tiles: int = 48,
    cols: int = 8,
    gap: int = 4,
    bg: tuple[int, int, int] = (32, 32, 32),
) -> Image.Image | None:
    """Tile thumbnails into a single grid image. Evenly subsamples when len(images) > max_tiles."""
    if not images:
        return None
    if len(images) > max_tiles:
        idxs = np.linspace(0, len(images) - 1, num=max_tiles, dtype=int)
        pick = [images[int(i)] for i in idxs]
    else:
        pick = images

    tw, th = thumb_size
    n = len(pick)
    ncols = min(cols, n)
    nrows = (n + ncols - 1) // ncols
    cell_w, cell_h = tw + gap, th + gap
    out_w = ncols * cell_w + gap
    out_h = nrows * cell_h + gap
    canvas = Image.new("RGB", (out_w, out_h), color=bg)

    for i, img in enumerate(pick):
        r, c = divmod(i, ncols)
        thumb = img.copy()
        thumb.thumbnail((tw, th), Image.Resampling.LANCZOS)
        ox = gap + c * cell_w + (tw - thumb.width) // 2
        oy = gap + r * cell_h + (th - thumb.height) // 2
        canvas.paste(thumb, (ox, oy))

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count distinct dogs via track-averaged Re-ID embeddings + agglomerative clustering"
    )
    parser.add_argument(
        "--json-dir",
        type=Path,
        default=DEFAULT_JSON_DIR,
        help="Directory with step2 JSON outputs (default: ./output/yolo_json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to write reid_summary JSONs (default: ./output/reid_summary)",
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=0.45,
        help="Agglomerative clustering cosine distance threshold (lower = more clusters)",
    )
    parser.add_argument(
        "--min-crops-per-track",
        type=int,
        default=20,
        help="Drop ByteTrack tracks with fewer than this many crops (likely false positives)",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Embedding batch size")
    parser.add_argument(
        "--collage-max-tiles",
        type=int,
        default=48,
        help="Max crops per dog in the Re-ID collage (evenly subsampled)",
    )
    parser.add_argument(
        "--collage-thumb",
        type=int,
        default=160,
        help="Max width/height in pixels for each thumbnail in collages",
    )
    args = parser.parse_args()

    json_dir = args.json_dir.resolve()
    if not json_dir.is_dir():
        print(f"JSON dir not found: {json_dir}", file=sys.stderr)
        print("Run step2_yolo.py first with --video to generate detections.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Collecting detections from JSON files…")
    records = collect_detections(json_dir)
    if not records:
        print("No detections found in JSON files.", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(records)} detections across all frames.")

    print("Cropping dog regions…")
    valid_records: list[dict] = []
    crops: list[Image.Image] = []
    for rec in tqdm(records, desc="Cropping"):
        crop = crop_dog(rec["image_abs"], rec["xyxy"])
        if crop is not None:
            valid_records.append(rec)
            crops.append(crop)

    if not crops:
        print("No valid crops — check image_abs paths in JSON files.", file=sys.stderr)
        sys.exit(1)
    print(f"{len(crops)} valid crops ready for embedding.")

    transform, model = load_model(device)
    embeddings = extract_embeddings(crops, transform, model, args.batch_size, device)
    print(f"Embeddings shape: {embeddings.shape}")

    # Group records by video for per-video summary
    video_record_indices: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(valid_records):
        video_record_indices[rec["video"]].append(i)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    for video_name, indices in sorted(video_record_indices.items()):
        video_embeddings = embeddings[indices]
        video_records = [valid_records[i] for i in indices]

        centroids, track_ids, track_sizes = build_track_centroids(
            video_embeddings, video_records, args.min_crops_per_track
        )

        if len(centroids) == 0:
            print(f"Video: {video_name} — no tracks with enough crops.")
            continue

        print(
            f"Video: {video_name} — {len(centroids)} ByteTrack tracks → clustering with "
            f"distance_threshold={args.distance_threshold}"
        )

        labels = cluster_centroids(centroids, args.distance_threshold)
        distinct_count = len(set(labels))

        track_info = [
            {"track_id": int(tid), "crops": sz, "dog_id": int(lb)}
            for tid, sz, lb in zip(track_ids, track_sizes, labels)
        ]

        summary = {
            "video": video_name,
            "distinct_dog_count": distinct_count,
            "n_bytetrack_tracks": len(centroids),
            "distance_threshold": args.distance_threshold,
            "min_crops_per_track": args.min_crops_per_track,
            "track_assignments": track_info,
        }

        out_path = args.output_dir / f"{video_name}.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        track_to_dog = {t["track_id"]: t["dog_id"] for t in track_info}
        dog_crops: dict[int, list[Image.Image]] = defaultdict(list)
        for idx in indices:
            rec = valid_records[idx]
            tid = rec.get("track_id")
            if tid is None or tid not in track_to_dog:
                continue
            dog_crops[track_to_dog[tid]].append(crops[idx])

        for dog_id, imgs in sorted(dog_crops.items()):
            collage = build_dog_collage(
                imgs,
                thumb_size=(args.collage_thumb, args.collage_thumb),
                max_tiles=args.collage_max_tiles,
            )
            if collage is None:
                continue
            collage_path = args.output_dir / f"{video_name}_dog{dog_id}_collage.jpg"
            collage.save(collage_path, quality=92)
            print(f"  Collage saved       : {collage_path}")

        # Pretty print track → dog mapping
        dog_to_tracks: dict[int, list[int]] = defaultdict(list)
        for t in track_info:
            dog_to_tracks[t["dog_id"]].append(t["track_id"])

        print(f"  distinct_dog_count : {distinct_count}")
        for dog_id, tids in sorted(dog_to_tracks.items()):
            sizes = [next(t["crops"] for t in track_info if t["track_id"] == tid) for tid in tids]
            print(f"  Dog {dog_id}: tracks {tids}  (crops: {sizes})")
        print(f"  Summary saved : {out_path}")
        print()

    print("=" * 60)
    print("Tip: if count is wrong, adjust --distance-threshold")
    print("     lower  → more distinct dogs (split merges)")
    print("     higher → fewer distinct dogs (merge splits)")


if __name__ == "__main__":
    main()
