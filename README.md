# dogviddetect

Count **distinct dogs** in a video by combining **object detection** (YOLO12, COCO dog class), **multi-object tracking** (ByteTrack), and **appearance re-identification** (MegaDescriptor via timm), then **clustering** track-level embedding centroids so split or noisy ByteTrack IDs merge into one identity per dog.

This repo supports:

1. A **classic three-step** workflow (sample frames → YOLO + track on disk → Re-ID from JSON).
2. A **single-pass fused** pipeline (`pipeline_fused.py`) that matches the same idea with stronger heuristics (occlusion filtering, optional intra-track split, robust centroids).
3. A **`notebook.ipynb`** that documents and reproduces the fused logic interactively.

---

## Environment

Use a Conda env with Python 3.10+ and GPU optional (CUDA speeds up YOLO and embeddings). The project workspace is set up for:

```bash
conda activate mainenv
```

Typical dependencies: `torch`, `torchvision`, `ultralytics`, `opencv-python`, `timm`, `scikit-learn`, `numpy`, `Pillow`, `tqdm`, `matplotlib` (notebook).

Place YOLO weights (e.g. `yolo12s.pt`) in the repo root or pass `--weights` / `WEIGHTS` to a path. Large weights are gitignored (see `.gitignore`).

---

## Repository layout

| Path | Role |
|------|------|
| `videos/` | Input videos (e.g. `dogvid1.mp4`). |
| `pipeline_fused.py` | **Recommended**: one video read, strided YOLO+ByteTrack, crops, MegaDescriptor, clustering, summary + collages. |
| `step1_sample_frames.py` | Sample N evenly spaced frames per video to `sampled_frames/`. |
| `step2_yolo.py` | YOLO12 + ByteTrack on image folders or extracted full-video frames → JSON + annotated images. |
| `step3_reid.py` | Read step2 JSON, embed crops, average per track, cluster tracks → distinct dog count + collages. |
| `benchmark.py` | Run step2+step3 vs `pipeline_fused` on the same video and compare timings / summaries. |
| `notebook.ipynb` | Explained pipeline + same hyperparameters as the fused script. |
| `approach.md` | Notes on models and literature (not required to run code). |
| `output/` | Default artifact root (frames, JSON, plots, summaries). |

---

## Fused pipeline (`pipeline_fused.py`) — how it works

### 1. Frame sampling (`--stride`)

Only every Nth frame is processed (`--stride`, default `3`). Higher stride = faster run and fewer crops per track, but less temporal coverage. Use `--stride 1` for maximum parity with a dense step2-style run.

### 2. Detection and tracking

On each kept frame, **Ultralytics YOLO** runs with **ByteTrack** (`bytetrack.yaml`), `persist=True`, and **COCO class 16 (dog)** only. Each detection may get a **`track_id`** (ByteTrack identity). Crops are taken from the frame using the box **xyxy**.

### 3. Occlusion filtering (`--max-other-overlap`, default `0.2`)

For each detection with a `track_id`, the pipeline measures how much of **its** bounding box area is covered by **intersections with other dogs’ boxes** on the **same frame**. If that fraction exceeds `max_other_overlap`, the crop is **not** stored. That reduces “two dogs in one crop” embeddings when dogs overlap. Set to **`1.0`** to disable (filter applies only when `max_other_overlap < 1.0`).

### 4. Accumulation

Crops append to `track_crops[byte_track_id]`. A separate counter records how many crops were skipped for occlusion (`crops_skipped_occlusion` in the summary JSON).

### 5. Minimum crops (`--min-crops-per-track`, default `7`)

ByteTrack ids with fewer than this many crops after filtering are **excluded** from embedding / clustering (they do not produce a centroid). Raises precision vs noise at the cost of dropping sparse tracks.

### 6. Intra-track appearance split (`--intra-track-split-threshold`, `--intra-track-min-crops`)

For each surviving ByteTrack id with enough crops, embeddings are computed once. If there are at least `--intra-track-min-crops` crops (default `8`), a **2-cluster** split (cosine, average linkage) is tried on those embeddings. If the cosine **distance** between the two cluster centroids exceeds `--intra-track-split-threshold` (default `0.30`), the track is split into **two sub-tracks**, each with its own internal **`track_uid`** and metadata `byte_track_id` + `split_index`. This mitigates **one ByteTrack id switching between two real dogs**. Set threshold to **`0`** to disable splitting.

### 7. Robust centroid (`--centroid-method`, `--trim-frac`)

Per sub-track, many crop embeddings are aggregated into **one** L2-normalized vector:

- `mean` — plain average.
- `median` — component-wise median.
- `trimmed_mean` (default) — drop the worst-matching fraction (`--trim-frac`, default `0.1`) by cosine similarity to a provisional mean, then average.

### 8. Clustering distinct dogs (`--distance-threshold`, default `0.45`)

**Agglomerative clustering** (cosine distance, average linkage, `distance_threshold` mode) runs on the **matrix of sub-track centroids** — not on individual crops. Centroids closer than the threshold merge into the same cluster → same **`dog_id`**. Larger threshold ⇒ **fewer** clusters (more merging). This merges **different ByteTrack tracks** that belong to the same physical dog.

### 9. Outputs

- **`--output-dir`** (default `output/fused_summary/`): `{video}.json` with `distinct_dog_count`, `dog_assignments`, `track_assignments` (`track_uid`, `byte_track_id`, `split_index`, `crops`, `dog_id`), hyperparameters, timings, occlusion stats; plus `{video}_dog{k}_collage.jpg`.
- **`--artifact-root`** (default `output/`): optional `fused_full_video_frames/`, `fused_yolo_json/`, `fused_yolo_results/`, `fused_logs/`; **always** writes `fused_yolo_summary/{video}.json` (frames processed, unique ByteTrack ids — note that count is **tracks seen**, not final Re-ID dog count).

Example:

```bash
conda activate mainenv
python pipeline_fused.py --video videos/dogvid1.mp4
```

Faster, fewer artifacts:

```bash
python pipeline_fused.py --video videos/dogvid1.mp4 --no-save-artifacts
```

---

## Classic pipeline (step1 → step2 → step3)

1. **`step1_sample_frames.py`** — Extracts a fixed number of stills per video under `sampled_frames/`. Sparse sampling weakens tracker continuity; prefer step2 on **full video** frames when possible.

2. **`step2_yolo.py`** — Runs YOLO + ByteTrack on directories of images or on video-derived frames. Writes detection JSON and plotted images under `output/` (see script headers for defaults).

3. **`step3_reid.py`** — Loads detection JSON, crops dogs from disk, embeds with MegaDescriptor, **mean** centroid per ByteTrack track, then clusters centroids (same family of hyperparameters as `--distance-threshold` / `--min-crops-per-track` in the fused pipeline, without occlusion or intra-track split unless you add them yourself).

Use this path when you already have step2 JSON or want a two-stage disk workflow.

---

## Benchmark

```bash
conda activate mainenv
python benchmark.py --video videos/dogvid1.mp4
```

Spawns subprocesses for the multi-step pipeline vs `pipeline_fused.py` and prints a timing / summary comparison.

---

## Notebook

Open `notebook.ipynb` from the repo root. Config constants mirror **`pipeline_fused.py`** defaults (stride, thresholds, occlusion, split, centroid method). It can also write the same style of artifacts under `output/` when `SAVE_ARTIFACTS` is true; fused summary JSON and collages go to `NOTEBOOK_SUMMARY_DIR` (override to `output/fused_summary` if you want the same path as the CLI).

---

## Interpreting results

- **`distinct_dog_count`** — Number of clusters after Re-ID; this is the pipeline’s answer for “how many different dogs.”
- **`n_bytetrack_tracks_used`** — Number of **sub-track centroids** that entered clustering (after min-crops and optional split), not raw ByteTrack id count.
- **`total_tracks_seen`** — Distinct ByteTrack ids that received at least one crop.
- Collages group all crops assigned to each **`dog_id`**; quality depends on detection boxes, overlap, and thresholds.

---

## Further reading

- `approach.md` — Broader model options and references.
- Inline comments in `pipeline_fused.py` for directory names and CLI defaults.
