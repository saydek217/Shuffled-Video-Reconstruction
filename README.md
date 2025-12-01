# Shuffled Video Reconstruction

This project reconstructs the temporal order of a shuffled video using
visual similarity between frames. It uses a combination of feature
extraction, graph-based ordering, and local 2-opt optimization to build
a smooth frame sequence. The output video is **silent** (no audio) and
all artifacts are written to the `output/` directory.

## Project structure

```text
video_reconstruction/
├─ main.py
├─ requirements.txt
├─ README.md
├─ src/
│  ├─ __init__.py
│  ├─ config.py          # CLI + Args dataclass
│  ├─ utils.py           # Logging + small helpers
│  ├─ video_io.py        # Video read / write
│  ├─ features.py        # Classical + deep features
│  ├─ graph_utils.py     # kNN graph, LOF, dedup, auto-k
│  ├─ ordering.py        # Spectral ordering + 2-opt
│  ├─ visualization.py   # Contact sheet, plots, PCA
│  └─ pipeline.py        # End-to-end reconstruction pipeline
└─ output/
   └─ ...                # All generated results
```

You should place your **corrupted / shuffled input video** next to `main.py`
(i.e. in the root directory of the project).

## Installation

1. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Linux / macOS
   # or
   .venv\Scripts\activate           # Windows
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** `torch` and `torchvision` are only required if you want to
   > use deep features (`--feature resnet18` or `--feature mobilenetv3`).
   > For the default classical features (`hsv_dct_grad`), they are not used.

## Basic usage

From the project root, run:

```bash
python main.py --input corrupted_video.mp4 --output reconstructed.mp4
```

This will:

- Read frames from `corrupted_video.mp4`
- Compute classical HSV + DCT + gradient features
- Build a mutual kNN graph and pick a smooth ordering via spectral embedding
- Refine the path using a randomized 2-opt heuristic
- Decide the best orientation automatically (`forward` vs `reverse`)
- Write the following files under `output/`:

  - `reconstructed.mp4` — reconstructed video (chosen orientation)
  - `reconstructed_rev.mp4` — reversed orientation (if `--both_orientations 1`)
  - `reconstructed_contactsheet.png` — contact sheet of the final ordering
  - `reconstructed_opt_history.png` — path cost across 2-opt iterations (if enabled)
  - `reconstructed_degree_hist.png` — kNN graph degree histogram
  - `reconstructed_consec_dist.png` — histogram of consecutive feature distances
  - `reconstructed_pca_scatter.png` — PCA scatter with temporal ordering overlay
  - `reconstructed_autok_lcc_vs_k.png` & `..._cost_vs_k.png` — auto-k diagnostics (if auto-k used)
  - `reconstructed_order.txt` — mapping from output position to input frame index
  - `reconstructed_kept_idx.npy` — NumPy array of kept frame indices
  - `reconstructed_report.json` — JSON report with all important settings

All paths above use `reconstructed` as prefix because you passed
`--output reconstructed.mp4`. If you choose a different output name, that
prefix changes accordingly.

## Important CLI options (summary)

- `--input`: path to your shuffled / corrupted video.
- `--output`: **name** of output video. It will be placed inside `output/`.
- `--fps`: override the output FPS (0 = reuse input FPS).
- `--max_frames`: limit number of frames to load (0 = all).
- `--frame_stride`: read 1 frame every N (for speed).
- `--feature`: feature type:
  - `hsv_dct_grad` (default, handcrafted)
  - `phash` (perceptual hash)
  - `resnet18` (deep features)
  - `mobilenetv3` (deep features)
- `--device`: `cpu` or `cuda` (used only for deep features).
- `--knn`: mutual kNN parameter (0 = auto-select a good k).
- `--apply_lof`: set to 1 to enable Local Outlier Factor filtering.
- `--dedup_eps`: DBSCAN epsilon to deduplicate near-identical frames.
- `--max_2opt_iters`: number of 2-opt iterations (trade-off speed / quality).
- `--orientation`: `auto` (default), `forward`, or `reverse`.
- `--save_debug`: set to 0 to skip all plots / JSON diagnostics.
- `--both_orientations`: set to 0 to only save the chosen orientation.

For a quick run with fewer iterations and no plots (for debugging):

```bash
python main.py     --input corrupted_video.mp4     --output quick_test.mp4     --max_2opt_iters 5000     --record_every 0     --save_debug 0
```

---

## Perspectives & possible extensions

This project is deliberately kept **simple and self-contained** but it can be
extended in several directions if you want to turn it into a more “production”
tool or research playground.

### 1. Dockerization

- Provide a `Dockerfile` that:
  - Starts from a slim Python base image (or CUDA base image for GPU support),
  - Installs system dependencies (e.g. `ffmpeg`, OpenCV requirements),
  - Installs `requirements.txt`,
  - Exposes `main.py` as the container entrypoint.
- Example usage:

  ```bash
  docker build -t video-recon .
  docker run --rm -v $PWD:/app video-recon       python main.py --input corrupted_video.mp4 --output reconstructed.mp4
  ```

This makes the environment fully reproducible and easy to run on servers.

### 2. FastAPI microservice

Wrap the pipeline into a small REST API (for demo or internal tooling):

- Add a `server.py` that exposes endpoints such as:
  - `POST /reconstruct` — accept a video file upload and reconstruction options,
  - `GET /status/{job_id}` — query progress (if you add queuing),
  - `GET /result/{job_id}` — download reconstructed video and report.
- Internally, the API would:
  - Save the uploaded video to a temp folder,
  - Call `run_pipeline(cfg)` with appropriate arguments,
  - Stream or return paths to the generated artifacts.

This turns the project into a **service** usable from a web dashboard or other tools.

### 3. Alternative graph constructions

Currently, the main option is a **mutual kNN graph** with optional auto-k.  
You could add more graph-building strategies and expose them as a CLI flag, e.g.:

- **SNN graph (Shared Nearest Neighbors)**:
  - Connect frames that share many common neighbors,
  - More robust in dense clusters or noisy regions.
- **ε-neighborhood graph**:
  - Connect frames whose feature distance is below a global threshold `eps`,
  - Good when distance scales are known.
- **Full RBF graph**:
  - Fully connected graph with `exp(-d² / (2σ²))` weights,
  - Useful for spectral methods but more expensive on long videos.

Example future CLI option:

```bash
--graph_mode knn        # current default
--graph_mode snn        # shared nearest neighbors
--graph_mode eps        # epsilon-neighborhood
--graph_mode full_rbf   # dense RBF graph
```

### 4. Additional feature types

The current features are:

- Classical: HSV histogram + DCT + gradient (`hsv_dct_grad`)
- Binary: perceptual hash (`phash`)
- Deep: ResNet-18, MobileNetV3

You could experiment with richer or more local motion-aware descriptors, e.g.:

- **Local keypoint descriptors**:
  - SIFT, SURF, ORB, BRISK… (OpenCV),
  - Build a “bag of visual words” or simple average pooling over descriptors.
- **Optical flow statistics**:
  - Estimate motion vectors between neighboring frames,
  - Use global histograms of flow magnitude/direction to measure similarity.
- **CLIP / Vision Transformers**:
  - Use modern vision encoders (CLIP, ViT) for semantic similarity,
  - Might perform better on complex scenes or camera motion.

These can be plugged into `features.py` in the same style as existing
feature modes, and exposed as new values for `--feature`.

### 5. Audio handling

Currently the tool produces **silent** videos for simplicity.  
Possible audio-related extensions:

- Extract the original audio with `ffmpeg`,
- Reorder audio segments to follow the reconstructed visual runs,
- Add crossfades between chunks to hide seams,
- Or provide several modes:
  - `--audio_mode copy` (keep original, no reordering),
  - `--audio_mode reorder` (experimental, chunk-based).

This is especially interesting if you want to reconstruct not just the
visual story but also the **temporal coherence of speech / sound**.

### 6. Evaluation & benchmarking

For research use, you may want to:

- Add a `benchmark.py` script that:
  - Runs multiple configurations (`--feature`, `--graph_mode`, `--knn`, etc.),
  - Logs metrics into a CSV or JSON file,
  - Plots trade-offs between reconstruction quality and runtime.

---

Even without these extensions, the current code already provides a clean,
modular baseline: **read → feature → graph → order → 2-opt → visualize**.  
The perspectives above are mainly here to show how the design can scale to
more advanced use cases (cloud deployment, web UI, richer features, and
graph variants).
