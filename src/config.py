from dataclasses import dataclass
import argparse

@dataclass
class Args:
    input: str
    output: str
    fps: float
    max_frames: int
    frame_stride: int
    feature: str
    device: str
    resize_w: int
    deep_batch: int
    knn: int
    auto_k_min: int
    auto_k_max: int
    auto_k_target_lcc: float
    auto_k_eps_cost: float
    apply_lof: int
    lof_contam: float
    dedup_eps: float
    dedup_min_keep_frac: float
    max_2opt_iters: int
    record_every: int
    orientation: str
    save_debug: int
    save_graph: int
    both_orientations: int
    seed: int

def parse_args() -> Args:
    """
    Parse command-line arguments into an :class:`Args` configuration object.
    
    Steps
    -----
    1. Create an :class:`argparse.ArgumentParser` with all supported options.
    2. Add arguments for input/output, frame sampling, feature type, device, and graph settings.
    3. Add arguments for LOF outlier filtering, deduplication, ordering, orientation, and debug saves.
    4. Parse ``sys.argv`` and map the results into an :class:`Args` dataclass instance.
    
    Parameters
    ----------
    None
    
    Returns
    -------
    Args
        Populated configuration object used by the rest of the pipeline.
    """
    ap = argparse.ArgumentParser(
        description="Reconstruct a shuffled video (silent, optimized, auto-config ready)"
    )
    # I/O
    ap.add_argument("--input", required=True, help="Input shuffled video")
    ap.add_argument("--output", required=True,
                    help="Name of output reconstructed video (will be saved under output/).")
    ap.add_argument("--fps", type=float, default=0.0,
                    help="Output FPS (0=use input fps)")
    ap.add_argument("--max_frames", type=int, default=0,
                    help="Max frames to load (0=all)")
    ap.add_argument("--frame_stride", type=int, default=1,
                    help="Read 1 frame every N (speed/experiments)")
    # Features
    ap.add_argument("--feature", type=str, default="hsv_dct_grad",
                    choices=["hsv_dct_grad", "phash", "resnet18", "mobilenetv3"])
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--resize_w", type=int, default=0,
                    help="Resize width before features (0=off)")
    ap.add_argument("--deep_batch", type=int, default=32,
                    help="Batch size for deep features")
    # Graph / auto-k
    ap.add_argument("--knn", type=int, default=12,
                    help="k for mutual kNN (0=auto)")
    ap.add_argument("--auto_k_min", type=int, default=6)
    ap.add_argument("--auto_k_max", type=int, default=1000)
    ap.add_argument("--auto_k_target_lcc", type=float, default=0.65)
    ap.add_argument("--auto_k_eps_cost", type=float, default=0.002)
    # Filtering
    ap.add_argument("--apply_lof", type=int, default=0,
                    help="1=enable LOF outlier removal")
    ap.add_argument("--lof_contam", type=float, default=0.005,
                    help="LOF contamination fraction")
    ap.add_argument("--dedup_eps", type=float, default=0.0,
                    help="DBSCAN eps for dedup (0=off)")
    ap.add_argument("--dedup_min_keep_frac", type=float, default=0.6,
                    help="Abort dedup if < this fraction remains")
    # Ordering
    ap.add_argument("--max_2opt_iters", type=int, default=30000,
                    help="2-opt iterations (reduce for faster)")
    ap.add_argument("--record_every", type=int, default=100,
                    help="Record cost every N iters for plotting (0=off)")
    ap.add_argument("--orientation", type=str, default="auto",
                    choices=["auto", "forward", "reverse"])
    # Debug / output
    ap.add_argument("--save_debug", type=int, default=1,
                    help="Save debug artifacts (plots, sheets, json)")
    ap.add_argument("--save_graph", type=int, default=0,
                    help="Export kNN graph as .gexf")
    ap.add_argument("--both_orientations", type=int, default=1,
                    help="Also save reversed orientation video")
    ap.add_argument("--seed", type=int, default=0,
                    help="Random seed for 2-opt")

    a = ap.parse_args()
    return Args(
        input=a.input,
        output=a.output,
        fps=a.fps,
        max_frames=a.max_frames,
        frame_stride=a.frame_stride,
        feature=a.feature,
        device=a.device,
        resize_w=a.resize_w,
        deep_batch=a.deep_batch,
        knn=a.knn,
        auto_k_min=a.auto_k_min,
        auto_k_max=a.auto_k_max,
        auto_k_target_lcc=a.auto_k_target_lcc,
        auto_k_eps_cost=a.auto_k_eps_cost,
        apply_lof=a.apply_lof,
        lof_contam=a.lof_contam,
        dedup_eps=a.dedup_eps,
        dedup_min_keep_frac=a.dedup_min_keep_frac,
        max_2opt_iters=a.max_2opt_iters,
        record_every=a.record_every,
        orientation=a.orientation,
        save_debug=a.save_debug,
        save_graph=a.save_graph,
        both_orientations=a.both_orientations,
        seed=a.seed,
    )
