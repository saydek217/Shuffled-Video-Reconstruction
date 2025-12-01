import os
import time
import json

import numpy as np
import networkx as nx

from .config import Args
from .utils import info, warn, ensure_dir
from .video_io import load_video, save_video
from .features import compute_features
from .graph_utils import (
    build_mutual_knn_graph,
    largest_component_nodes,
    apply_lof_mask,
    deduplicate_mask,
    auto_pick_k_mutual_knn,
)
from .ordering import (
    spectral_order_metric_aware,
    path_cost,
    two_opt,
    mean_abs_pixel_diff,
)
from .visualization import (
    save_contact_sheet,
    plot_list,
    plot_degree_hist,
    plot_consecutive_dist_hist,
    plot_pca_scatter,
    plot_lcc_cost_vs_k,
)

DEFAULT_OUTPUT_DIR = "output"

def resolve_output_path(output_name: str, base_dir: str = DEFAULT_OUTPUT_DIR) -> str:
    """
    Resolve the final output file path under a given base directory.
    
    Steps
    -----
    1. Check whether the requested output path is absolute.
    2. If it is absolute, return it unchanged.
    3. Otherwise, join it with the provided base directory to form an absolute path.
    
    Parameters
    ----------
    base_dir : str
        Root directory in which relative output paths should be placed.
    output_name : str
        Requested output file name or path.
    
    Returns
    -------
    str
        Absolute path where the reconstructed video will be written.
    """
    if os.path.isabs(output_name):
        return output_name
    return os.path.join(base_dir, output_name)

def run_pipeline(cfg: Args) -> int:
    """
    Run the complete video reconstruction pipeline given a configuration object.
    
    Steps
    -----
    1. Load frames and input FPS from the corrupted video using :func:`load_video`.
    2. Extract per-frame feature vectors with :func:`compute_features`.
    3. Optionally auto-tune the k parameter and build a mutual kNN graph on the features.
    4. Restrict to the largest connected component, apply LOF filtering, and deduplicate near-duplicate frames.
    5. Compute an initial spectral order, refine it with 2-opt, and choose the best orientation.
    6. Save the reconstructed video, frame order, and diagnostic plots and JSON report.
    
    Parameters
    ----------
    cfg : Args
        Configuration object describing input, output, and algorithm settings.
    
    Returns
    -------
    int
        Exit status code (0 on success, non-zero on failure).
    """
    t0 = time.time()

    # 1) Frames
    frames, in_fps = load_video(cfg.input,
                                max_frames=cfg.max_frames,
                                frame_stride=cfg.frame_stride)
    if len(frames) < 2:
        raise RuntimeError("Not enough frames.")

    # 2) Features
    feats, metric, feat_info = compute_features(
        frames,
        feature=cfg.feature,
        resize_w=cfg.resize_w,
        device=cfg.device,
        batch=cfg.deep_batch,
    )
    info(f"Features: {feats.shape} ({feat_info}, metric={metric})")

    # 3) Auto / manual k + Graph
    diag = None
    if cfg.knn <= 0:
        k_auto, diag = auto_pick_k_mutual_knn(
            feats,
            metric=metric,
            k_min=cfg.auto_k_min,
            k_max=min(cfg.auto_k_max, len(feats) - 1),
            target_lcc_frac=cfg.auto_k_target_lcc,
            eps_cost=cfg.auto_k_eps_cost,
        )
        cfg.knn = k_auto
        info(f"Auto-picked k={cfg.knn} (LCC≈{diag['picked_lcc_frac']:.3f}, cost={diag['picked_cost']:.4f})")

    info(f"Building mutual kNN graph (k={cfg.knn}, metric={metric})…")
    G, sigma = build_mutual_knn_graph(feats, k=cfg.knn, metric=metric)
    lcc_nodes = np.array(largest_component_nodes(G), dtype=int)
    info(f"LCC size: {len(lcc_nodes)}/{len(feats)} (σ≈{sigma:.6f})")

    kept = lcc_nodes.copy()

    # 4) LOF
    if cfg.apply_lof:
        mask = apply_lof_mask(
            feats[kept],
            n_neighbors=min(20, len(kept) - 1),
            contamination=cfg.lof_contam,
            metric=metric,
        )
        kept = kept[mask]
        info(f"After LOF keep: {len(kept)}")

    # 5) Dedup
    if cfg.dedup_eps and cfg.dedup_eps > 0.0:
        dmask = deduplicate_mask(
            feats[kept],
            eps=cfg.dedup_eps,
            min_samples=2,
            metric=metric,
            min_keep_frac=cfg.dedup_min_keep_frac,
        )
        kept = kept[dmask]
        info(f"After dedup keep: {len(kept)}")

    if len(kept) < 2:
        raise RuntimeError("Too few frames remain after filtering.")

    # 6) Order + 2-opt
    feats_k = feats[kept]
    ord0_local = spectral_order_metric_aware(
        feats_k,
        n_neighbors=min(cfg.knn, max(2, len(kept) - 1)),
        metric=metric,
    )
    ord0 = kept[ord0_local]
    cost0 = path_cost(ord0, feats, metric=metric)
    info(f"Initial path cost: {cost0:.6f}")

    ord_ref_local, hist = two_opt(
        ord0_local.copy(),
        feats_k,
        max_iters=cfg.max_2opt_iters,
        metric=metric,
        record_every=cfg.record_every,
        seed=cfg.seed,
    )
    ord_ref = kept[ord_ref_local]
    cost1 = path_cost(ord_ref, feats, metric=metric)
    info(f"Refined path cost: {cost1:.6f} (Δ={cost1 - cost0:.6f})")

    # 7) Orientation
    if cfg.orientation == "forward":
        ord_final = ord_ref
        chosen = "forward"
    elif cfg.orientation == "reverse":
        ord_final = ord_ref[::-1]
        chosen = "reverse"
    else:
        cost_rev = path_cost(ord_ref[::-1], feats, metric=metric)
        f_s = mean_abs_pixel_diff(frames, ord_ref)
        r_s = mean_abs_pixel_diff(frames, ord_ref[::-1])
        if (cost_rev + 1e-6 < cost1) or (abs(cost_rev - cost1) <= 1e-6 and r_s < f_s):
            ord_final = ord_ref[::-1]
            chosen = "reverse"
        else:
            ord_final = ord_ref
            chosen = "forward"

    # 8) Save outputs in output/ directory
    out_fps = cfg.fps if cfg.fps > 0 else in_fps
    output_path = resolve_output_path(cfg.output, base_dir=DEFAULT_OUTPUT_DIR)
    root, ext = os.path.splitext(output_path)
    ensure_dir(output_path)
    ordered_frames = [frames[i] for i in ord_final]

    save_video(ordered_frames, root + ext, out_fps)

    if cfg.both_orientations:
        save_video(list(reversed(ordered_frames)), root + "_rev" + ext, out_fps)

    # Debug artifacts
    if cfg.save_debug:
        from .visualization import MATPLOTLIB_OK  # for potential conditional
        save_contact_sheet(frames, ord_final, root + "_contactsheet.png", cols=12, scale=0.35)
        if cfg.record_every and len(hist) > 0:
            plot_list(
                hist,
                xlabel="Iteration (x1)",
                ylabel="Path cost",
                title="2-opt optimization history",
                out_png=root + "_opt_history.png",
            )
        plot_degree_hist(G, out_png=root + "_degree_hist.png")
        plot_consecutive_dist_hist(feats, ord_final, metric, out_png=root + "_consec_dist.png")
        plot_pca_scatter(feats, ord_final, out_png=root + "_pca_scatter.png")
        if diag:
            plot_lcc_cost_vs_k(diag, out_prefix=root + "_autok")

        if cfg.save_graph:
            try:
                nx.write_gexf(G, root + "_graph.gexf")
                info(f"Saved graph: {root + '_graph.gexf'}")
            except Exception as e:
                warn(f"GEXF export failed: {e}")

        # Order & report
        order_txt = root + "_order.txt"
        with open(order_txt, "w", encoding="utf-8") as f:
            f.write("output_position\tinput_index\n")
            for pos, idx in enumerate(ord_final):
                f.write(f"{pos}\t{idx}\n")

        np.save(root + "_kept_idx.npy", ord_final)
        report = {
            "input": cfg.input,
            "output": output_path,
            "feature": feat_info,
            "metric": metric,
            "resize_w": cfg.resize_w,
            "fps_in": float(in_fps),
            "fps_out": float(out_fps),
            "n_total": int(len(frames)),
            "n_lcc": int(len(lcc_nodes)),
            "n_final": int(len(ord_final)),
            "knn": int(cfg.knn),
            "sigma": float(sigma),
            "apply_lof": int(cfg.apply_lof),
            "lof_contam": float(cfg.lof_contam),
            "dedup_eps": float(cfg.dedup_eps),
            "dedup_min_keep_frac": float(cfg.dedup_min_keep_frac),
            "cost_initial": float(cost0),
            "cost_refined": float(cost1),
            "orientation": chosen,
            "max_2opt_iters": int(cfg.max_2opt_iters),
            "record_every": int(cfg.record_every),
            "auto_k_diag": diag if diag else {},
            "runtime_seconds": float(time.time() - t0),
        }
        report_path = root + "_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        info(f"Saved report: {report_path}")

    info(f"Done in {time.time() - t0:.2f}s")
    return 0
