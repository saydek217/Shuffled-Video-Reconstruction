from typing import List, Tuple

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import kneighbors_graph
from sklearn.manifold import SpectralEmbedding

def spectral_order_metric_aware(feats: np.ndarray, n_neighbors: int = 12,
                                metric: str = "cosine") -> np.ndarray:
    """
    Compute an approximate frame ordering using spectral embedding and a custom metric.
    
    Steps
    -----
    1. Build a k-nearest-neighbor graph on the feature vectors using the given distance metric.
    2. Use :class:`SpectralEmbedding` to embed nodes onto a 1D manifold that respects the graph structure.
    3. Sort frames by their 1D spectral coordinate to obtain a coarse temporal order.
    4. Return the resulting index permutation.
    
    Parameters
    ----------
    feats : np.ndarray
        2D feature array of shape ``(N, D)``.
    n_neighbors : int, optional
        Number of neighbors for the underlying kNN graph, by default 12.
    metric : str, optional
        Distance metric used when building the graph, by default ``"cosine"``.
    
    Returns
    -------
    np.ndarray
        1D array of length ``N`` giving the spectral-based frame ordering.
    """
    n = len(feats)
    n_neighbors = min(max(2, n_neighbors), max(2, n - 1))
    if n <= 2:
        return np.arange(n)
    A = kneighbors_graph(feats, n_neighbors=n_neighbors,
                         metric=metric, mode="distance")
    data = A.data
    pos = data[data > 0]
    med = np.median(pos) if pos.size else 1.0
    sigma = float(med) if np.isfinite(med) and med > 1e-12 else 1.0
    A.data = np.exp(-(A.data ** 2) / (sigma ** 2))
    W = 0.5 * (A + A.T)
    emb = SpectralEmbedding(n_components=1, affinity="precomputed", random_state=42)
    z = emb.fit_transform(W).ravel()
    return np.argsort(z)

def path_cost(order: np.ndarray, feats: np.ndarray, metric: str = "cosine") -> float:
    """
    Compute the cumulative distance along a path through feature space.
    
    Steps
    -----
    1. Interpret the given order as a sequence of indices into the feature matrix.
    2. For each consecutive pair of frames, compute their distance with the chosen metric.
    3. Sum all pairwise distances to obtain the total path cost.
    
    Parameters
    ----------
    order : np.ndarray
        1D array of frame indices describing a path.
    feats : np.ndarray
        2D feature array of shape ``(N, D)``.
    metric : str, optional
        Distance metric used to compare feature vectors, by default ``"cosine"``.
    
    Returns
    -------
    float
        Total distance along the path defined by ``order``.
    """
    if len(order) < 2:
        return 0.0
    X = feats[order]
    d = cdist(X[:-1], X[1:], metric=metric)
    return float(np.sum(np.diag(d)))

def two_opt(order: np.ndarray, feats: np.ndarray, max_iters: int = 20000,
            metric: str = "cosine", record_every: int = 0,
            seed: int = 0) -> Tuple[np.ndarray, List[float]]:
    """
    Refine a frame order using the 2-opt heuristic to reduce path cost.
    
    Steps
    -----
    1. Start from an initial permutation of frame indices.
    2. Repeatedly propose segment reversals between two positions in the order.
    3. Accept a reversal if it reduces the overall path cost under the chosen metric.
    4. Optionally record intermediate costs for diagnostics after a fixed number of iterations.
    
    Parameters
    ----------
    order : np.ndarray
        Initial 1D array of frame indices.
    feats : np.ndarray
        2D feature array of shape ``(N, D)``.
    max_iters : int, optional
        Maximum number of 2-opt iterations to perform, by default 30000.
    metric : str, optional
        Distance metric used for path cost, by default ``"cosine"``.
    record_every : int, optional
        Interval in iterations at which to record the path cost (0 disables recording), by default 0.
    seed : int, optional
        Random seed controlling the order in which candidate swaps are sampled, by default 0.
    
    Returns
    -------
    np.ndarray
        Refined frame order as a 1D array of indices.
    List[float]
        Optional history of path costs recorded during optimization.
    """
    n = len(order)
    if n < 4 or max_iters <= 0:
        return order, []
    rng = np.random.default_rng(seed)
    hist: List[float] = []
    for it in range(max_iters):
        i = int(rng.integers(0, n - 3))
        j = int(rng.integers(i + 2, min(n - 1, i + 200)))
        a, b = order[i], order[i + 1]
        c, d_ = order[j], (order[j + 1] if (j + 1) < n else order[j])
        dab = cdist([feats[a]], [feats[b]], metric=metric)[0, 0]
        dcd = cdist([feats[c]], [feats[d_]], metric=metric)[0, 0]
        dac = cdist([feats[a]], [feats[c]], metric=metric)[0, 0]
        dbd = cdist([feats[b]], [feats[d_]], metric=metric)[0, 0]
        if (dac + dbd) < (dab + dcd) - 1e-12:
            order[i + 1:j + 1] = order[i + 1:j + 1][::-1]
        if record_every and (it % record_every == 0):
            hist.append(path_cost(order, feats, metric))
    return order, hist

def mean_abs_pixel_diff(frames: List[np.ndarray], order: np.ndarray, resize_w: int = 256) -> float:
    """
    Measure smoothness of an ordering by averaging per-pixel differences between consecutive frames.
    
    Steps
    -----
    1. Optionally resize frames to a fixed width for faster computation.
    2. Traverse frames in the given order and compute absolute pixel differences between neighbors.
    3. Average the per-frame difference over all consecutive pairs.
    4. Return the mean absolute difference as a scalar diagnostic.
    
    Parameters
    ----------
    frames : List[np.ndarray]
        List of original BGR frames.
    order : np.ndarray
        1D array of frame indices describing the current order.
    resize_w : int, optional
        Target width for temporary resizing (0 disables resizing), by default 256.
    
    Returns
    -------
    float
        Mean absolute pixel difference between consecutive frames in the given order.
    """
    s = 0.0
    c = 0
    prev = None
    for idx in order:
        img = frames[idx]
        if resize_w and img.shape[1] > resize_w:
            h, w = img.shape[:2]
            rh = int(h * (resize_w / w))
            img = cv2.resize(img, (resize_w, rh), interpolation=cv2.INTER_AREA)
        if prev is not None:
            s += float(np.mean(np.abs(img.astype(np.int16) - prev.astype(np.int16))))
            c += 1
        prev = img
    return s / max(1, c)
