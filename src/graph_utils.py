from typing import List, Tuple, Dict

import math
import numpy as np
import networkx as nx
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.cluster import DBSCAN

from .utils import warn
from .ordering import spectral_order_metric_aware, path_cost

def build_mutual_knn_graph(feats: np.ndarray, k: int = 12,
                           metric: str = "cosine") -> Tuple[nx.Graph, float]:
    """
    Build a mutual k-nearest-neighbor graph from a set of feature vectors.
    
    Steps
    -----
    1. Fit a nearest-neighbor model on the feature matrix using the specified metric.
    2. For each point, find its ``k`` closest neighbors and the associated distances.
    3. Estimate a kernel width ``sigma`` from the neighbor distances.
    4. Add an undirected edge between nodes ``i`` and ``j`` if each appears in the other's kNN list.
    5. Assign edge weights using a Gaussian kernel of the pairwise distance.
    
    Parameters
    ----------
    feats : np.ndarray
        2D array of shape ``(N, D)`` containing feature vectors for all frames.
    k : int, optional
        Number of nearest neighbors to connect, by default 12.
    metric : str, optional
        Distance metric to use for kNN search (e.g. ``"cosine"`` or ``"euclidean"``), by default ``"cosine"``.
    
    Returns
    -------
    nx.Graph
        Undirected graph whose nodes correspond to frames and edges link mutual kNN pairs.
    float
        Estimated kernel width ``sigma`` used to convert distances into edge weights.
    """
    n = len(feats)
    if n < 2:
        G = nx.Graph()
        G.add_nodes_from(range(n))
        return G, 1.0
    k = min(k, n - 1)
    k = max(2, k)
    nbrs = NearestNeighbors(n_neighbors=k, metric=metric, n_jobs=-1)
    nbrs.fit(feats)
    dists, idxs = nbrs.kneighbors(feats, return_distance=True)

    sigma_vals = dists[:, 1:].ravel()
    med = np.median(sigma_vals) if sigma_vals.size else 1.0
    sigma = float(med) if np.isfinite(med) and med > 1e-12 else 1.0

    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        neigh = idxs[i, 1:]  # skip self
        ndist = dists[i, 1:]
        for j, dij in zip(neigh, ndist):
            if i in idxs[j]:
                w = math.exp(-(float(dij) ** 2) / (sigma ** 2))
                if G.has_edge(i, j):
                    if w > G[i][j]["weight"]:
                        G[i][j]["weight"] = w
                else:
                    G.add_edge(i, j, weight=w)
    return G, sigma

def largest_component_nodes(G: nx.Graph) -> List[int]:
    """
    Return the node indices of the largest connected component in a graph.
    
    Steps
    -----
    1. Enumerate all connected components in the graph.
    2. Select the component with the largest number of nodes.
    3. Sort its node indices and return them as a list.
    
    Parameters
    ----------
    G : nx.Graph
        Input graph whose connected components will be inspected.
    
    Returns
    -------
    List[int]
        Sorted list of node indices belonging to the largest connected component (empty if the graph is empty).
    """
    if G.number_of_nodes() == 0:
        return []
    comps = list(nx.connected_components(G))
    comps.sort(key=len, reverse=True)
    return list(sorted(comps[0])) if comps else []

def apply_lof_mask(feats: np.ndarray, n_neighbors: int = 20,
                   contamination: float = 0.05,
                   metric: str = "cosine") -> np.ndarray:
    """
    Apply Local Outlier Factor (LOF) to identify inlier feature vectors.
    
    Steps
    -----
    1. Fit a :class:`LocalOutlierFactor` model on the feature matrix with the given parameters.
    2. Predict inlier vs outlier labels for each sample.
    3. Build a boolean mask that is ``True`` where samples are considered inliers.
    4. Return the mask for use in downstream frame filtering.
    
    Parameters
    ----------
    feats : np.ndarray
        2D array of shape ``(N, D)`` with feature vectors for all candidate frames.
    n_neighbors : int, optional
        Number of neighbors to use for LOF, by default 20.
    contamination : float, optional
        Estimated fraction of outliers in the data, by default 0.05.
    metric : str, optional
        Distance metric used inside LOF, by default ``"cosine"``.
    
    Returns
    -------
    np.ndarray
        Boolean array of length ``N`` where ``True`` marks frames to keep.
    """
    if len(feats) < 5:
        return np.ones(len(feats), dtype=bool)
    n_neighbors = min(n_neighbors, len(feats) - 1)
    lof = LocalOutlierFactor(n_neighbors=n_neighbors,
                             contamination=contamination,
                             metric=metric)
    pred = lof.fit_predict(feats)
    return (pred == 1)

def deduplicate_mask(feats: np.ndarray, eps: float = 0.03,
                     min_samples: int = 2,
                     metric: str = "cosine",
                     min_keep_frac: float = 0.6) -> np.ndarray:
    """
    Build a boolean mask that keeps a representative subset of near-duplicate frames.
    
    Steps
    -----
    1. Run DBSCAN on the feature matrix using the given distance metric and ``eps`` radius.
    2. For each non-noise cluster, select a single representative sample to keep.
    3. Keep all noise points as individual frames.
    4. Ensure that at least ``min_keep_frac`` of samples remain; otherwise fall back to keeping everything.
    
    Parameters
    ----------
    feats : np.ndarray
        2D array of shape ``(N, D)`` containing feature vectors for all frames.
    eps : float, optional
        Neighborhood radius for DBSCAN clustering, by default 0.03.
    min_samples : int, optional
        Minimum samples per cluster for DBSCAN, by default 2.
    metric : str, optional
        Distance metric used by DBSCAN, by default ``"cosine"``.
    min_keep_frac : float, optional
        Minimum allowed fraction of frames to retain after deduplication, by default 0.6.
    
    Returns
    -------
    np.ndarray
        Boolean mask of length ``N`` where ``True`` marks frames that are kept.
    """
    if eps <= 0.0 or len(feats) == 0:
        return np.ones(len(feats), dtype=bool)
    labels = DBSCAN(eps=eps, min_samples=min_samples,
                    metric=metric).fit(feats).labels_
    keep = np.zeros(len(feats), dtype=bool)
    if np.all(labels == -1):
        keep[:] = True
        return keep
    for lab in set(labels):
        idx = np.where(labels == lab)[0]
        if lab == -1:
            keep[idx] = True
        else:
            keep[idx[0]] = True
    if keep.sum() < max(5, int(min_keep_frac * len(feats))):
        warn(f"Dedup would drop too much ({keep.sum()}/{len(feats)}). Skipping dedup.")
        return np.ones(len(feats), dtype=bool)
    return keep

def auto_pick_k_mutual_knn(
    feats: np.ndarray,
    metric: str = "cosine",
    k_min: int = 6,
    k_max: int = 40,
    target_lcc_frac: float = 0.95,
    eps_cost: float = 0.02,
    progress: bool = True
) -> Tuple[int, Dict]:
    """
    Automatically select a suitable k for mutual kNN graph construction.
    
    Steps
    -----
    1. Build mutual kNN graphs for a grid of candidate ``k`` values.
    2. For each graph, compute the fraction of nodes in its largest connected component.
    3. For each candidate, estimate the spectral ordering cost on that component.
    4. Choose the k that balances a large connected component with a low cost, according to a simple objective.
    5. Return both the chosen k and diagnostic data for plotting.
    
    Parameters
    ----------
    feats : np.ndarray
        2D feature array of shape ``(N, D)``.
    k_min : int
        Minimum k value to consider.
    k_max : int
        Maximum k value to consider.
    metric : str, optional
        Distance metric used in kNN, by default ``"cosine"``.
    auto_k_target_lcc : float, optional
        Target fraction of nodes that should belong to the largest component, by default 0.65.
    auto_k_eps_cost : float, optional
        Small regularization weight controlling the trade-off between LCC size and cost, by default 0.002.
    progress : bool, optional
        If ``True``, display a progress bar while scanning candidate ks, by default True.
    
    Returns
    -------
    int
        Chosen k value for building the mutual kNN graph.
    Dict[str, object]
        Diagnostic dictionary containing tested ks, LCC fractions, and path costs.
    """
    n = len(feats)
    if n <= 3:
        return max(1, n - 1), {
            "reason": "tiny_n",
            "grid": [],
            "lcc_fracs": [],
            "costs": []
        }

    k_max = int(min(k_max, n - 1))
    k_min = int(max(2, min(k_min, k_max)))
    grid = sorted(set([k_min, k_min + 2, 8, 10, 12, 14, 16, 20, 24, 28, 32, k_max]))
    grid = [k for k in grid if 2 <= k <= k_max]

    costs = []
    lcc_fracs = []
    ks = []
    for k in tqdm(grid, desc="Auto-picking k", disable=(not progress)):
        G, _ = build_mutual_knn_graph(feats, k=k, metric=metric)
        lcc = largest_component_nodes(G)
        lcc_frac = len(lcc) / n if n else 0.0
        feats_lcc = feats[lcc]
        order_local = spectral_order_metric_aware(
            feats_lcc,
            n_neighbors=min(k, max(2, len(lcc) - 1)),
            metric=metric,
        )
        order = np.array(lcc, dtype=int)[order_local]
        c = path_cost(order, feats, metric=metric)
        ks.append(k)
        lcc_fracs.append(lcc_frac)
        costs.append(c)

    best_cost = float(np.min(costs)) if costs else float("inf")
    feasible = [i for i, (k, lf, c)
                in enumerate(zip(ks, lcc_fracs, costs))
                if lf >= target_lcc_frac and c <= best_cost * (1.0 + eps_cost)]
    if feasible:
        chosen_i = feasible[0]
    else:
        max_lcc = max(lcc_fracs) if lcc_fracs else 0.0
        cand = [i for i, lf in enumerate(lcc_fracs) if lf == max_lcc]
        chosen_i = min(cand, key=lambda i: costs[i]) if cand else 0

    return ks[chosen_i], {
        "grid": ks,
        "lcc_fracs": lcc_fracs,
        "costs": costs,
        "picked_k": ks[chosen_i],
        "picked_lcc_frac": lcc_fracs[chosen_i],
        "picked_cost": costs[chosen_i],
        "best_cost": best_cost,
    }
