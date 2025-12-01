from typing import List, Dict

import math
import numpy as np
import networkx as nx

import cv2

from sklearn.decomposition import PCA

from .utils import info, warn, ensure_dir

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_OK = True
except Exception:
    MATPLOTLIB_OK = False

def save_contact_sheet(frames: List[np.ndarray], order: np.ndarray,
                       path: str, cols: int = 12, scale: float = 0.35) -> None:
    """
    Save a simple contact-sheet visualization showing selected frames in a grid.
    
    Steps
    -----
    1. Select a subset of frames or indices to display.
    2. Arrange them into a grid layout with a fixed number of columns.
    3. Resize each frame to a common thumbnail size and paste it into the grid image.
    4. Write the resulting contact sheet to disk as an image file.
    
    Parameters
    ----------
    frames : List[np.ndarray]
        List of BGR frames from the video.
    indices : List[int]
        Frame indices to include in the contact sheet.
    out_png : str
        Output file path for the contact sheet image.
    
    Returns
    -------
    None
        The function saves an image to disk as a side effect.
    """
    if len(order) == 0 or len(frames) == 0:
        return
    ensure_dir(path)
    H, W = frames[0].shape[:2]
    th, tw = int(H * scale), int(W * scale)
    rows = int(math.ceil(len(order) / cols))
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for k, idx in enumerate(order):
        r, c = divmod(k, cols)
        img = cv2.resize(frames[idx], (tw, th), interpolation=cv2.INTER_AREA)
        canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = img
    cv2.imwrite(path, canvas)
    info(f"Saved contactsheet: {path}")

def plot_list(values: List[float], xlabel: str, ylabel: str,
              title: str, out_png: str) -> None:
    """
    Plot a sequence of numeric values and save the figure to disk.
    
    Steps
    -----
    1. Prepare a Matplotlib figure and axis (if available).
    2. Draw the provided values as a line plot vs. index.
    3. Label the axes and set a title using the provided strings.
    4. Save the plot to the given PNG path and close the figure.
    
    Parameters
    ----------
    values : List[float]
        Sequence of scalar values to plot.
    xlabel : str
        Label for the x-axis.
    ylabel : str
        Label for the y-axis.
    title : str
        Plot title.
    out_png : str
        Path to the output PNG file.
    
    Returns
    -------
    None
        The function only produces a plot on disk.
    """
    if not MATPLOTLIB_OK or not values:
        return
    ensure_dir(out_png)
    plt.figure()
    plt.plot(values)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    info(f"Saved plot: {out_png}")

def plot_hist(values: np.ndarray, xlabel: str, ylabel: str,
              title: str, out_png: str, bins: int = 30) -> None:
    """
    Plot a histogram of numeric values and save it to disk.
    
    Steps
    -----
    1. Prepare a Matplotlib figure (if available).
    2. Compute and render a histogram of the given values with a chosen number of bins.
    3. Set axis labels and the plot title.
    4. Save the figure as a PNG image and close it.
    
    Parameters
    ----------
    values : np.ndarray
        1D array of numeric samples to summarize.
    xlabel : str
        Label for the x-axis.
    ylabel : str
        Label for the y-axis.
    title : str
        Plot title.
    out_png : str
        Path where the histogram image will be written.
    bins : int, optional
        Number of histogram bins, by default 30.
    
    Returns
    -------
    None
        The function saves a histogram figure as a side effect.
    """
    if not MATPLOTLIB_OK or values is None or len(values) == 0:
        return
    ensure_dir(out_png)
    plt.figure()
    plt.hist(values, bins=bins)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    info(f"Saved plot: {out_png}")

def plot_degree_hist(G: nx.Graph, out_png: str) -> None:
    """
    Plot and save the degree distribution histogram of a graph.
    
    Steps
    -----
    1. Compute the degree of each node in the graph.
    2. Choose a reasonable number of bins based on graph size.
    3. Use :func:`plot_hist` to render and save the degree histogram.
    
    Parameters
    ----------
    G : nx.Graph
        Graph whose node degrees will be analyzed.
    out_png : str
        Path to the output PNG file.
    
    Returns
    -------
    None
        The function only saves a plot to disk.
    """
    if not MATPLOTLIB_OK:
        return
    degs = [d for _, d in G.degree()]
    bins = min(30, max(5, int(math.sqrt(max(1, len(degs))))))
    plot_hist(np.array(degs),
              xlabel="kNN degree",
              ylabel="Count",
              title="Graph degree histogram",
              out_png=out_png,
              bins=bins)

def plot_consecutive_dist_hist(feats: np.ndarray, order: np.ndarray,
                               metric: str, out_png: str) -> None:
    """
    Plot a histogram of distances between consecutive frames in an order.
    
    Steps
    -----
    1. Compute pairwise distances between consecutive frames according to the given metric.
    2. Extract the diagonal of the distance matrix to obtain one value per pair.
    3. Use :func:`plot_hist` to visualize the distribution of these distances.
    4. Save the resulting histogram to disk.
    
    Parameters
    ----------
    feats : np.ndarray
        2D feature array of shape ``(N, D)``.
    order : np.ndarray
        1D array describing the frame order.
    metric : str
        Distance metric used for computing consecutive distances.
    out_png : str
        Destination path for the histogram image.
    
    Returns
    -------
    None
        The function saves a histogram plot as a side effect.
    """
    if not MATPLOTLIB_OK or len(order) < 2:
        return
    from scipy.spatial.distance import cdist
    d = cdist(feats[order[:-1]], feats[order[1:]], metric=metric)
    vals = np.diag(d)
    plot_hist(vals,
              xlabel="Consecutive distance",
              ylabel="Count",
              title="Consecutive distances along path",
              out_png=out_png,
              bins=30)

def plot_lcc_cost_vs_k(diag: Dict, out_prefix: str) -> None:
    """
    Plot the largest-component fraction and cost curve as a function of k.
    
    Steps
    -----
    1. Read diagnostic arrays (tested ks, LCC fractions, costs) from the given dictionary.
    2. Create a Matplotlib figure with two y-axes for LCC fraction and path cost.
    3. Plot both curves against k, highlighting the chosen operating point if available.
    4. Save the plot as a PNG file and close the figure.
    
    Parameters
    ----------
    diag : Dict[str, object]
        Diagnostic information returned by :func:`auto_pick_k_mutual_knn`.
    out_prefix : str
        Prefix for the output PNG file name.
    
    Returns
    -------
    None
        The function writes a diagnostic plot to disk.
    """
    if not MATPLOTLIB_OK or not diag or not diag.get("grid"):
        return
    ks = diag["grid"]
    lcc = diag["lcc_fracs"]
    costs = diag["costs"]
    # LCC vs k
    plt.figure()
    plt.plot(ks, lcc, marker="o")
    plt.xlabel("k")
    plt.ylabel("LCC fraction")
    plt.title("LCC fraction vs k")
    plt.tight_layout()
    plt.savefig(out_prefix + "_lcc_vs_k.png", dpi=150)
    plt.close()
    info(f"Saved plot: {out_prefix}_lcc_vs_k.png")
    # Cost vs k
    plt.figure()
    plt.plot(ks, costs, marker="o")
    plt.xlabel("k")
    plt.ylabel("Path cost")
    plt.title("Path cost vs k")
    plt.tight_layout()
    plt.savefig(out_prefix + "_cost_vs_k.png", dpi=150)
    plt.close()
    info(f"Saved plot: {out_prefix}_cost_vs_k.png")

def plot_pca_scatter(feats: np.ndarray, order: np.ndarray,
                     out_png: str) -> None:
    """
    Plot a 2D PCA projection of feature vectors and overlay a frame order.
    
    Steps
    -----
    1. Reduce the feature matrix to 2D using principal component analysis.
    2. Scatter-plot all feature points in the PCA plane.
    3. Overlay the frames in the given order using a color gradient or sequence index.
    4. Save the resulting scatter plot to disk as a PNG.
    
    Parameters
    ----------
    feats : np.ndarray
        2D feature array of shape ``(N, D)``.
    order : np.ndarray
        1D array describing the frame order to overlay.
    out_png : str
        Path where the PCA scatter image should be saved.
    
    Returns
    -------
    None
        The function outputs a visualization file only.
    """
    if not MATPLOTLIB_OK or len(feats) < 3:
        return
    try:
        pca = PCA(n_components=2, random_state=42)
        X2 = pca.fit_transform(feats)
    except Exception as e:
        warn(f"PCA scatter skipped: {e}")
        return
    ensure_dir(out_png)
    plt.figure()
    plt.scatter(X2[:, 0], X2[:, 1], s=10, alpha=0.3)
    ord_flat = np.asarray(order, dtype=int)
    ord_flat = ord_flat[(ord_flat >= 0) & (ord_flat < len(feats))]
    if ord_flat.size > 0:
        plt.scatter(X2[ord_flat, 0], X2[ord_flat, 1],
                    s=18, c=np.arange(len(ord_flat)))
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("PCA scatter (order overlay)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    info(f"Saved plot: {out_png}")
