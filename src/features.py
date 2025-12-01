from typing import List, Tuple
import math

import cv2
import numpy as np
from tqdm import tqdm

from .utils import warn

TORCH_OK = False
try:
    import torch
    from torchvision import models, transforms
    TORCH_OK = True
except Exception:
    TORCH_OK = False

# -------------------------
# Basic feature extractors
# -------------------------
def hsv_histogram(img_bgr: np.ndarray, bins: int = 8) -> np.ndarray:
    """
    Compute a normalized 3D HSV color histogram for an image.
    
    Steps
    -----
    1. Convert the input image from BGR to HSV color space.
    2. Accumulate a 3D histogram over the H, S, and V channels with the given number of bins.
    3. Normalize the histogram so that it sums to one and flatten it into a 1D vector.
    
    Parameters
    ----------
    img_bgr : np.ndarray
        Input image in BGR color format.
    bins : int, optional
        Number of histogram bins per channel, by default 8.
    
    Returns
    -------
    np.ndarray
        Flattened HSV histogram of shape ``(bins * bins * bins,)`` as ``float32``.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None,
                        [bins, bins, bins],
                        [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, None).flatten().astype(np.float32)
    return hist

def dct_lowfreq_gray(img_bgr: np.ndarray, side: int = 64, keep: int = 8) -> np.ndarray:
    """
    Extract low-frequency DCT coefficients from a grayscale version of the image.
    
    Steps
    -----
    1. Convert the BGR image to grayscale.
    2. Resize the grayscale image to a fixed square size.
    3. Apply a 2D Discrete Cosine Transform (DCT).
    4. Keep only the top-left ``keep x keep`` block, which corresponds to low-frequency components.
    5. Flatten the block into a 1D feature vector.
    
    Parameters
    ----------
    img_bgr : np.ndarray
        Input image in BGR format.
    side : int, optional
        Target side length for resizing before the DCT, by default 64.
    keep : int, optional
        Number of low-frequency coefficients to keep along each axis, by default 8.
    
    Returns
    -------
    np.ndarray
        Flattened array of low-frequency DCT coefficients of shape ``(keep * keep,)``.
    """
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    dct = cv2.dct(g)
    return dct[:keep, :keep].flatten().astype(np.float32)

def gradmag_hist(img_bgr: np.ndarray, bins: int = 16) -> np.ndarray:
    """
    Compute a histogram of gradient magnitudes for an image.
    
    Steps
    -----
    1. Convert the BGR image to grayscale.
    2. Compute horizontal and vertical image gradients using Sobel filters.
    3. Combine them into a gradient magnitude image.
    4. Build a histogram of magnitudes with the requested number of bins.
    5. Normalize the histogram and return it as a 1D vector.
    
    Parameters
    ----------
    img_bgr : np.ndarray
        Input image in BGR format.
    bins : int, optional
        Number of bins for the gradient magnitude histogram, by default 16.
    
    Returns
    -------
    np.ndarray
        Normalized gradient-magnitude histogram as a 1D ``float32`` array.
    """
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    vmax = float(np.max(mag)) if np.max(mag) > 0 else 1.0
    hist = cv2.calcHist([mag], [0], None, [bins], [0, vmax])
    hist = cv2.normalize(hist, None).flatten().astype(np.float32)
    return hist

def phash_feature(img_bgr: np.ndarray, side: int = 32, keep: int = 8) -> np.ndarray:
    """
    Compute a perceptual hash (pHash) bit vector for an image frame.
    
    Steps
    -----
    1. Convert the input BGR image to grayscale.
    2. Resize the grayscale image to a small square (e.g. 32x32 pixels).
    3. Apply a 2D DCT and extract the top-left low-frequency block.
    4. Compute the median value of the block coefficients.
    5. Set a bit to 1 where the coefficient is above the median, and 0 otherwise.
    
    Parameters
    ----------
    img_bgr : np.ndarray
        Input frame in BGR color format.
    side : int, optional
        Side length for the resized square image, by default 32.
    keep : int, optional
        Number of low-frequency coefficients per axis to keep, by default 8.
    
    Returns
    -------
    np.ndarray
        1D ``float32`` array of 0/1 values representing the 64-bit pHash descriptor.
    """
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    dct = cv2.dct(g)
    block = dct[:keep, :keep].flatten()
    med = np.median(block)
    bits = (block > med).astype(np.float32)  # 0/1 float for Hamming-like distances
    return bits

def classical_feature(img: np.ndarray, name: str = "hsv_dct_grad") -> np.ndarray:
    """
    Compute a hand-crafted feature vector (HSV+DCT+gradient or pHash) for one image.
    
    Steps
    -----
    1. If the feature name is ``"hsv_dct_grad"``, compute HSV histogram, low-frequency DCT, and gradient histogram and concatenate them.
    2. Normalize the concatenated descriptor to unit L2 norm.
    3. If the feature name is ``"phash"``, compute and return the pHash feature instead.
    4. Raise an error if the requested classical feature name is not supported.
    
    Parameters
    ----------
    img : np.ndarray
        Input image in BGR color format.
    name : str, optional
        Type of classical feature to compute (``"hsv_dct_grad"`` or ``"phash"``), by default ``"hsv_dct_grad"``.
    
    Returns
    -------
    np.ndarray
        1D feature vector describing the image content.
    """
    if name == "hsv_dct_grad":
        h1 = hsv_histogram(img, bins=8)
        h2 = dct_lowfreq_gray(img, side=64, keep=8)
        h3 = gradmag_hist(img, bins=16)
        v = np.concatenate([h1, h2, h3], axis=0).astype(np.float32)
        n = np.linalg.norm(v) + 1e-12
        return v / n
    elif name == "phash":
        return phash_feature(img)
    else:
        raise ValueError(f"Unknown classical feature: {name}")

# -------------------------
# Deep features (optional)
# -------------------------
def build_torch_model(name: str, device: str = "cpu"):
    """
    Create a pretrained PyTorch backbone and a feature-extraction wrapper.
    
    Steps
    -----
    1. Check that PyTorch and torchvision are available; fall back to classical features if not.
    2. Depending on ``name``, load a pretrained model such as ResNet-18 or MobileNetV3.
    3. Strip the final classification layer to expose intermediate feature embeddings.
    4. Define a small helper function that runs a forward pass and returns normalized feature vectors.
    
    Parameters
    ----------
    name : str
        Identifier of the deep model to use (e.g. ``"resnet18"`` or ``"mobilenetv3"``).
    device : str, optional
        Device on which to place the model (``"cpu"`` or ``"cuda"``), by default ``"cpu"``.
    
    Returns
    -------
    Callable | None
        A torchvision transform pipeline for preprocessing images, or ``None`` on failure.
    Callable | None
        A callable that takes a batch tensor and returns a 2D NumPy array of features, or ``None`` on failure.
    """
    if not TORCH_OK:
        warn("PyTorch/torchvision not available — falling back to classical features.")
        return None, None
    try:
        if name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT
            net = models.resnet18(weights=weights)
            backbone = torch.nn.Sequential(*list(net.children())[:-1])  # Bx512x1x1

            def fe(bt):
                with torch.no_grad():
                    x = backbone(bt)
                    x = torch.flatten(x, 1)
                    x = torch.nn.functional.normalize(x, dim=1)
                    return x.cpu().numpy().astype(np.float32)

        elif name == "mobilenetv3":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            net = models.mobilenet_v3_small(weights=weights)
            features = net.features
            gap = torch.nn.AdaptiveAvgPool2d((1, 1))

            def fe(bt):
                with torch.no_grad():
                    x = features(bt)
                    x = gap(x)
                    x = torch.flatten(x, 1)
                    x = torch.nn.functional.normalize(x, dim=1)
                    return x.cpu().numpy().astype(np.float32)
        else:
            warn(f"Unknown deep model '{name}'")
            return None, None
    except Exception as e:
        warn(f"Could not load pretrained weights: {e}")
        return None, None

    net.eval().to(device)
    tfm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return tfm, fe

def compute_features(frames: List[np.ndarray], feature: str = "hsv_dct_grad",
                     resize_w: int = 640, device: str = "cpu",
                     batch: int = 32) -> Tuple[np.ndarray, str, str]:
    """
    Compute per-frame feature vectors for a sequence of video frames.
    
    Steps
    -----
    1. Optionally downscale frames to a fixed width to reduce computation.
    2. If a deep model is requested, build it with :func:`build_torch_model` and extract features in batches.
    3. If deep features are unavailable, fall back to classical descriptors (HSV+DCT+grad or pHash).
    4. Stack all frame descriptors into a 2D NumPy array and choose an appropriate distance metric.
    
    Parameters
    ----------
    frames : List[np.ndarray]
        List of BGR frames from the input video.
    feature : str, optional
        Name of the feature type (``"hsv_dct_grad"``, ``"phash"``, ``"resnet18"``, ``"mobilenetv3"``), by default ``"hsv_dct_grad"``.
    resize_w : int, optional
        Target width for resizing each frame before feature extraction (0 disables resizing), by default 640.
    device : str, optional
        Device string for deep models (``"cpu"`` or ``"cuda"``), by default ``"cpu"``.
    batch : int, optional
        Batch size used when computing deep features, by default 32.
    
    Returns
    -------
    np.ndarray
        2D array of shape ``(N, D)`` containing one feature vector per frame.
    str
        Name of the distance metric to use with these features (e.g. ``"cosine"`` or ``"hamming"``).
    str
        Short descriptor string describing the feature configuration (e.g. ``"deep/resnet18"`` or ``"hsv_dct_grad"``).
    """
    # Optional downscale
    if resize_w and resize_w > 0:
        tmp = []
        for f in frames:
            if f.shape[1] > resize_w:
                h, w = f.shape[:2]
                rh = int(h * (resize_w / w))
                tmp.append(cv2.resize(f, (resize_w, rh), interpolation=cv2.INTER_AREA))
            else:
                tmp.append(f)
        frames = tmp

    # Deep features
    if feature in ("resnet18", "mobilenetv3"):
        tfm, fe = build_torch_model(feature, device=device)
        if tfm is None:
            feature = "hsv_dct_grad"
        else:
            allv = []
            cur = []
            for img in tqdm(frames, desc=f"Deep features [{feature}]", unit="f"):
                cur.append(tfm(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                if len(cur) == batch:
                    allv.append(fe(torch.stack(cur).to(device)))
                    cur = []
            if cur:
                allv.append(fe(torch.stack(cur).to(device)))
            feats = np.vstack(allv).astype(np.float32)
            return feats, "cosine", f"deep/{feature}"

    # Classical features
    if feature == "phash":
        feats = np.vstack([classical_feature(im, "phash")
                           for im in tqdm(frames, desc="pHash", unit="f")])
        return feats, "hamming", "phash"

    feats = np.vstack([classical_feature(im, "hsv_dct_grad")
                       for im in tqdm(frames, desc="Features", unit="f")])
    return feats, "cosine", "hsv_dct_grad"
