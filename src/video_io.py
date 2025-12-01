from typing import List, Tuple
import cv2
import numpy as np
from tqdm import tqdm

from .utils import info, ensure_dir

def load_video(path: str, max_frames: int = 0, frame_stride: int = 1) -> Tuple[List[np.ndarray], float]:
    """
    Load frames and an approximate frame rate from a video file.
    
    Steps
    -----
    1. Open the video file with OpenCV's :class:`VideoCapture`.
    2. Optionally compute or read the video FPS metadata.
    3. Iterate over frames, keeping every ``frame_stride``-th frame until EOF or ``max_frames`` is reached.
    4. Collect all kept frames into a list and close the video handle.
    
    Parameters
    ----------
    path : str
        Path to the input video file.
    max_frames : int, optional
        Maximum number of frames to read (``0`` means read all), by default 0.
    frame_stride : int, optional
        Keep one frame every ``frame_stride`` frames (for downsampling), by default 1.
    
    Returns
    -------
    List[np.ndarray]
        List of BGR frames loaded from the video.
    float
        Estimated frames-per-second of the input stream.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0.5:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    frames = []
    idx = 0
    loaded = 0
    pbar = tqdm(total=total if total > 0 else None, desc="Reading frames", unit="f")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx % frame_stride) == 0:
            frames.append(frame)
            loaded += 1
            if max_frames and loaded >= max_frames:
                break
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    info(f"Loaded {len(frames)} frames @ ~{fps:.3f} fps (stride={frame_stride})")
    return frames, float(fps)

def save_video(frames: List[np.ndarray], path: str, fps: float) -> None:
    """
    Write a sequence of frames to a video file in MP4 format.
    
    Steps
    -----
    1. Infer frame width and height from the first frame in the list.
    2. Create an OpenCV :class:`VideoWriter` with an ``mp4v`` codec and the given FPS.
    3. Iterate over frames and write each one to the output stream.
    4. Release the writer and print a summary message.
    
    Parameters
    ----------
    frames : List[np.ndarray]
        Sequence of BGR frames to encode.
    path : str
        Destination video path (directories are created if needed).
    fps : float
        Frame rate to use for the output video.
    
    Returns
    -------
    None
        The function writes a video file as a side effect.
    """
    if not frames:
        raise RuntimeError("No frames to write.")
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    ensure_dir(path)
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for f in tqdm(frames, desc=f"Writing {path}", unit="f"):
        out.write(f)
    out.release()
    info(f"Wrote: {path}")
