"""
loaders/loader_video.py  —  workItem 2
======================================
Loader for video data as 3-D grayscale tensors.

Supports three input modes:
  1. A directory of image frames (.png, .jpg, .bmp)
  2. A video file (.mp4, .avi) — requires OpenCV
  3. Synthetic generation for testing when no data is available

The tensor is returned as (height, width, n_frames) float64 in [0, 1].

Usage
-----
  tensor = load_video("data/video_frames/", n_frames=50, resize=(144, 176))
  # tensor.shape == (144, 176, 50), dtype float64, values in [0, 1]
"""

import os
import glob
import numpy as np


def load_video(
    source_path: str,
    n_frames: int = 50,
    resize: tuple = (144, 176)
) -> np.ndarray:
    """
    Load video as a grayscale tensor (height, width, n_frames) in [0, 1].

    Parameters
    ----------
    source_path : str   — path to frame directory, dataset folder, video file, or .mat file
    n_frames    : int   — number of frames to extract
    resize      : tuple — (height, width) for each frame

    Returns
    -------
    tensor : (height, width, n_frames) float64 ndarray in [0, 1]

    Raises
    ------
    FileNotFoundError — if source_path does not exist
    ValueError        — if no frames can be loaded
    ImportError       — if required libraries are missing
    """
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Video source not found: {source_path}")

    if os.path.isdir(source_path):
        # If this folder already contains frame images, use it directly.
        if _has_frame_images(source_path):
            return _load_from_frames(source_path, n_frames, resize)

        # Folder may be a dataset root (e.g., data/video, DAVIS 480p root).
        selected = _resolve_video_folder_source(source_path)
        if selected is None:
            raise ValueError(
                f"No usable video source found in folder '{source_path}'. "
                "Expected frames, a video file, or a .mat tensor."
            )
        print(f"  [loader_video] Using source: {selected}")

        if os.path.isdir(selected):
            return _load_from_frames(selected, n_frames, resize)

        ext = os.path.splitext(selected)[1].lower()
        if ext in ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'):
            return _load_from_video_file(selected, n_frames, resize)
        if ext in ('.mat',):
            return _load_from_mat(selected, n_frames, resize)
        raise ValueError(f"Unsupported selected source type: {selected}")
    else:
        ext = os.path.splitext(source_path)[1].lower()
        if ext in ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'):
            return _load_from_video_file(source_path, n_frames, resize)
        elif ext in ('.mat',):
            return _load_from_mat(source_path, n_frames, resize)
        else:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                "Use a directory of images, a video file, or a .mat file."
            )


def _load_from_frames(
    frame_dir: str, n_frames: int, resize: tuple
) -> np.ndarray:
    """Load sorted image frames from a directory."""
    try:
        from PIL import Image
    except ImportError:
        raise ImportError(
            "Pillow is required for loading image frames. "
            "Install with: pip install Pillow"
        )

    patterns = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff']
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(os.path.join(frame_dir, pat))))

    # Deduplicate and sort
    files = sorted(set(files))

    if len(files) == 0:
        raise ValueError(
            f"No image files found in '{frame_dir}'. "
            "Expected .png, .jpg, or .bmp files."
        )

    # Take up to n_frames, evenly spaced if more are available
    if len(files) > n_frames:
        indices = np.linspace(0, len(files) - 1, n_frames, dtype=int)
        files = [files[i] for i in indices]
    files = files[:n_frames]

    h, w = resize
    frames = []
    for fp in files:
        img = Image.open(fp).convert('L')               # grayscale
        img = img.resize((w, h), Image.LANCZOS)         # PIL: (width, height)
        arr = np.array(img, dtype=np.float64) / 255.0
        frames.append(arr)

    # Pad with last frame if fewer than requested
    while len(frames) < n_frames:
        frames.append(frames[-1].copy() if frames else np.zeros((h, w)))

    tensor = np.stack(frames, axis=2)
    return tensor


def _load_from_video_file(
    video_path: str, n_frames: int, resize: tuple
) -> np.ndarray:
    """Load frames from a video file using OpenCV."""
    try:
        import cv2
    except ImportError:
        raise ImportError(
            "OpenCV is required for loading video files. "
            "Install with: pip install opencv-python"
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 10000  # fallback for streams

    # Sample n_frames evenly from the video
    frame_indices = np.linspace(0, max(total_frames - 1, 0),
                                n_frames, dtype=int)

    h, w = resize
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        frames.append(gray.astype(np.float64) / 255.0)

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"No frames could be read from: {video_path}")

    # Pad if needed
    while len(frames) < n_frames:
        frames.append(frames[-1].copy())

    tensor = np.stack(frames, axis=2)
    return tensor


def _has_frame_images(folder: str) -> bool:
    """Return True if a folder contains image frames directly."""
    patterns = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff')
    for pat in patterns:
        if glob.glob(os.path.join(folder, pat)):
            return True
    return False


def _resolve_video_folder_source(folder: str) -> str:
    """
    Resolve a dataset folder into an actual loadable source.

    Preference order:
      1) CarphoneG.mat in this tree (matches reference experiments)
      2) Any .mat file
      3) A direct child folder with frame images (e.g., DAVIS 480p/bear)
      4) Any descendant folder with frame images
      5) Any video file in tree
    """
    # 1) & 2) Search files
    mat_files = []
    video_files = []
    for root, dirs, files in os.walk(folder):
        for name in files:
            full = os.path.join(root, name)
            ext = os.path.splitext(name)[1].lower()
            if ext == '.mat':
                mat_files.append(full)
            elif ext in ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'):
                video_files.append(full)

    for m in mat_files:
        if os.path.basename(m).lower() == 'carphoneg.mat':
            return m
    if mat_files:
        mat_files.sort()
        return mat_files[0]

    # 3) Child folder with frames
    try:
        children = [
            os.path.join(folder, n)
            for n in os.listdir(folder)
            if os.path.isdir(os.path.join(folder, n))
        ]
    except OSError:
        children = []

    children.sort()
    for child in children:
        if _has_frame_images(child):
            return child

    # 4) Any descendant folder with frames
    for root, dirs, _ in os.walk(folder):
        for d in sorted(dirs):
            cand = os.path.join(root, d)
            if _has_frame_images(cand):
                return cand

    # 5) Any video file
    if video_files:
        video_files.sort()
        return video_files[0]

    return None


def _load_from_mat(
    mat_path: str, n_frames: int, resize: tuple
) -> np.ndarray:
    """Load a 3-D tensor from a .mat file (e.g., CarphoneG.mat)."""
    import scipy.io as sio

    mat = sio.loadmat(mat_path)
    # Auto-detect the largest 3-D array
    candidates = {
        k: v for k, v in mat.items()
        if not k.startswith('__') and isinstance(v, np.ndarray) and v.ndim == 3
    }
    if not candidates:
        raise ValueError(
            f"No 3-D array found in {mat_path}. "
            f"Keys: {[k for k in mat if not k.startswith('__')]}"
        )

    key = max(candidates, key=lambda k: candidates[k].size)
    data = candidates[key].astype(np.float64)

    # Normalize to [0, 1]
    dmin, dmax = data.min(), data.max()
    if dmax - dmin > 0:
        data = (data - dmin) / (dmax - dmin)

    # Crop frames if needed
    if data.shape[2] > n_frames:
        indices = np.linspace(0, data.shape[2] - 1, n_frames, dtype=int)
        data = data[:, :, indices]

    # Resize spatial dimensions if needed
    h, w = resize
    if data.shape[0] != h or data.shape[1] != w:
        try:
            from PIL import Image
            resized_frames = []
            for k in range(data.shape[2]):
                img = Image.fromarray((data[:, :, k] * 255).astype(np.uint8), 'L')
                img = img.resize((w, h), Image.LANCZOS)
                resized_frames.append(np.array(img, dtype=np.float64) / 255.0)
            data = np.stack(resized_frames, axis=2)
        except ImportError:
            # Simple nearest-neighbor resize as fallback
            row_idx = np.linspace(0, data.shape[0] - 1, h, dtype=int)
            col_idx = np.linspace(0, data.shape[1] - 1, w, dtype=int)
            data = data[np.ix_(row_idx, col_idx)]

    return data


def generate_synthetic_video(
    n_frames: int = 50,
    resize: tuple = (144, 176),
    n_objects: int = 3,
    rank: int = 5,
    seed: int = 0
) -> np.ndarray:
    """
    Generate a synthetic video-like tensor for testing when no real data
    is available.

    Creates a low-rank tensor simulating a static background with slowly
    varying illumination and a few moving foreground objects.

    Parameters
    ----------
    n_frames  : int   — number of temporal frames
    resize    : tuple — (height, width) per frame
    n_objects : int   — number of moving blobs
    rank      : int   — approximate rank of the tensor
    seed      : int   — random seed

    Returns
    -------
    tensor : (height, width, n_frames) float64 in [0, 1]
    """
    rng = np.random.default_rng(seed)
    h, w = resize

    # --- Background: smooth static pattern with illumination drift ---
    T = np.zeros((h, w, n_frames))

    # Low-rank components (smooth spatial × smooth temporal)
    for r in range(rank):
        # Spatial: smooth Gaussian
        cx, cy = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
        sx, sy = rng.uniform(0.15, 0.5), rng.uniform(0.15, 0.5)
        xs = np.linspace(0, 1, h)
        ys = np.linspace(0, 1, w)
        Xs, Ys = np.meshgrid(ys, xs)
        spatial = np.exp(-((Xs - cx)**2 / (2 * sy**2) +
                           (Ys - cy)**2 / (2 * sx**2)))
        # Temporal: smooth sinusoidal variation
        freq = rng.uniform(0.5, 2.0)
        phase = rng.uniform(0, 2 * np.pi)
        temporal = np.sin(np.linspace(0, freq * np.pi, n_frames) + phase)
        temporal = (temporal - temporal.min()) / (temporal.max() - temporal.min() + 1e-8)

        strength = rng.uniform(0.2, 0.8)
        T += strength * spatial[:, :, np.newaxis] * temporal[np.newaxis, np.newaxis, :]

    # --- Foreground: small moving blobs (adds temporal complexity) ---
    for _ in range(n_objects):
        blob_r = rng.uniform(0.03, 0.08)
        start_x, start_y = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        vel_x, vel_y = rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)
        intensity = rng.uniform(0.3, 0.7)

        xs = np.linspace(0, 1, h)
        ys = np.linspace(0, 1, w)
        Xs, Ys = np.meshgrid(ys, xs)

        for t in range(n_frames):
            frac = t / max(n_frames - 1, 1)
            cx = start_x + vel_x * frac
            cy = start_y + vel_y * frac
            blob = np.exp(-((Xs - cy)**2 + (Ys - cx)**2) / (2 * blob_r**2))
            T[:, :, t] += intensity * blob

    # Normalize to [0, 1]
    T = T - T.min()
    T = T / (T.max() + 1e-8)
    # Add small noise
    T = np.clip(T + rng.normal(0, 0.01, T.shape), 0, 1)
    return T
