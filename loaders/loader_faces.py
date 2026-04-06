"""
loaders/loader_faces.py
Loader for face image datasets used in robust tensor completion experiments.

Supports:
  - AT&T ORL Face Dataset  (data/face/AT&T_ORL_Face_Dataset/s{N}/1.pgm ...)
  - Georgia Tech Face DB    (data/face/Georgia_Tech_Face_Database/s01_01.jpg ...)
  - Yale Face B             (yaleB{N}/yaleB{N}_P00A+000E+00.pgm ...)
  - Any flat directory of images

Each dataset is loaded as a 3-D tensor (height, width, n_images).
"""

import os
import re
import glob
import numpy as np


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def discover_datasets(parent_path):
    """
    Scan a parent directory (e.g. data/face/) and return all loadable
    dataset+subject combinations.

    Returns
    -------
    entries : list of dict
        Each dict has keys:
          'label'   — human-readable label for output folder (e.g. 'ORL_s1')
          'path'    — path to pass to load_faces()
          'subject' — subject argument for load_faces(), or None
    """
    if not os.path.isdir(parent_path):
        return []

    entries = []

    for name in sorted(os.listdir(parent_path)):
        sub_path = os.path.join(parent_path, name)
        if not os.path.isdir(sub_path):
            continue

        # Check for ORL-style (s1/, s2/, ...)
        orl = list_subjects_orl(sub_path)
        if orl:
            for s in orl:
                entries.append({
                    'label': f'ORL_{s}',
                    'path': sub_path,
                    'subject': s,
                })
            continue

        # Check for Yale-style (yaleB11/, ...)
        yale = list_subjects_yale(sub_path)
        if yale:
            for s in yale:
                entries.append({
                    'label': f'Yale_{s}',
                    'path': sub_path,
                    'subject': s,
                })
            continue

        # Check for Georgia Tech-style (s01_01.jpg, ...)
        gt = list_subjects_gt(sub_path)
        if gt:
            for s in gt:
                entries.append({
                    'label': f'GT_{s}',
                    'path': sub_path,
                    'subject': s,
                })
            continue

        # Unknown layout — treat whole dir as one dataset
        entries.append({
            'label': name,
            'path': sub_path,
            'subject': None,
        })

    return entries


def list_subjects_orl(path):
    """List subject folders in AT&T ORL dataset (s1, s2, ...)."""
    subjects = []
    if not os.path.isdir(path):
        return subjects
    for name in sorted(os.listdir(path)):
        if re.match(r's\d+$', name) and os.path.isdir(os.path.join(path, name)):
            subjects.append(name)
    return subjects


def list_subjects_yale(path):
    """List subject folders in Yale Face B dataset (yaleB11, yaleB12, ...)."""
    subjects = []
    if not os.path.isdir(path):
        return subjects
    for name in sorted(os.listdir(path)):
        m = re.match(r'yaleB(\d+)$', name)
        if m and os.path.isdir(os.path.join(path, name)):
            subjects.append(name)
    return subjects


def list_subjects_gt(path):
    """List subjects in Georgia Tech Face Database (s01_01.jpg naming)."""
    if not os.path.isdir(path):
        return []
    files = glob.glob(os.path.join(path, 's*_*.jpg'))
    if not files:
        return []
    subject_ids = set()
    for f in files:
        m = re.match(r'(s\d+)_', os.path.basename(f))
        if m:
            subject_ids.add(m.group(1))
    return sorted(subject_ids)


def _load_images_from_dir(image_dir, resize=(96, 84), max_images=64,
                          pose_filter=None):
    """
    Load grayscale images from a directory into a 3-D tensor.

    Parameters
    ----------
    image_dir : str
        Directory containing image files.
    resize : tuple
        (height, width) to resize each image.
    max_images : int
        Max images to load.
    pose_filter : str or None
        If set, only load files containing this string (e.g. '_P00').

    Returns
    -------
    tensor : ndarray, shape (height, width, n_images), dtype float64
    """
    try:
        from PIL import Image
        _use_pil = True
    except ImportError:
        try:
            from skimage.io import imread
            from skimage.transform import resize as sk_resize
            _use_pil = False
        except ImportError:
            raise ImportError("Install Pillow or scikit-image to load images.")

    extensions = ('*.pgm', '*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif')
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, ext)))
    image_files.sort()

    # Filter by pose if specified
    if pose_filter is not None:
        image_files = [f for f in image_files
                       if pose_filter in os.path.basename(f)]

    # Exclude ambient images
    image_files = [f for f in image_files
                   if 'Ambient' not in os.path.basename(f)]

    if len(image_files) == 0:
        raise FileNotFoundError(
            f"No image files found in {image_dir} "
            f"(pose_filter={pose_filter})")

    image_files = image_files[:max_images]
    n_images = len(image_files)
    h, w = resize

    tensor = np.zeros((h, w, n_images), dtype=np.float64)

    for idx, fpath in enumerate(image_files):
        if _use_pil:
            img = Image.open(fpath).convert('L')
            img = img.resize((w, h), Image.LANCZOS)
            img = np.array(img, dtype=np.float64) / 255.0
        else:
            img = imread(fpath, as_gray=True)
            img = sk_resize(img, (h, w), anti_aliasing=True)
        tensor[:, :, idx] = img

    # Ensure [0, 1]
    if tensor.max() > 1.0:
        tensor = tensor / 255.0

    return tensor


def load_faces(path, subject=None, resize=(96, 84), max_images=64,
               pose_filter=None):
    """
    Load face images as a 3-D tensor.

    Parameters
    ----------
    path : str
        Path to a dataset root, a single subject directory, or a .npy file.
    subject : str or None
        Subject folder name (e.g. 's1' for ORL, 'yaleB11' for Yale).
        If None, uses the first available subject.
    resize : tuple
        (height, width) to resize each image.
    max_images : int
        Maximum images to load (64 = power of 2 for wavelet).
    pose_filter : str or None
        For Yale Face B, filter by pose (e.g. '_P00'). None loads all.

    Returns
    -------
    tensor : ndarray, shape (height, width, n_images), dtype float64
        Normalized to [0, 1].
    """
    # Case 1: numpy file
    if path.endswith('.npy'):
        tensor = np.load(path).astype(np.float64)
        if tensor.max() > 1.0:
            tensor /= 255.0
        return tensor

    if not os.path.isdir(path):
        raise FileNotFoundError(f"Path not found: {path}")

    # Auto-discover dataset type
    orl_subjects = list_subjects_orl(path)
    yale_subjects = list_subjects_yale(path)

    if orl_subjects:
        # AT&T ORL style: s1/, s2/, ...
        if subject is None:
            subject = orl_subjects[0]
        subject_dir = os.path.join(path, subject)
        if not os.path.isdir(subject_dir):
            raise FileNotFoundError(
                f"Subject '{subject}' not found. Available: {orl_subjects}")
        print(f"  Loading ORL subject {subject} from {subject_dir}")
        return _load_images_from_dir(subject_dir, resize, max_images)

    elif yale_subjects:
        # Yale Face B style: yaleB11/, yaleB12/, ...
        if subject is None:
            subject = yale_subjects[0]
        subject_dir = os.path.join(path, subject)
        if not os.path.isdir(subject_dir):
            raise FileNotFoundError(
                f"Subject '{subject}' not found. Available: {yale_subjects}")
        print(f"  Loading Yale subject {subject} from {subject_dir}")
        return _load_images_from_dir(subject_dir, resize, max_images,
                                     pose_filter=pose_filter)

    else:
        # Flat directory or Georgia Tech style (s01_01.jpg, ...)
        # Check for Georgia Tech naming
        gt_files = glob.glob(os.path.join(path, 's*_*.jpg'))
        if gt_files and subject is not None:
            # Filter to specific subject
            pattern = os.path.join(path, f'{subject}_*.jpg')
            filtered = sorted(glob.glob(pattern))
            if filtered:
                print(f"  Loading Georgia Tech subject {subject} "
                      f"({len(filtered)} images)")
                # Create temp dir is not needed; just load filtered files
                # We'll handle this inline
                return _load_images_list(filtered, resize, max_images)

        # Fall through: load all images in directory
        print(f"  Loading images from {path}")
        return _load_images_from_dir(path, resize, max_images, pose_filter)


def _load_images_list(file_list, resize=(96, 84), max_images=64):
    """Load specific image files into a tensor."""
    try:
        from PIL import Image
        _use_pil = True
    except ImportError:
        from skimage.io import imread
        from skimage.transform import resize as sk_resize
        _use_pil = False

    file_list = sorted(file_list)[:max_images]
    n_images = len(file_list)
    h, w = resize

    tensor = np.zeros((h, w, n_images), dtype=np.float64)
    for idx, fpath in enumerate(file_list):
        if _use_pil:
            img = Image.open(fpath).convert('L')
            img = img.resize((w, h), Image.LANCZOS)
            img = np.array(img, dtype=np.float64) / 255.0
        else:
            img = imread(fpath, as_gray=True)
            img = sk_resize(img, (h, w), anti_aliasing=True)
        tensor[:, :, idx] = img

    if tensor.max() > 1.0:
        tensor /= 255.0
    return tensor


def generate_synthetic_faces(height=96, width=84, n_images=64, seed=42):
    """
    Generate a synthetic face-like tensor for testing when the real
    dataset is not available.

    Creates smooth grayscale images with varying illumination patterns
    that mimic face images under different lighting conditions.

    Parameters
    ----------
    height : int
        Image height.
    width : int
        Image width.
    n_images : int
        Number of illumination conditions (frontal slices).
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    tensor : ndarray, shape (height, width, n_images), dtype float64
        Synthetic face tensor in [0, 1].
    """
    rng = np.random.default_rng(seed)

    # Create a base "face" pattern (elliptical gradient)
    y_grid = np.linspace(-1, 1, height)
    x_grid = np.linspace(-1, 1, width)
    X, Y = np.meshgrid(x_grid, y_grid)

    # Ellipse for face shape
    face_mask = ((X / 0.6) ** 2 + (Y / 0.8) ** 2) < 1.0
    face_base = np.exp(-((X / 0.6) ** 2 + (Y / 0.8) ** 2)) * face_mask

    # Add "features" (eyes, nose, mouth)
    left_eye = np.exp(-((X + 0.25) ** 2 + (Y + 0.2) ** 2) / 0.01)
    right_eye = np.exp(-((X - 0.25) ** 2 + (Y + 0.2) ** 2) / 0.01)
    nose = np.exp(-(X ** 2 + (Y - 0.05) ** 2) / 0.02)
    mouth = np.exp(-(X ** 2 / 0.04 + (Y - 0.35) ** 2 / 0.005))

    base = face_base - 0.3 * left_eye - 0.3 * right_eye + 0.1 * nose - 0.2 * mouth
    base = np.clip(base, 0, 1)

    tensor = np.zeros((height, width, n_images), dtype=np.float64)

    for k in range(n_images):
        # Varying illumination direction
        angle = 2 * np.pi * k / n_images
        illumination = 0.5 + 0.4 * np.cos(angle) * X + 0.3 * np.sin(angle) * Y
        illumination = np.clip(illumination, 0.1, 1.0)

        # Add some random variation
        noise = rng.normal(0, 0.02, (height, width))

        img = base * illumination + noise
        tensor[:, :, k] = np.clip(img, 0, 1)

    return tensor
