"""Lightweight image quality checks (NumPy + Pillow only, no OpenCV)."""
import numpy as np
from PIL import Image

MIN_SIDE_FAIL = 64       # below this the cell has too few pixels to classify
MIN_SIDE_WARN = 96
BLUR_WARN = 6.0          # Laplacian variance below this -> "possibly blurry" (heuristic, not calibrated)
MAX_PIXELS = 25_000_000  # refuse huge files so Render's RAM is never at risk
ASPECT_WARN = 1.6        # very wide/tall images are usually not a single cropped cell


def laplacian_variance(gray):
    """Variance of the 4-neighbour Laplacian, ignoring the black background
    that segmented cell crops (C-NMC) have, so cell borders do not look 'sharp'."""
    g = gray.astype(np.float32)
    c = g[1:-1, 1:-1]
    lap = 4 * c - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    fg = (c > 10) & (g[:-2, 1:-1] > 10) & (g[2:, 1:-1] > 10) & (g[1:-1, :-2] > 10) & (g[1:-1, 2:] > 10)
    vals = lap[fg] if fg.sum() >= 500 else lap.ravel()
    return float(vals.var())


def analyse(img_rgb, orig_size):
    """Return (status, [messages], blur_score). status: pass | warn | fail."""
    w, h = orig_size
    msgs, status = [], "pass"
    if min(w, h) < MIN_SIDE_FAIL:
        return "fail", [f"Too small ({w}x{h}px). Minimum is {MIN_SIDE_FAIL}px."], None
    if min(w, h) < MIN_SIDE_WARN:
        status = "warn"
        msgs.append(f"Low resolution ({w}x{h}px).")
    if max(w, h) / min(w, h) > ASPECT_WARN:
        status = "warn"
        msgs.append("Not roughly square - may not be a single cropped cell.")
    probe = img_rgb.copy()
    probe.thumbnail((512, 512), Image.Resampling.LANCZOS)
    score = laplacian_variance(np.asarray(probe.convert("L")))
    if score < BLUR_WARN:
        status = "warn"
        msgs.append(f"Possibly blurry (sharpness {score:.1f}).")
    return status, msgs, score
