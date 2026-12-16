# Background normaliser: makes natural smear crops (pink background, RBCs) look like
# black-masked single cells, then crops to the cell and resizes. Used in training AND in the app.
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

def _otsu(v):
    hist, _ = np.histogram(v, bins=256, range=(0, 255))
    p = hist / max(hist.sum(), 1); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    sb = (mt * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return int(np.argmax(sb))

def _largest(m):
    lab, n = ndi.label(m)
    if n == 0: return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))

def _mask(a):
    h, w = a.shape[:2]
    dark = a.astype(int).sum(2) <= 15
    if dark.mean() > 0.2:                       # already black-masked (C-NMC style)
        m = ndi.binary_opening(~dark, iterations=2)
        m = _largest(m)
        return ndi.binary_fill_holes(m)
    r = ndi.gaussian_filter(a[..., 0].astype(float), 1.5)   # nucleus = low red; RBC/background = high red
    nuc = ndi.binary_opening(r < _otsu(np.clip(r, 0, 255).astype(np.uint8)), iterations=2)
    lab, n = ndi.label(nuc)
    keep = np.zeros_like(nuc)
    if n:
        idx = range(1, n + 1)
        sizes = ndi.sum(nuc, lab, idx); coms = ndi.center_of_mass(nuc, lab, idx)
        dist = [np.hypot(c[0] - h / 2, c[1] - w / 2) for c in coms]
        ok = [i for i in range(n) if sizes[i] >= 0.003 * h * w and dist[i] <= 0.28 * min(h, w)]
        if not ok: ok = [int(np.argmin(dist))]
        for i in ok: keep |= lab == (i + 1)
    if keep.sum() == 0:
        yy, xx = np.ogrid[:h, :w]
        return (yy - h / 2) ** 2 + (xx - w / 2) ** 2 <= (0.3 * min(h, w)) ** 2
    cell = ndi.distance_transform_edt(~keep) <= 0.07 * min(h, w)     # add cytoplasm around nucleus
    return ndi.binary_fill_holes(cell)

def prepare(img, size=224):
    a = np.array(img.convert("RGB"))
    m = _mask(a)
    ys, xs = np.where(m)
    if len(ys) == 0: return img.convert("RGB").resize((size, size))
    p = 6
    y0, y1 = max(0, ys.min() - p), min(a.shape[0], ys.max() + 1 + p)
    x0, x1 = max(0, xs.min() - p), min(a.shape[1], xs.max() + 1 + p)
    crop = (a * m[..., None])[y0:y1, x0:x1]
    h, w = crop.shape[:2]; s = max(h, w)
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    return Image.fromarray(canvas).resize((size, size), Image.BILINEAR)
