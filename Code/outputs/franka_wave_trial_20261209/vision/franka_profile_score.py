"""Compare the visible peg and opening profiles in native 3072p pixels."""
import numpy as np
from scipy.spatial import cKDTree


def bottom_profile(mask, trim=0, *, centered=True):
    cols = np.flatnonzero(mask.any(axis=0))
    if cols.size < 2 * trim + 8:
        return None
    if trim:
        cols = cols[trim:-trim]
    rows = np.array([np.flatnonzero(mask[:, col])[-1] for col in cols])
    points = np.column_stack((cols, rows)).astype(float)
    if centered:
        points -= ((cols[0] + cols[-1]) / 2, rows.max())
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    samples = np.linspace(0., lengths[-1], 160)
    return np.column_stack([np.interp(samples, lengths, axis) for axis in points.T])


def peg_bottom_band(peg_mask, hole_mask, *, height_factor=1.0):
    """Restrict the visible peg profile to its bottom band and hole column span.

    The projected shaft need not be vertical in the image. Exclude columns
    belonging only to the upper shaft, even if they extend outside its base.
    Do not invent extra columns when the actual peg silhouette is narrower.
    """
    peg = np.asarray(peg_mask, dtype=bool)
    hole = np.asarray(hole_mask, dtype=bool)
    py, _ = np.nonzero(peg)
    hy, hx = np.nonzero(hole)
    if py.size == 0 or hy.size == 0:
        return np.zeros_like(peg)
    band = peg.copy()
    height = max(1, int(np.ceil(height_factor * (hy.max() - hy.min() + 1))))
    band[:max(0, int(py.max()) - height + 1)] = False
    cols = np.flatnonzero(band.any(axis=0))
    width = int(hx.max() - hx.min() + 1)
    if cols.size and cols[-1] - cols[0] + 1 > width:
        center = (int(cols[0]) + int(cols[-1])) / 2.
        left = int(round(center - (width - 1) / 2.))
        band[:, :left] = False
        band[:, left + width:] = False
    return band

def profile_score(hole, peg):
    if hole is None or peg is None:
        return None
    offsets = np.array([(x, y) for x in range(-5, 6) for y in range(-5, 6)])[:, None, :]
    forward = cKDTree(hole).query(peg + offsets)[0]
    reverse = cKDTree(peg).query(hole - offsets)[0]
    scores = (np.sort(forward)[:, :144].mean(axis=1) + np.sort(reverse)[:, :144].mean(axis=1)) / 2
    index = int(np.argmin(scores))
    coverage = min((forward[index] <= 5).mean(), (reverse[index] <= 5).mean())
    return float(scores[index]), float(coverage)
