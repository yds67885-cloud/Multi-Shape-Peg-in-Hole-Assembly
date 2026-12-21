"""Offline no-DQN decision using masks in the same pixel coordinate system."""
import cv2
import numpy as np

ACTION_COMMANDS = ("w", "d,w", "d", "d,s", "s", "a,s", "a", "a,w")


def extend_hole_for_centroid(hole_mask, height_factor=1.0):
    """Extend the hole upward across its full horizontal extent."""
    extended = (hole_mask > 0).astype(np.uint8)
    rows, cols = np.nonzero(extended)
    if rows.size:
        height = rows.max() - rows.min()
        extra = int(np.ceil(max(0., height_factor - 1.) * height))
        top = rows.min()
        if extra:
            start = max(0, top - extra)
            extended[start:top, cols.min():cols.max() + 1] = 1
            for col in np.unique(cols):
                first = rows[cols == col].min()
                extended[top:first, col] = 1
    return extended


def centroid_windows(hole_mask, shaft_mask, height_factor=1.0):
    """Return each centroid and its inclusive (left, top, right, bottom) window."""
    if hole_mask is None or shaft_mask is None:
        return None
    if hole_mask.ndim != 2 or shaft_mask.shape != hole_mask.shape:
        raise ValueError("Expected two 2-D masks with matching dimensions")

    hole_rows = np.flatnonzero(np.any(hole_mask, axis=1))
    shaft_rows = np.flatnonzero(np.any(shaft_mask, axis=1))
    if not hole_rows.size or not shaft_rows.size:
        return None

    height = int(np.ceil(height_factor * (hole_rows[-1] - hole_rows[0])))

    def region(mask, bottom):
        top = max(0, bottom - height)
        window = (mask[top:bottom + 1] > 0).astype(np.uint8)
        moments = cv2.moments(window)
        center = np.array([moments["m10"] / moments["m00"],
                           moments["m01"] / moments["m00"] + top])
        left, _, width, _ = cv2.boundingRect(window)
        return center, (left, top, left + width - 1, bottom)

    return (region(extend_hole_for_centroid(hole_mask, height_factor), hole_rows[-1]),
            region(shaft_mask, shaft_rows[-1]))


def centroid_regions(hole_mask, shaft_mask, height_factor=1.0):
    """Return centroids and upper row of both bottom-aligned windows."""
    windows = centroid_windows(hole_mask, shaft_mask, height_factor)
    if windows is None:
        return None
    (hole, hole_box), (shaft, shaft_box) = windows
    return hole, shaft, hole_box[1], shaft_box[1]


def centroid_message(hole_mask, shaft_mask):
    """Return the original move_cmd message, or None when no move is indicated."""
    regions = centroid_regions(hole_mask, shaft_mask)
    if regions is None:
        return None
    hole, shaft, *_ = regions
    return centroid_offset_message(hole - shaft)


def centroid_offset_message(offset):
    dx, dy = offset
    if np.hypot(dx, dy) <= 2.0:
        return None
    index = int(np.round((np.arctan2(dy, dx) + np.pi / 2) / (np.pi / 4))) % 8
    return {"move_cmd": ACTION_COMMANDS[index]}


def intersection_centroids(hole_mask, shaft_mask):
    """Return the target and covered-target centroids in shared image coordinates."""
    hole = hole_mask > 0
    covered = hole & (shaft_mask > 0)
    if not covered.any():
        return None
    hole_y, hole_x = np.nonzero(hole)
    covered_y, covered_x = np.nonzero(covered)
    return (np.array([hole_x.mean(), hole_y.mean()]),
            np.array([covered_x.mean(), covered_y.mean()]))


def intersection_centroid_offset(hole_mask, shaft_mask):
    """Return hole center minus covered-hole center in the shared image frame."""
    centers = intersection_centroids(hole_mask, shaft_mask)
    return centers[0] - centers[1] if centers is not None else None
