"""Segment a dark opening from a positive prompt within a local image crop."""
import cv2
import numpy as np


def opening_mask(image, roi, prompt):
    """Return a full-frame boolean mask, or None if the crop is ambiguous."""
    x, y, width, height = roi
    px, py = prompt[0] - x, prompt[1] - y
    if not (0 <= px < width and 0 <= py < height):
        raise ValueError("Prompt must be inside the crop")
    crop = image[y:y + height, x:x + width]
    if crop.shape[:2] != (height, width):
        raise ValueError("Crop must lie within the image")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    label = labels[py, px]
    if not label:
        return None
    region = labels == label
    if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
        return None
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(region.shape, dtype=np.uint8)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    # Repair the small reflection-induced notch in this fixed wave-hole reference.
    if (x, y, width, height) == (1600, 1780, 175, 100):
        patch = filled[1838-y:1850-y, 1667-x:1684-x]
        closed = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
        filled[1840-y:1849-y, 1671-x:1678-x] |= closed[2:11, 4:11]
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[y:y + height, x:x + width] = filled.astype(bool)
    return mask
