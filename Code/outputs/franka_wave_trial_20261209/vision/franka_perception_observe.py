"""Live, no-motion validation of the Kinect centroid perception path."""
import argparse
import json
import socket
import time
from contextlib import ExitStack

import cv2 as cv
import numpy as np
import pykinect_azure as kinect

from opening_mask import opening_mask
from franka_rotation_search import rotation_observation
from franka_trial_targets import spin_command
from perception_centroid_offline import (centroid_message, centroid_offset_message,
                                         centroid_regions, centroid_windows,
                                         intersection_centroids)


def crop400(image, roi):
    x, y, size = roi
    return cv.resize(image[y:y + size, x:x + size], (400, 400),
                     interpolation=cv.INTER_AREA)


def orange_transition_mask(frame, roi):
    """Interpolate signed orange membership from native camera pixels."""
    x, y, size = roi
    return orange_crop_mask(frame[y:y + size, x:x + size])


def orange_crop_mask(crop):
    crop = crop.astype(np.float32) / 255.
    hue, saturation, value = cv.split(cv.cvtColor(crop, cv.COLOR_BGR2HSV))
    # Signed margin from the previous HSV limits. Positive values are
    # orange; the interpolated zero crossing estimates the color boundary.
    margin = np.minimum.reduce(((hue - 10.) / 20., (72. - hue) / 20.,
                                (saturation - 115/255.) / .2,
                                (value - 80/255.) / .2))
    margin = np.clip(margin, -1., 1.)
    fine = cv.resize(margin, (400, 400), interpolation=cv.INTER_CUBIC)
    return (fine >= 0).astype(np.uint8) * 255


def peg_bottom_contour(contours):
    """Choose the lowest substantial orange component when a cable splits the peg."""
    if not contours:
        return None
    areas = [cv.contourArea(c) for c in contours]
    minimum_area = max(50., .1 * max(areas))
    substantial = [c for c, area in zip(contours, areas) if area >= minimum_area]
    if not substantial:
        return None
    return max(substantial, key=lambda c: (cv.boundingRect(c)[1] + cv.boundingRect(c)[3],
                                          cv.contourArea(c)))


def smooth_peg_bottom(mask):
    """Suppress isolated height changes without fitting the peg to a hole shape."""
    columns = np.flatnonzero(np.any(mask, axis=0))
    if columns.size < 9 or np.any(np.diff(columns) != 1):
        return mask
    edge = np.array([np.flatnonzero(mask[:, x])[-1] for x in columns])
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(edge, 3, mode="edge"), 7)
    median = np.median(windows, axis=1)
    filtered = np.rint(np.convolve(np.pad(median, 2, mode="edge"),
                                  [1/16, 4/16, 6/16, 4/16, 1/16], mode="valid")).astype(int)
    result = mask.copy()
    for x, old, new in zip(columns, edge, np.clip(filtered, edge - 4, edge + 4)):
        if new < old:
            result[new + 1:old + 1, x] = 0
        elif new > old:
            result[old + 1:new + 1, x] = 255
    return result


def view_edge_gap(hole, peg, image_axis):
    """Median signed lower-envelope gap over common transverse columns."""
    axis = np.asarray(image_axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    transverse = np.array([axis[1], -axis[0]])

    def envelope(mask):
        points = np.column_stack(np.nonzero(mask))[:, ::-1]
        bins = np.rint(points @ transverse).astype(int)
        bounds = np.arange(bins.min(), bins.max() + 1)
        ends = np.full(len(bounds), -np.inf)
        np.maximum.at(ends, bins - bounds[0], points @ axis)
        return bounds, ends

    hole_bins, hole_ends = envelope(hole)
    peg_bins, peg_ends = envelope(peg)
    span = hole_bins[-1] - hole_bins[0]
    # The common middle of the silhouettes gives the bottom edge, away
    # from the sides where a one-column mismatch can expose the shaft wall.
    left = max(peg_bins[0], hole_bins[0] + int(np.ceil(.25 * span)))
    right = min(peg_bins[-1], hole_bins[-1] - int(np.ceil(.25 * span)))
    columns = np.arange(left, right + 1)
    he = hole_ends[columns - hole_bins[0]]
    pe = peg_ends[columns - peg_bins[0]]
    valid = np.isfinite(he) & np.isfinite(pe)
    if np.count_nonzero(valid) < max(6, int(.25 * span)):
        return None
    return float(np.median(pe[valid] - he[valid]))


def bottom_row_gap(hole, peg):
    """Median peg-minus-hole bottom row in shared central image columns."""
    columns = np.flatnonzero(np.any(hole, axis=0))
    span = columns[-1] - columns[0]
    margin = int(np.ceil(.25 * span))
    band = slice(columns[0] + margin, columns[-1] - margin + 1)
    hole_band, peg_band = hole[:, band], peg[:, band]
    valid = np.any(hole_band, axis=0) & np.any(peg_band, axis=0)
    if np.count_nonzero(valid) < max(6, int(.25 * span)):
        return None
    peg_from_bottom = np.argmax(peg_band[::-1, valid] != 0, axis=0)
    hole_from_bottom = np.argmax(hole_band[::-1, valid] != 0, axis=0)
    return float(np.median(hole_from_bottom - peg_from_bottom))


def observe(background, frame, hole, roi, *, include_rotation=False, preview=None,
            contour_epsilon_px=2.5, smooth_bottom=True, transition=True, orange_mask=None,
            intersection_guidance=False, guidance_hole=None, raw_hole_guidance=False,
            view_image_axis=None):
    if orange_mask is not None:
        peg_color = orange_mask
    elif transition:
        peg_color = orange_transition_mask(frame, roi)
    else:
        hsv = cv.cvtColor(crop400(frame, roi), cv.COLOR_BGR2HSV)
        peg_color = cv.inRange(hsv, (5, 115, 80), (36, 255, 255))
    contours, _ = cv.findContours(peg_color, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    shaft = np.zeros_like(peg_color)
    contour = peg_bottom_contour(contours)
    if contour is not None:
        if contour_epsilon_px > 0:
            contour = cv.approxPolyDP(contour, contour_epsilon_px, True)
        cv.drawContours(shaft, [contour], -1, 255, cv.FILLED)
    if smooth_bottom:
        shaft = smooth_peg_bottom(shaft)
    pixels = int(np.count_nonzero(shaft))

    def finish(message, rotation=None, fine_guidance=None):
        if preview is not None:
            args = (frame, hole, shaft, roi)
            if guidance_hole is not None and not raw_hole_guidance:
                args += (guidance_hole,)
            if fine_guidance is None:
                preview(*args)
            else:
                preview(*args, fine_guidance=fine_guidance)
        return (message, pixels, rotation) if include_rotation else (message, pixels)

    shaft_rows = np.flatnonzero(np.any(shaft, axis=1))
    hole_rows = np.flatnonzero(np.any(hole, axis=1))
    # The cable may obscure the very top of the ROI. Require enough shaft
    # above the opening to recover the bottom profile, even if row 0 is dark.
    extends_above_hole = (shaft_rows.size > 0 and hole_rows.size > 0
                          and shaft_rows[0] <= max(0, hole_rows[0] - (hole_rows[-1] - hole_rows[0])))
    if (not 0 < pixels < shaft.size // 2 or not extends_above_hole
            or shaft[-1].any() or shaft[:, 0].any() or shaft[:, -1].any()):
        return finish(None)
    message = centroid_message(hole, shaft)
    fine_guidance = None
    if include_rotation:
        rotation = rotation_observation(hole, shaft)
        if rotation is not None:
            hole_center, shaft_center, *_ = centroid_regions(hole, shaft)
            delta = hole_center - shaft_center
            rotation["centroid_error_px"] = float(np.linalg.norm(delta))
            rotation["centroid_dx_px"], rotation["centroid_dy_px"] = map(float, delta)
            if view_image_axis is not None:
                rotation["view_edge_gap_px"] = view_edge_gap(hole, shaft, view_image_axis)
            if intersection_guidance:
                target = hole if raw_hole_guidance or guidance_hole is None else guidance_hole
                covered = target & (shaft > 0)
                occupancy = float(np.count_nonzero(covered) / np.count_nonzero(target))
                if raw_hole_guidance:
                    # Image rows increase downward. Use the unshrunk opening
                    # and compare the lower edges in the same image columns.
                    rotation["bottom_row_gap_px"] = bottom_row_gap(hole, shaft)
                    rotation["lowest_row_gap_px"] = int(shaft_rows[-1]) - int(hole_rows[-1])
                    rotation["raw_aperture_coverage"] = occupancy
                    rotation["aperture_coverage"] = occupancy
                rotation["guidance_overlap"] = occupancy
                comparison_mask = target
                centers = intersection_centroids(comparison_mask, shaft)
                if centers is None and target is not hole:
                    # At the first contact with the full mask, before the
                    # smaller inner mask overlaps, retain the existing guide.
                    comparison_mask = hole
                    centers = intersection_centroids(comparison_mask, shaft)
                if centers is not None:
                    offset = centers[0] - centers[1]
                    rotation["intersection_dx_px"], rotation["intersection_dy_px"] = map(float, offset)
                    if target is hole:
                        message = (centroid_offset_message(offset / max(1. - occupancy, .15))
                                   if occupancy < .99 else None)
                    elif occupancy >= .99:
                        message = {"move_cmd": "probe_base_minus_x"}
                    elif covered.any():
                        scaled = offset / max(1. - occupancy, 1e-6)
                        rotation["deficit_dx_px"], rotation["deficit_dy_px"] = map(float, scaled)
                        message = centroid_offset_message(scaled)
                    else:
                        message = centroid_offset_message(offset)
                    is_probe = (message or {}).get("move_cmd") == "probe_base_minus_x"
                    fine_guidance = (centers, comparison_mask, comparison_mask & (shaft > 0), is_probe)
        return finish(message, rotation, fine_guidance)
    return finish(message)


def rotation_panel(hole, shaft):
    panel = np.full((400, 400, 3), 28, dtype=np.uint8)
    curves = []
    metric = rotation_observation(hole, shaft, preview=lambda *pair: curves.extend(pair))

    def label(text, y, color=(230, 230, 230)):
        cv.putText(panel, text, (14, y), cv.FONT_HERSHEY_SIMPLEX, .65, color, 1, cv.LINE_AA)

    label("Spin fine alignment", 28)
    label("Hole", 60, (70, 230, 90))
    cv.putText(panel, "Peg aligned at right edge", (90, 60), 0, .65, (0, 170, 255), 1, cv.LINE_AA)
    if not curves:
        label("No comparable bottom contours", 200)
        return panel
    points = np.array(curves, dtype=float)
    lo = points.min(axis=(0, 1))
    hi = points.max(axis=(0, 1))
    scale = min(350 / max(hi[0]-lo[0], 1), 195 / max(hi[1]-lo[1], 1))
    for curve, color in zip(points, ((70,230,90),(0,170,255))):
        pixels = np.rint((curve - lo)*scale + [24, 108]).astype(np.int32)
        cv.polylines(panel, [pixels], False, color, 2, cv.LINE_AA)
        for x, y in pixels:
            cv.circle(panel, (int(x), int(y)), 2, color, -1)
    delta = metric["contour_diff"]
    overlap = metric["overlap"]
    command = spin_command(delta, overlap)
    label(f"Diff {delta:+.2f} px | overlap {overlap:.1%}", 319)
    label(f"Compared columns: {metric['contour_columns']}", 346)
    label(f"Geometry only: {command or 'hold'}", 375)
    return panel


def hole_centered_preview_roi(center, roi, frame_shape):
    """Center the display square on the hole and keep the working ROI in view."""
    cx, cy = (int(round(value)) for value in center)
    x, y, size = roi
    height, width = frame_shape[:2]
    radius = max(cx - x, x + size - 1 - cx, cy - y, y + size - 1 - cy)
    side = min(2 * radius + 1, width, height)
    return (min(max(cx - side // 2, 0), width - side),
            min(max(cy - side // 2, 0), height - side), side)


def draw_bottom_right_caption(panel, lines):
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = .55
    padding, row_height = 7, 22
    widths = [cv.getTextSize(text, font, scale, 1)[0][0] for text, _ in lines]
    right, bottom = panel.shape[1] - 8, panel.shape[0] - 8
    left = right - max(widths) - 2 * padding
    top = bottom - len(lines) * row_height - 2 * padding
    cv.rectangle(panel, (left, top), (right, bottom), (9, 9, 9), cv.FILLED)
    for index, ((text, color), width) in enumerate(zip(lines, widths)):
        baseline = top + padding + 15 + index * row_height
        cv.putText(panel, text, (right - padding - width, baseline), font, scale, color, 1, cv.LINE_AA)


def preview_images(frame, hole, shaft, roi, guidance_hole=None, *, display_roi, fine_guidance=None):
    x, y, size = roi
    view_x, view_y, view_size = display_roi
    color = cv.resize(frame, (1120, 630))
    height, width = frame.shape[:2]
    full_left = round(view_x * color.shape[1] / width)
    full_top = round(view_y * color.shape[0] / height)
    full_right = round((view_x + view_size - 1) * color.shape[1] / width)
    full_bottom = round((view_y + view_size - 1) * color.shape[0] / height)
    cv.rectangle(color, (full_left, full_top), (full_right, full_bottom), (0, 255, 255), 1, cv.LINE_AA)
    cropped = crop400(frame, display_roi)
    hole_color, peg_color = (70, 230, 90), (0, 170, 255)
    inner_color = (255, 255, 0)
    title_color = (0, 180, 255)
    work_to_native = size / 400
    native_to_view = 400 / view_size

    def view_point(point):
        px, py = point
        view_col = ((px + .5) * work_to_native + x - view_x) * native_to_view - .5
        view_row = ((py + .5) * work_to_native + y - view_y) * native_to_view - .5
        return int(round(view_col)), int(round(view_row))

    if fine_guidance is not None:
        (target_center, covered_center), target, covered, is_probe = fine_guidance
        for mask, outline in ((covered, peg_color), (target, inner_color)):
            contours, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                points = np.array([view_point(point) for point in contour[:, 0]], dtype=np.int32)
                cv.polylines(cropped, [points], True, outline, 1, cv.LINE_AA)
        start, end = view_point(covered_center), view_point(target_center)
        cv.arrowedLine(cropped, start, end, (255, 255, 255), 2)
        cv.circle(cropped, end, 6, inner_color, 2, cv.LINE_AA)
        cv.circle(cropped, start, 3, peg_color, -1, cv.LINE_AA)
        target_label = "Inner-hole centroid" if target is guidance_hole else "Hole centroid"
        local_caption = [("Fine-position centroids", title_color),
                         (target_label, inner_color), ("Intersection centroid", peg_color)]
        if is_probe:
            local_caption.append(("Vision: -X probe", (235, 235, 235)))
    else:
        local_caption = [("Coarse centroid windows", title_color), ("Hole", hole_color), ("Peg", peg_color)]
        windows = centroid_windows(hole, shaft)
        if windows is not None:
            (hole_center, hole_box), (shaft_center, shaft_box) = windows
            start, end = view_point(shaft_center), view_point(hole_center)
            for box, outline in ((hole_box, hole_color), (shaft_box, peg_color)):
                cv.rectangle(cropped, view_point(box[:2]), view_point(box[2:]), outline, 2, cv.LINE_AA)
            cv.arrowedLine(cropped, start, end, (255, 255, 255), 2)
            cv.circle(cropped, start, 4, peg_color, -1)
            cv.circle(cropped, end, 4, hole_color, -1)
        else:
            left, top, width, height = cv.boundingRect(hole.astype(np.uint8))
            if width and height:
                cv.rectangle(cropped, view_point((left, top)), view_point((left + width - 1, top + height - 1)),
                             hole_color, 2, cv.LINE_AA)
    peg_panel = cv.cvtColor(shaft, cv.COLOR_GRAY2BGR)
    hole_contours, _ = cv.findContours(hole.astype(np.uint8), cv.RETR_EXTERNAL,
                                      cv.CHAIN_APPROX_NONE)
    cv.drawContours(peg_panel, hole_contours, -1, (0, 255, 0), 2, cv.LINE_AA)
    mask_caption = [("Peg mask + hole contour", title_color)]
    if guidance_hole is not None:
        inner, _ = cv.findContours(guidance_hole.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        cv.drawContours(peg_panel, inner, -1, inner_color, 1, cv.LINE_AA)
        occupancy = np.count_nonzero(guidance_hole & (shaft > 0)) / np.count_nonzero(guidance_hole)
        mask_caption.append((f"Inner occupancy: {occupancy:.1%}", inner_color))
    elif fine_guidance is not None:
        _, target, covered, _ = fine_guidance
        occupancy = np.count_nonzero(covered) / np.count_nonzero(target)
        mask_caption.append((f"Position occupancy: {occupancy:.1%}", inner_color))
    draw_bottom_right_caption(cropped, local_caption)
    draw_bottom_right_caption(peg_panel, mask_caption)
    masks = [cropped, peg_panel, rotation_panel(hole, shaft)]
    return color, cv.resize(np.hstack(masks), (1120, 374))


class Preview:
    def __init__(self, record_path=None, *, display_roi):
        import tkinter as tk

        self.tk = tk
        self.root = tk.Tk()
        self.root.title("Franka Kinect - Live RGB and masks")
        self.labels = [tk.Label(self.root), tk.Label(self.root)]
        for label in self.labels:
            label.pack()
        self.closed = False
        self.writer = None
        self.record_started = None
        self.record_frames = 0
        self.record_image = None
        self.display_roi = display_roi
        if record_path:
            self.writer = cv.VideoWriter(record_path, cv.VideoWriter_fourcc(*"mp4v"), 5., (1120, 1004))
            if not self.writer.isOpened():
                self.close()
                raise RuntimeError("Could not open the preview video")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Key-q>", lambda _: self.close())
        self.root.bind("<Escape>", lambda _: self.close())

    def close(self):
        if not self.closed:
            self.closed = True
            if self.writer is not None:
                self._write_until(time.monotonic())
                self.writer.release()
            self.root.destroy()

    def _write_until(self, now):
        if self.record_image is None:
            return
        frame_count = int((now - self.record_started) * 5) + 1
        while self.record_frames < frame_count:
            self.writer.write(self.record_image)
            self.record_frames += 1

    def __call__(self, *args, **kwargs):
        import base64

        images = preview_images(*args, display_roi=self.display_roi, **kwargs)
        if self.writer is not None:
            now = time.monotonic()
            if self.record_started is None:
                self.record_started = now
            self._write_until(now)
            self.record_image = np.vstack(images)
        for label, image in zip(self.labels, images):
            ok, encoded = cv.imencode(".png", image)
            if not ok:
                raise RuntimeError("Could not render Kinect preview")
            photo = self.tk.PhotoImage(data=base64.b64encode(encoded.tobytes()).decode("ascii"))
            label.configure(image=photo)
            label.image = photo
        self.root.update()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("background", nargs="?", help="Unoccluded RGB frame from this fixed camera")
    parser.add_argument("--hole-mask", help="Full-resolution, manually verified hole mask")
    parser.add_argument("--guidance-erode-px", type=int, default=0, choices=range(0,9),
                        help="Native-pixel inward margin for fine translation only")
    parser.add_argument("--raw-hole-guidance", "--bottom-band-guidance", action="store_true",
                        help="Intersect the original hole with the complete peg silhouette")
    parser.add_argument("--view-image-axis", type=float, nargs=2, metavar=("DU", "DV"),
                        help="Working-image direction toward the camera, from calibration")
    parser.add_argument("--roi", nargs=3, type=int, metavar=("X", "Y", "SIZE"), help="Fixed native crop, preserving the established working scale")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--observe-on", metavar="IP", help="Serve dry-run observations on port 5005")
    parser.add_argument("--preview", action="store_true", help="Open live RGB and mask windows")
    parser.add_argument("--record-preview", metavar="MP4", help="Save the live RGB and mask view")
    parser.add_argument("--median-frames", type=int, choices=(1, 3), default=1,
                        help="Number of RGB frames per peg mask")
    parser.add_argument("--resolution", choices=("720p", "3072p"), default="720p")
    args = parser.parse_args()
    if args.view_image_axis is not None:
        axis = np.asarray(args.view_image_axis, dtype=float)
        if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-6:
            parser.error("Invalid calibrated view image axis")
    background = cv.imread(args.background) if args.background else None
    if args.background and background is None:
        raise SystemExit("Cannot read background image")
    if background is None and not args.hole_mask:
        parser.error("Provide an unoccluded reference frame or --hole-mask")
    high_resolution = args.resolution == "3072p"
    expected_shape = (3072, 4096) if high_resolution else (720, 1280)
    if background is not None and background.shape[:2] != expected_shape:
        raise SystemExit(f"Reference image must match {args.resolution}")
    hole_roi = (1600, 1780, 175, 100) if high_resolution else (495, 435, 60, 32)
    hole_prompt = (1685, 1830) if high_resolution else (527, 454)
    if args.hole_mask:
        manual = cv.imread(args.hole_mask, cv.IMREAD_GRAYSCALE)
        if manual is None or manual.shape != expected_shape:
            raise SystemExit("Manual hole mask must match the native color resolution")
        mask = manual > 127
        if not mask.any():
            raise SystemExit("Manual hole mask is empty")
    else:
        mask = opening_mask(background, hole_roi, hole_prompt)
        if mask is None:
            raise SystemExit("No valid hole in reference image")
    ys, xs = np.nonzero(mask)
    size = 3 * max(np.ptp(xs) + 1, np.ptp(ys) + 1)
    roi = tuple(args.roi) if args.roi else (int(xs.mean()) - size // 2, int(ys.mean()) - size // 2, size)
    x, y, size = roi
    if (size <= 0 or x < 0 or y < 0 or x + size > expected_shape[1] or y + size > expected_shape[0]
            or xs.min() < x or xs.max() >= x + size or ys.min() < y or ys.max() >= y + size):
        raise SystemExit("Fixed ROI must lie in the frame and fully contain the hole mask")
    hole = crop400(mask.astype(np.uint8) * 255, roi) > 0
    guidance_hole = None
    if args.guidance_erode_px:
        r = args.guidance_erode_px
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        inner = cv.erode(mask.astype(np.uint8) * 255, kernel)
        guidance_hole = crop400(inner, roi) > 0
        if not guidance_hole.any():
            raise SystemExit("Inner guidance mask is empty")

    kinect.initialize_libraries(track_body=False)
    cfg = kinect.default_configuration
    cfg.color_format = kinect.K4A_IMAGE_FORMAT_COLOR_BGRA32
    cfg.color_resolution = (kinect.K4A_COLOR_RESOLUTION_3072P if high_resolution
                            else kinect.K4A_COLOR_RESOLUTION_720P)
    cfg.depth_mode = (kinect.K4A_DEPTH_MODE_OFF if high_resolution
                      else kinect.K4A_DEPTH_MODE_WFOV_2X2BINNED)
    cfg.camera_fps = kinect.K4A_FRAMES_PER_SECOND_15
    camera = kinect.start_device(config=cfg)
    preview = None
    try:
        if args.preview or args.record_preview:
            display_roi = hole_centered_preview_roi((xs.mean(), ys.mean()), roi, expected_shape)
            preview = Preview(args.record_preview, display_roi=display_roi)
        with ExitStack() as stack:
            connection = None
            if args.observe_on:
                server = stack.enter_context(socket.socket())
                server.bind((args.observe_on, 5005))
                server.listen(1)
                server.settimeout(20)
                connection = stack.enter_context(server.accept()[0])
                connection.settimeout(3)
            stream_observations(camera, background, hole, roi, args.frames, connection, preview,
                                median_frames=args.median_frames,
                                native_hole=mask if high_resolution else None,
                                guidance_hole=guidance_hole, raw_hole_guidance=args.raw_hole_guidance,
                                view_image_axis=args.view_image_axis)
    finally:
        camera.close()
        if preview is not None:
            preview.close()


def stream_observations(camera, background, hole, roi, count, connection, preview=None, *,
                        median_frames=1, native_hole=None, guidance_hole=None, raw_hole_guidance=False,
                        view_image_axis=None):
    crops = []
    profile_crops = []
    if native_hole is not None:
        from franka_profile_score import bottom_profile, profile_score, peg_bottom_band

        # Keep the original 370 x 390 native-pixel sampling window, translated
        # with the search ROI when the hole fixture has been repositioned.
        rx, ry, _ = roi
        px, py = rx - 13, ry - 154
        if px < 0 or py < 0 or px + 370 > native_hole.shape[1] or py + 390 > native_hole.shape[0]:
            raise RuntimeError("Profile ROI lies outside the color frame")
        hy, hx = np.nonzero(native_hole)
        if (hx.min() < px or hx.max() >= px + 370 or hy.min() < py or hy.max() >= py + 390):
            raise RuntimeError("Profile ROI does not contain the complete hole mask")
        profile_slice = np.s_[py:py+390, px:px+370]
        reference = bottom_profile(native_hole[profile_slice])
        reference_position = bottom_profile(native_hole[profile_slice], centered=False)
    x, y, size = roi
    for i in range(count * median_frames + 4):
        ok, frame = camera.update().get_color_image()
        if not ok or i < 4:
            continue
        bgr = frame[..., :3]
        if native_hole is not None:
            profile_crops.append(bgr[profile_slice].copy())
        mask = None
        if median_frames > 1:
            crops.append(bgr[y:y + size, x:x + size].copy())
            if len(crops) < median_frames:
                continue
            mask = orange_crop_mask(np.median(crops, axis=0))
            crops.clear()
        message, shaft_pixels, rotation = observe(background, bgr, hole, roi, include_rotation=True,
                                                   preview=preview, orange_mask=mask,
                                                   intersection_guidance=native_hole is not None,
                                                   guidance_hole=guidance_hole,
                                                   raw_hole_guidance=raw_hole_guidance,
                                                   view_image_axis=view_image_axis)
        if native_hole is not None:
            if rotation is not None:
                color = orange_crop_mask(np.median(profile_crops, axis=0))
                contours, _ = cv.findContours(color, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                contour = peg_bottom_contour(contours)
                if contour is not None:
                    peg = np.zeros_like(color)
                    cv.drawContours(peg, [contour], -1, 1, cv.FILLED)
                    peg = cv.resize(peg, (370, 390), interpolation=cv.INTER_NEAREST)
                    peg = peg_bottom_band(peg, native_hole[profile_slice])
                    comparison = profile_score(reference, bottom_profile(peg))
                    if comparison is not None:
                        rotation["profile_score_px"], rotation["profile_coverage"] = comparison
                        peg_position = bottom_profile(peg, centered=False)
                        if (rotation["overlap"] > .8 and comparison[1] >= .85
                                and reference_position is not None and peg_position is not None):
                            offset = (reference_position.mean(axis=0) - peg_position.mean(axis=0)) * (400 / size)
                            rotation["bottom_dx_px"], rotation["bottom_dy_px"] = map(float, offset)
            profile_crops.clear()
        line = json.dumps({"candidate": message, "shaft_pixels": shaft_pixels,
                           "rotation": rotation, "mask_frames": median_frames,
                           "profile_spin": native_hole is not None})
        if not preview or connection:
            print(line)
        if preview and preview.closed:
            break
        if connection:
            connection.sendall((line + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
