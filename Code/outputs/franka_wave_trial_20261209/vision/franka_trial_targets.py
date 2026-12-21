"""Convert first-trial controller intent to Franka Cartesian pose targets."""

import math

import numpy as np

from franka_fbta_observe import angle_step, legacy_release_step_mm


def first_trial_target(reference_pose, config):
    if reference_pose is None:
        raise ValueError("Measured aligned hover pose is required")
    if config["trial_indices"] != [1] or config["rotation_offset_deg"] != [0, 0, 0]:
        raise ValueError("Expected the approved first-trial position-only offset")
    target = np.array(reference_pose, dtype=float, copy=True)
    if target.shape != (4, 4) or not np.isfinite(target).all():
        raise ValueError("Invalid measured pose")
    target[:3, 3] += np.asarray(config["translation_offset_mm"]) / 1000
    return target


def centroid_translation_mm(command, move_step, camera_x_tangent, camera_y_tangent):
    x = np.asarray(camera_x_tangent, dtype=float)
    y = np.asarray(camera_y_tangent, dtype=float)
    words = set(command.split(","))
    return 0.1 * move_step * (
        (int("d" in words) - int("a" in words)) * x
        + (int("s" in words) - int("w" in words)) * y
    )


def translation_target(pose, delta_mm):
    result = np.array(pose, dtype=float, copy=True)
    result[:3, 3] += np.asarray(delta_mm, dtype=float) / 1000
    return result


def release_target(pose, base_force, threshold_n):
    delta = legacy_release_step_mm(base_force, threshold_n)
    return translation_target(pose, delta) if any(delta) else None


def fbta_tilt_target(pose, action, depth_mm):
    step = angle_step(action, depth_mm)
    if step is None:
        return None
    a, b = map(math.radians, step)
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    rx = np.array([[1,0,0], [0,ca,-sa], [0,sa,ca]])
    ry = np.array([[cb,0,sb], [0,1,0], [-sb,0,cb]])
    result = np.array(pose, dtype=float, copy=True)
    result[:3,:3] = ry @ rx @ result[:3,:3]
    return result


def spin_target(pose, command, applied_spin_deg, mz, *, limit_deg=15):
    """Plan one tool-axis spin subject to wrench and optional angle limits."""
    if command not in ("rotate_add", "rotate_dec"):
        raise ValueError("Unknown spin command")
    if not math.isfinite(mz) or abs(mz) >= 0.2:
        return None
    step = 1 if command == "rotate_add" else -1
    if limit_deg is not None and abs(applied_spin_deg + step) > limit_deg:
        return None
    a = math.radians(step)
    c, s = math.cos(a), math.sin(a)
    local_spin = np.array([[c,-s,0], [s,c,0], [0,0,1]])
    target = np.array(pose, dtype=float, copy=True)
    target[:3,:3] = target[:3,:3] @ local_spin
    return target


def spin_command(contour_diff, overlap):
    """Select the legacy visual correction only when masks sufficiently overlap."""
    if contour_diff is None or not math.isfinite(contour_diff) or overlap <= 0.65:
        return None
    if contour_diff == 0:
        return None
    return "rotate_dec" if contour_diff > 0 else "rotate_add"
