"""Motion-free helpers for validating the legacy FB-TA adapter."""

import math
import time


AXES = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
ANGLE_STEPS = (
    (-0.1, 0.0), (0.0, -0.1), (0.1, 0.0), (0.0, 0.1),
    (-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1),
)


def angle_step(suggestion, depth_mm):
    """Translate a legacy action number while handling its terminal sentinel."""
    if suggestion == 0:
        return None
    if not 1 <= suggestion <= len(ANGLE_STEPS):
        raise ValueError("Invalid FB-TA action")
    factor = 2 if depth_mm >= -5.0 else 1
    a, b = ANGLE_STEPS[suggestion - 1]
    return a * factor, b * factor


class ForceStream:
    """Retain the most recent contiguous force frame for offline checks."""

    def __init__(self):
        self.sequence = None
        self.sample = None
        self.received = None

    def accept(self, record, now=None):
        seq = record["seq"]
        values = tuple(float(record[axis]) for axis in AXES)
        if not isinstance(seq, int) or not 0 <= seq < 65536 or not all(map(math.isfinite, values)):
            self.disconnect()
            raise ValueError("Invalid SRI frame")
        if self.sequence is not None and (seq - self.sequence) % 65536 != 1:
            self.disconnect()
            raise ValueError("SRI sequence discontinuity")
        self.sequence = seq
        self.sample = values
        self.received = time.monotonic() if now is None else now

    def latest(self, max_age_s, now=None):
        now = time.monotonic() if now is None else now
        if self.received is None or now - self.received >= max_age_s:
            return None
        return self.sample

    def disconnect(self):
        self.sequence = self.sample = self.received = None


def trial_force_event(force_base, *, sensor_fz_n, seeking_surface, contact_fz_n, release_n):
    """Classify a compensated sample supplied in the verified base frame."""
    if force_base is None:
        return "stop_stale_force"
    fx, fy, fz = force_base[:3]
    if not all(map(math.isfinite, (fx, fy, fz, sensor_fz_n))):
        return "stop_invalid_force"
    peak = max(abs(fx), abs(fy), abs(fz))
    if peak >= 10.0:
        return "stop_hard_force"
    if peak > release_n:
        return "sctc_release"
    if seeking_surface and sensor_fz_n <= contact_fz_n:
        return "axis_touch_hole_face"
    return "continue"



def legacy_aligned_force_to_base(force_sensor):
    """Use the historical axis map at its verified, aligned tool attitude."""
    fx, fy, fz = force_sensor[:3]
    return fy, fx, -fz


def legacy_release_step_mm(force_base, release_n):
    """Return one historical SCTC step after the release event is selected."""
    return tuple(math.copysign(0.1, f) if abs(f) > release_n else 0.0
                 for f in force_base[:3])


def rotate_aligned_wrench(force_torque_sensor, rotation_base_from_ee,
                          rotation_base_from_ee_aligned):
    """Rotate the SRI wrench about the sensor origin using the aligned axis map."""
    import numpy as np

    sensor = np.asarray(force_torque_sensor, dtype=float).reshape(2, 3)
    current = np.asarray(rotation_base_from_ee, dtype=float).reshape(3, 3)
    aligned = np.asarray(rotation_base_from_ee_aligned, dtype=float).reshape(3, 3)
    axis_map = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    mapped = current @ aligned.T @ axis_map
    return tuple((sensor @ mapped.T).ravel())


def wrench_control_frames(compensated_sensor, rotation_base_from_ee,
                          rotation_base_from_ee_aligned):
    """Return the same sensor-origin wrench in base and aligned FB-TA axes."""
    import numpy as np

    base = rotate_aligned_wrench(
        compensated_sensor, rotation_base_from_ee, rotation_base_from_ee_aligned
    )
    # Invert the aligned sensor-to-base axis map to retain the original
    # FB-TA axis convention while compensating for tool rotation.
    fx, fy, fz, mx, my, mz = base
    fbta = (fy, fx, -fz, my, mx, -mz)
    return base, fbta
