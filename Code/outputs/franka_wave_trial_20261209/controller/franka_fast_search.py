"""Short-horizon search helpers for the verified 2026-12-11 camera setup."""
import math
import numpy as np

# Local differential image/planar motion map, fitted independently from the
# first 18 verified pre-coarse samples of the 0.2 and 0.3 degree Group 3 runs.
# Their RMS residuals were 0.483 and 0.447 working pixels respectively.
# Rows: working image (u,v), columns: base-world (+X,+Y) in mm.
WAVE_JACOBIAN = np.array([[-.5910, 7.2021], [3.6121, -.0568]])
VIEW_TRANSVERSE_TOLERANCE_MM = .30
INTERSECTION_CENTROID_DEADBAND_PX = .25
MAX_PEG_BOTTOM_ABOVE_HOLE_PX = 3.
BOTTOM_EDGE_DEADBAND_PX = .5
SURFACE_X_START_GAP_PX = 3.
VIEW_SEARCH_STEP_MM = .20
REVIEWED_CAMERA_ROTATION = np.array([
    [.025671559637461056,.35143242136865144,-.9358612206073863],
    [.9995484078080297,-.02365049641340648,.018537380285059458],
    [-.015618946002011313,-.935914476450902,-.3518808623602883]])
REVIEWED_CAMERA_POSITION = np.array([.8881119476059821,.0780032193468983,.176516165459666])


def _uses_reviewed_camera(calibration):
    t = np.asarray(calibration.get("T_base_from_camera"),dtype=float)
    return (t.shape == (4,4) and np.isfinite(t).all()
            and np.linalg.norm(t[:3,:3]-REVIEWED_CAMERA_ROTATION) <= .015
            and np.linalg.norm(t[:3,3]-REVIEWED_CAMERA_POSITION) <= .005)


def calibrated_fast_approach(metric, calibration):
    """Full-centroid approach far from the hole; None means legacy fallback."""
    if not _uses_reviewed_camera(calibration):
        return None
    e = np.asarray([metric.get("centroid_dx_px",math.nan),
                    metric.get("centroid_dy_px",math.nan)],dtype=float)
    if not np.isfinite(e).all() or np.linalg.norm(e)<14.:
        return None
    raw = .85*np.linalg.solve(WAVE_JACOBIAN,e)
    n = np.linalg.norm(raw)
    if n < 1.:
        return None
    delta = raw*min(1.,8.5/n)
    speed = .0019 if n>=4. else .0014
    return np.r_[delta,0.],speed


def profile_value(metric):
    e,c = metric.get("profile_score_px"),metric.get("profile_coverage")
    if (e is None or c is None or not math.isfinite(e) or not math.isfinite(c)
            or e<0. or not .70<=c<=1.):
        return None
    return float(e),float(c)


def _intersection_gain(occupancy):
    return .65 / max(.15, 1. - occupancy)


def calibrated_near_centroid_step(metric, calibration):
    """Map the intersection centroid into XY without using the Rz score."""
    if not _uses_reviewed_camera(calibration):
        return None
    occupancy = metric.get("guidance_overlap")
    if occupancy is None or not 0. < occupancy <= 1.:
        return None
    error = np.asarray([metric.get("intersection_dx_px"),
                        metric.get("intersection_dy_px")], dtype=float)
    if not np.isfinite(error).all():
        return None
    if np.linalg.norm(error) <= INTERSECTION_CENTROID_DEADBAND_PX:
        return np.zeros(2)
    # Amplify partial overlap without turning a one-pixel mask change into
    # a full-size step near saturation.
    delta = _intersection_gain(occupancy) * np.linalg.solve(WAVE_JACOBIAN, error)
    bound_mm = .20 if occupancy >= .95 else .60
    return delta * min(1., bound_mm / np.linalg.norm(delta))


def visual_search_delta(metric, calibration, *, use_intersection=True):
    """Plan up to 3 mm for coarse alignment or 0.3–0.6 mm for fine alignment."""
    if use_intersection and metric.get("intersection_dx_px") is not None:
        delta = calibrated_near_centroid_step(metric, calibration)
        if delta is None or not np.any(delta):
            return delta
        return delta * max(1., .30 / np.linalg.norm(delta))
    if not _uses_reviewed_camera(calibration):
        return None
    error = np.asarray([metric.get("centroid_dx_px"), metric.get("centroid_dy_px")], dtype=float)
    if not np.isfinite(error).all():
        return None
    delta = .85 * np.linalg.solve(WAVE_JACOBIAN, error)
    return delta * min(1., 3. / max(np.linalg.norm(delta), 1e-9))


def view_axis_toward_camera(calibration):
    """Unit vector in the hole plane pointing toward the camera."""
    axis = np.asarray(calibration["T_base_from_camera"], dtype=float)[:2, 2]
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < .1:
        raise RuntimeError("Camera view axis has no usable projection onto the hole plane")
    return -axis / length


def view_transverse_error_mm(metric, calibration, *, scale_partial_overlap=False):
    """Estimate the alignment error across the projected camera direction."""
    if not _uses_reviewed_camera(calibration):
        return None
    axis = view_axis_toward_camera(calibration)
    transverse = np.array([-axis[1], axis[0]])
    # When the opening is completely covered the intersection centroid
    # equals the opening centroid. Use the visible bottom profiles then.
    occupancy = metric.get("guidance_overlap")
    source = "bottom" if occupancy == 1. else "intersection"
    error = np.asarray([metric.get(f"{source}_dx_px"), metric.get(f"{source}_dy_px")], dtype=float)
    if not np.isfinite(error).all():
        return None
    transverse_error = float(transverse @ np.linalg.solve(WAVE_JACOBIAN, error))
    if scale_partial_overlap and occupancy is not None and 0. < occupancy < 1.:
        transverse_error *= _intersection_gain(occupancy)
    return transverse_error


def bottom_edge_search_step(metric, calibration, *, surface_x_probe=False):
    """Align Y, then move along the view direction to match the bottom rows."""
    gap_field = "lowest_row_gap_px" if surface_x_probe else "bottom_row_gap_px"
    gap = metric.get(gap_field)
    if gap is None or not math.isfinite(gap):
        return None
    if not surface_x_probe and gap < -MAX_PEG_BOTTOM_ABOVE_HOLE_PX:
        return None
    transverse_error = view_transverse_error_mm(metric, calibration)
    if transverse_error is None:
        return None
    axis = view_axis_toward_camera(calibration)
    if abs(transverse_error) > VIEW_TRANSVERSE_TOLERANCE_MM:
        step = float(np.clip(transverse_error, -.60, .60)) * np.array([-axis[1], axis[0]])
        return "transverse", step, transverse_error
    gap_error = gap - SURFACE_X_START_GAP_PX if surface_x_probe else gap
    if abs(gap_error) <= BOTTOM_EDGE_DEADBAND_PX:
        return "aligned", np.zeros(2), transverse_error
    rows_per_mm = float(WAVE_JACOBIAN[1] @ axis)
    step = float(np.clip(gap_error / rows_per_mm, -VIEW_SEARCH_STEP_MM, VIEW_SEARCH_STEP_MM))
    return ("away" if step > 0. else "toward"), -step * axis, transverse_error


def view_image_axis(calibration):
    """Projected direction and pixel scale in the calibrated working image."""
    if not _uses_reviewed_camera(calibration):
        raise RuntimeError("No working-image calibration for the camera pose")
    image_axis = WAVE_JACOBIAN @ view_axis_toward_camera(calibration)
    return image_axis / np.linalg.norm(image_axis)


def view_axis_waypoints(calibration):
    """Sample both sides of the original aligned point, returning to it."""
    axis = -view_axis_toward_camera(calibration)
    offsets = np.array([0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0,
                        -1, -2, -3, -4, -5, -4, -3, -2, -1, 0])
    return .20 * offsets[:, None] * axis


class NearMouthProgress:
    """Track actual XY and depth across search cycles, including no-ops."""

    def reset(self):
        self.xy_anchor = None
        self.best_depth_mm = None
        self.stationary_cycles = 0
        self.no_depth_cycles = 0

    def __init__(self):
        self.reset()

    def observe(self, xy, depth_mm):
        if self.best_depth_mm is None or depth_mm >= self.best_depth_mm + .15:
            self.reset()
            self.best_depth_mm = depth_mm
        else:
            self.no_depth_cycles += 1
        if self.xy_anchor is None or np.linalg.norm(xy - self.xy_anchor) >= .00008:
            self.xy_anchor = xy.copy()
            self.stationary_cycles = 0
        else:
            self.stationary_cycles += 1
        return self.stationary_cycles >= 8 or self.no_depth_cycles >= 16


class LocalProfileTracker:
    """Choose one physical probe per opportunity; keep or restore by contour score."""
    def __init__(self):
        self.direction=1
        self.rejected=set()
        self.xy_anchor=None

    def reset(self):
        self.rejected.clear()
        self.xy_anchor=None

    def choose(self, xy):
        xy=np.asarray(xy,dtype=float)
        if self.xy_anchor is None or np.linalg.norm(xy-self.xy_anchor)>=.00025:
            self.rejected.clear()
            self.xy_anchor=xy.copy()
        for sign in (self.direction,-self.direction):
            if sign not in self.rejected:
                return sign
        return None

    def result(self, sign, baseline, trial):
        """Retain meaningful contour improvement, not noise or low coverage."""
        good = (trial is not None and trial[1]>=baseline[1]-.08
                and (trial[0]<baseline[0]-.06 or
                     (trial[0]<=baseline[0] and trial[1]>baseline[1]+.05)))
        if good:
            self.direction=sign
            self.rejected.clear()
        else:
            self.rejected.add(sign)
            self.direction=-sign
        return good


class PartialEntryRecheck:
    """Revisit Rz only after sustained partial engagement without progress."""
    def __init__(self, *, cycles=12, budget=3):
        self.cycles=cycles
        self.budget=budget
        self.best_depth=None
        self.stalled=0
        self.used=0

    def observe(self,depth_mm,near):
        if not near or not .35<depth_mm<1.38:
            self.stalled=0
            return False
        if self.best_depth is None or depth_mm>=self.best_depth+.15:
            self.best_depth=depth_mm
            self.stalled=0
        else:
            self.stalled+=1
        if self.stalled>=self.cycles and self.used<self.budget:
            self.used+=1
            self.stalled=0
            return True
        return False
