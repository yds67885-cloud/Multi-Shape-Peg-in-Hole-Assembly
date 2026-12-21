"""One force-supervised FB-TA angular command, retained across interruptions."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


def peg_axis_error_rad(goal_rotation, measured_rotation):
    """Shortest pointing-direction rotation; ignore twist around the peg."""
    goal=np.asarray(goal_rotation,dtype=float)[:,2]
    actual=np.asarray(measured_rotation,dtype=float)[:,2]
    goal=goal/np.linalg.norm(goal)
    actual=actual/np.linalg.norm(actual)
    cross=np.cross(actual,goal)
    n=float(np.linalg.norm(cross))
    dot=float(np.clip(np.dot(actual,goal),-1.,1.))
    if n<1e-12:
        if dot<0.:
            raise ValueError("Opposed peg axes")
        return np.zeros(3)
    return cross*(np.arctan2(n,dot)/n)

@dataclass
class FbtaMotion:
    action: int
    start_depth_mm: float
    mx: float
    my: float
    before: np.ndarray
    rotation: np.ndarray
    tilt_only: bool = True
    attempts: int = 0
    best_remaining_deg: float = float("inf")
    no_progress_attempts: int = 0

    @classmethod
    def create(cls, action, depth_mm, mx, my, before, target, *, tilt_only=True):
        return cls(action, float(depth_mm), float(mx), float(my),
                   np.asarray(before).copy(), np.asarray(target[:3,:3]).copy(),tilt_only=tilt_only)

    def target_at(self, pose):
        p = np.asarray(pose).copy()
        p[:3,:3] = self.rotation
        return p

    def advanced(self, depth_mm, tolerance_mm=.12):
        return depth_mm <= self.start_depth_mm - tolerance_mm

    def angle_error_deg(self, pose):
        if self.tilt_only:
            return np.degrees(np.linalg.norm(peg_axis_error_rad(self.rotation,pose[:3,:3])))
        return self.full_orientation_error_deg(pose)

    def full_orientation_error_deg(self, pose):
        return np.degrees(Rotation.from_matrix(self.rotation @ pose[:3,:3].T).magnitude())

    def applied_tilt_deg(self, pose):
        """Measured tilt projected onto the requested peg-axis rotation."""
        initial = self.before[:3, :3]
        requested = peg_axis_error_rad(self.rotation, initial)
        actual = peg_axis_error_rad(pose[:3, :3], initial)
        return float(np.degrees(np.dot(actual, requested) / max(np.linalg.norm(requested), 1e-12)))

    def note_incomplete(self, measured_pose, *, progress_deg=.01):
        """Count a failed resume without treating it as a completed action."""
        if not np.isfinite(self.best_remaining_deg):
            self.best_remaining_deg = self.angle_error_deg(self.before)
        remaining = self.angle_error_deg(measured_pose)
        if remaining <= self.best_remaining_deg - progress_deg:
            self.best_remaining_deg = remaining
            self.no_progress_attempts = 0
        else:
            self.no_progress_attempts += 1
        return remaining
