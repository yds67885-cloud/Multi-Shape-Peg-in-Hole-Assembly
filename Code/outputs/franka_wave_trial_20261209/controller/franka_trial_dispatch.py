"""Dispatch first-trial actions through the persistent Franka pose servo."""

import numpy as np

from franka_trial_targets import (
    centroid_translation_mm, fbta_tilt_target, release_target, spin_target,
    translation_target,
)


class TrialDispatch:
    def __init__(self, servo):
        self.servo = servo
        self.model_seq = 0
        self.safety_seq = 0

    def stop(self, reason):
        return self.servo.stop(reason)

    def translation(self, measured, command, step, camera_x, camera_y):
        delta = centroid_translation_mm(command, step, camera_x, camera_y)
        return self._submit(translation_target(measured, delta), use_rotation=False)

    def spin(self, measured, command, applied_angle, mz):
        return self._submit(spin_target(measured, command, applied_angle, mz))

    def fbta(self, measured, action, depth_mm):
        return self._submit(fbta_tilt_target(measured, action, depth_mm))

    def release(self, measured, base_force, threshold):
        target = release_target(measured, base_force, threshold)
        if target is None:
            return None
        self.safety_seq += 1
        return self.servo.safety_override(target[:3, 3].tolist(), self.safety_seq)

    def _submit(self, target, use_rotation=True):
        if target is None:
            return None
        self.model_seq += 1
        rotation = target[:3, :3].tolist() if use_rotation else None
        position = np.asarray(target[:3, 3], dtype=float).tolist()
        return self.servo.set_model_target(position, self.model_seq, rotation=rotation)
