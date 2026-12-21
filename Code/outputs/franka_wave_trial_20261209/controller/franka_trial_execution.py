"""Execute decisions from the first-trial loop, one settled move at a time."""

import numpy as np

from franka_scan_execute import execute_coarse_scan
from franka_trial_targets import translation_target


class TrialExecution:
    def __init__(self, loop, dispatch, move_and_settle, observe_after, read_wrench, *,
                 read_pose, recover_force, read_joints=None, wrist_move=None):
        self.loop = loop
        self.dispatch = dispatch
        self.move_and_settle = move_and_settle
        self.observe_after = observe_after
        self.read_wrench = read_wrench
        self.read_pose = read_pose
        self.recover_force = recover_force
        self.read_joints = read_joints
        self.wrist_move = wrist_move
        self.spin_deg = 0

    def apply(self, request, pose, *, camera_tangents, move_step, mz, action=None):
        if not request:
            return None
        intent = request.get("intent")
        if intent == "stop":
            return self.dispatch.stop(request["reason"])
        if intent == "touch_step":
            goal = translation_target(pose, (0, 0, request["dz_mm"]))
            return self.move_and_settle(goal)
        if intent == "sctc_release":
            return self.dispatch.release(
                pose, request["force_base"], self.loop.config["sctc_release_threshold_N"]
            )
        if intent == "coarse_scan":
            result = execute_coarse_scan(
                pose, self.move_and_settle, self.observe_after, self.read_wrench,
                read_pose=self.read_pose, recover_force=self.recover_force,
                coarse_stride=self.loop.config.get("coarse_stride", 1),
                coarse_seed_deg=self.loop.config.get("coarse_seed_deg"),
                scan_rotation=request.get("scan_rotation"),
                full_circle=self.loop.config.get("coarse_full_circle", False),
                profile_range_deg=self.loop.config.get("coarse_profile_range_deg"),
                adaptive_near_zero=self.loop.config.get("coarse_adaptive_near_zero",False),
                read_joints=self.read_joints,
                wrist_move=self.wrist_move if self.loop.config.get("coarse_wrist_only") else None,
                wrist_stride_deg=self.loop.config.get("coarse_wrist_stride_deg",10.),
                profile_tie_px=.15 if self.loop.config.get("surface_x_probe") else 0.,
            )
            self.spin_deg = result["best_angle_deg"]
            self.loop.coarse_done = True
            # Surface must be reacquired before further visual search.
            self.loop.stage.phase = "seeking_surface"
            return result
        if intent == "search_update":
            command = request["spin"]
            proposed = self.spin_deg + (1 if command == "rotate_add" else -1)
            result = self.dispatch.spin(pose, command, self.spin_deg, mz)
            if result is not None:
                if not result.get("dropped_due_safety", False):
                    self.spin_deg = proposed
                return result
            # If spin is limited, a usable centroid step may still proceed.
            candidate = request.get("centroid")
            if not candidate:
                return None
            request = {"intent": "centroid_step", "move_cmd": candidate["move_cmd"]}
            intent = request["intent"]
        if intent == "centroid_step":
            return self.dispatch.translation(pose, request["move_cmd"], move_step,
                                             *camera_tangents)
        if intent == "fbta_cycle":
            if action is None:
                raise RuntimeError("Missing original FB-TA policy result")
            if action == 0:
                return self.dispatch.stop("fbta_complete")
            return self.dispatch.fbta(pose, action, request["depth_mm"])
        if intent == "start_fbta" or "signal" in request:
            return request
        raise ValueError(f"Unsupported trial intent: {intent!r}")
