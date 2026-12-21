"""Decision loop for the first trial, driven by settled observations."""

from franka_fbta_observe import trial_force_event, wrench_control_frames
from franka_trial_stage import TrialStage
from franka_trial_targets import spin_command

SEARCH_DEPTH_MM = 1.5
VELOCITY_DEPTH_TOLERANCE_MM = .12


class FirstTrialLoop:
    def __init__(self, config, aligned_rotation):
        self.config = config
        self.aligned = aligned_rotation
        self.stage = TrialStage()
        self.coarse_done = False
        self.search_steps = 0

    def cycle(self, pose, compensated_sensor, observation, progress, *, force_current):
        stage = self.stage.phase
        if not force_current or compensated_sensor is None:
            return self._force_event("stop_stale_force")
        base, fbta = wrench_control_frames(compensated_sensor, pose[:3, :3], self.aligned)
        event = trial_force_event(
            base, sensor_fz_n=compensated_sensor[2],
            seeking_surface=stage == "seeking_surface",
            contact_fz_n=self.config["surface_contact_axial_fz_N"],
            release_n=self.config["sctc_release_threshold_N"],
        )
        if event != "continue":
            result = self._force_event(event)
            if result and result.get("intent") == "sctc_release":
                result["force_base"] = base
            return result
        if stage == "seeking_surface":
            return {"intent": "touch_step", "dz_mm": -0.1}
        if stage == "inserting":
            return {"intent": "fbta_cycle", "wrench": fbta, "depth_mm": progress[2]}
        if stage != "search" or not self.stage.search_enabled:
            return None

        dx, dy, dz = progress
        depth_tolerance = VELOCITY_DEPTH_TOLERANCE_MM if self.config.get("velocity_search") else 0.
        if self.coarse_done and dz <= -SEARCH_DEPTH_MM + depth_tolerance + 1e-9:
            return self.stage.on_vision({"signal": "done"}, True)
        if abs(dx) >= 50 or abs(dy) >= 50 or self.search_steps >= 500:
            return self._force_event("stop_search_limit")
        if not observation or not observation.get("rotation"):
            return None
        rotation = observation["rotation"]
        error_px = rotation.get("centroid_error_px")
        coarse_limit_px = self.config.get("coarse_centroid_max_px", 12.)
        near_for_coarse = error_px is not None and 0 <= error_px <= coarse_limit_px
        if (self.config.get("fast_search") and self.config.get("near_mouth_profile_alignment")
                and observation.get("profile_spin")):
            self.search_steps += 1
            if (not self.coarse_done and near_for_coarse
                    and rotation.get("profile_score_px") is not None and abs(compensated_sensor[5]) < .2):
                return {"intent": "coarse_scan"}
            return {"intent": "visual_search",
                    "profile_spin": self.coarse_done and near_for_coarse and abs(compensated_sensor[5]) < .2}
        profile_ready = (observation.get("profile_spin") and rotation.get("overlap", 0.) >= .80
                         and rotation.get("profile_score_px") is not None
                         and rotation.get("profile_coverage", 0.) >= .50)
        if not self.coarse_done and (rotation["coarse_ready"] or profile_ready) and near_for_coarse:
            return {"intent": "coarse_scan"}
        if (not self.coarse_done and rotation.get("intersection_dx_px") is not None
                and (observation.get("candidate") or {}).get("move_cmd") == "probe_base_minus_x"):
            return {"intent": "centroid_step", "centroid": observation["candidate"]}
        if self.coarse_done:
            if observation.get("profile_spin"):
                candidate = observation.get("candidate")
                if candidate and rotation.get("intersection_dx_px") is not None:
                    self.search_steps += 1
                    return {"intent": "search_update", "centroid": candidate,
                            "profile_spin": rotation["overlap"] > .65 and abs(compensated_sensor[5]) < .2}
                if rotation["overlap"] > .65 and abs(compensated_sensor[5]) < .2:
                    return {"intent": "search_update", "profile_spin": True,
                            "centroid": observation.get("candidate")}
                return self.stage.on_vision(observation.get("candidate") or {}, True)
            command = spin_command(rotation["contour_diff"], rotation["overlap"])
            if command and abs(compensated_sensor[5]) < 0.2:
                # Return both intents so the executor can interleave them and
                # recompute forces/vision after each settled move.
                self.search_steps += 1
                return {"intent": "search_update", "spin": command,
                        "centroid": observation.get("candidate")}
        self.search_steps += bool(observation.get("candidate"))
        return self.stage.on_vision(observation.get("candidate") or {}, True)

    def _force_event(self, event):
        output = self.stage.on_force(event)
        return {"intent": "stop", "reason": event} if event.startswith("stop_") else output
