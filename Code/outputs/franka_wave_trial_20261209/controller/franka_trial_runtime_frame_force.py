"""Franka-side runtime for the single-trial controller."""
import json
import math
import os
import socket
import time
from contextlib import nullcontext

import numpy as np

from franka_fbta_observe import (trial_force_event, wrench_control_frames,
                                fbta_absolute_tilt_deg, fbta_axis_limit_exceeded, surface_contact_velocity,
                                near_low_pressure_velocity, fbta_axial_pressure_velocity)
from franka_fbta_policy import FbtaPolicy
from franka_fbta_motion import FbtaMotion, peg_axis_error_rad
from franka_force_supervisor import TrackingForceGate
from franka_near_direction import NearDirectionGuard
from franka_fast_search import (calibrated_fast_approach, calibrated_near_centroid_step,
                               LocalProfileTracker, NearMouthProgress, profile_value, PartialEntryRecheck,
                               bottom_edge_search_step, visual_search_delta, view_axis_waypoints,
                               view_transverse_error_mm, INTERSECTION_CENTROID_DEADBAND_PX)
from franka_local_motion import (sensor_axes_in_base, lateral_components, fbta_moments_in_tilt_axes,
                                 local_tangent_from_base_xy, local_axial_from_world_z,
                                 segmented_surface_command)
from franka_first_trial_loop import FirstTrialLoop, SEARCH_DEPTH_MM, VELOCITY_DEPTH_TOLERANCE_MM
from franka_trial_dispatch import TrialDispatch
from franka_trial_execution import TrialExecution
from franka_trial_inputs import TrialInputs
from franka_trial_targets import translation_target, insertion_axial_target, near_mouth_spiral_points
from franka_velocity_search import VelocitySkillEnded


SEARCH_LATERAL_FORCE_N = 2.
INSERTION_LATERAL_FORCE_N = 3.
INSERTION_LATERAL_STEP_MM = .05
INSERTION_LATERAL_SETTLE_M = .0000125
INSERTION_LATERAL_SPEED_MPS = .00015
# A relief that has already started uses a small hysteresis before stopping.
INSERTION_RELIEF_CLEAR_N = 2.7
INSERTION_RELIEF_STABLE_SAMPLES = 5
INSERTION_AXIAL_PRESSURE_N = 3.
INSERTION_RELIEF_RETRY_LIMIT = 30
INSERTION_RELIEF_ATTEMPT_LIMIT = 60
WITHDRAWAL_RELIEF_RETRY_LIMIT = 10
WITHDRAWAL_RELIEF_ATTEMPT_LIMIT = 20
INSERTION_RELIEF_MEASURED_MIN_MM = .01
FBTA_STABLE_CONTACT_FRAMES = 5
FBTA_MIN_MEASURED_TILT_DEG = .01
FBTA_TILT_SETTLE_DEG = .025
FBTA_SINGLE_ROTATION_S = 1.5
FBTA_MAX_NO_PROGRESS_ATTEMPTS = 10
FBTA_VELOCITY_RENEW_S = 75.  # proactive renewal at an action boundary
FBTA_PRESSURE_FINE_TRAVEL_M = .00065
FBTA_MAX_AXIS_TILT_DEG = 6.0
FINE_POSITION_PASS_TRAVEL_M = .00012
FINE_ZERO_AXIAL_N = .20
FINE_ZERO_LATERAL_N = 1.0
FINE_CLEAR_FRAMES = 5
PROFILE_POSITION_ERROR_PX = 2.
PROFILE_POSITION_OVERLAP = .85
VIEW_AXIS_XY_TOLERANCE_M = .00008
SURFACE_X_PROBE_STEPS = 12
SURFACE_PROBE_STEP_MM = .20
SURFACE_PROBE_Y_TOLERANCE_MM = .15
SURFACE_PROBE_Y_MAX_STEP_MM = .10
SURFACE_PROBE_Y_FRAMES = 3
SURFACE_PROBE_Y_CORRECTIONS = 8
FINE_SPIN_RANGE_DEG = 5.
FINE_SPIN_STEP_DEG = .5
FINE_SCORE_EQUIVALENCE_PX = .15
FINE_COVERAGE_EQUIVALENCE = .05


def profile_centroids_aligned(metric):
    dx, dy = metric.get("intersection_dx_px"), metric.get("intersection_dy_px")
    return (dx is not None and dy is not None
            and math.hypot(dx, dy) <= PROFILE_POSITION_ERROR_PX
            and metric.get("overlap", 0.) >= PROFILE_POSITION_OVERLAP)


# Contour score confidence is independent of projected area overlap.
def profile_rotation_matched(metric):
    error, coverage = metric.get("profile_score_px"), metric.get("profile_coverage")
    return (error is not None and coverage is not None and math.isfinite(error)
            and math.isfinite(coverage) and 0 <= error <= 1.5 and .80 <= coverage <= 1.)


def choose_stable_fine_angle(scores):
    """Use the true minimum measured contour distance; coverage only breaks ties."""
    raw = min(scores, key=lambda row: (row[0], -row[1]))
    return raw, raw


def near_search_window(metric):
    """Shrink translation only close to a highly overlapping aperture."""
    near=(metric.get("overlap",0.)>=.80
          and metric.get("guidance_overlap",0.)>=.90
          and metric.get("centroid_error_px",float("inf"))<=12.)
    return (.00045,.00055) if near else (.0015,.0014)


class ReplanAfterRelease(RuntimeError):
    """The interrupted goal was discarded after successful unloading."""


class ProfilePoseNotSettled(RuntimeError):
    """An angular sample cannot be scored at the requested pose."""


class TrialRuntime:
    def __init__(self, servo, inputs, config, calibration):
        self.servo, self.inputs = servo, inputs
        self.dispatch = TrialDispatch(servo)
        self.loop = FirstTrialLoop(config, np.diag([1., -1., -1.]))
        self.execution = TrialExecution(
            self.loop, self.dispatch, self._coarse_move,
            self._observe_search, self.read_wrench, read_pose=self.pose,
            recover_force=self._wait_for_position_recovery,
            read_joints=self.servo.fa.get_joints,
            wrist_move=self._coarse_wrist_move,
        )
        self.insertion_depth_mm = float(config.get("insertion_depth_mm", 20.))
        if not SEARCH_DEPTH_MM < self.insertion_depth_mm <= 20.:
            raise ValueError("Insertion depth must exceed the search depth and be at most 20 mm")
        self.policy = FbtaPolicy(self.insertion_depth_mm)
        self.fbta_step_deg = float(config.get("fbta_step_deg", .2))
        if self.fbta_step_deg not in (.2,.3):
            raise ValueError("Invalid FB-TA angular step")
        print(f"FB-TA angular step: {self.fbta_step_deg:.1f} deg per active axis",flush=True)
        self.fbta_motion_mode=config.get("fbta_motion_mode","sequential")
        if self.fbta_motion_mode not in ("sequential","concurrent_axial"):
            raise ValueError("Invalid FB-TA motion mode")
        print(f"FB-TA motion mode: {self.fbta_motion_mode}",flush=True)
        self.fbta_use_rotation_pair = config.get("fbta_rotation_pair", False)
        feedback = "rotation_pair" if self.fbta_use_rotation_pair else "stable_contact"
        print(f"FB-TA moment frame: aligned_base; feedback: {feedback}", flush=True)
        self.fbta_pending = None
        self.fbta_no_motion_steps = 0
        self.fbta_last_reached_rotation = None
        self.fbta_command_dispatched = False
        self.fbta_attempt_ticks = []
        self.fbta_pressure_samples = []
        rotation = np.asarray(calibration["T_base_from_camera"])[:3, :3]
        xy = rotation[:2, :2]
        self.tangents = tuple(np.r_[v / np.linalg.norm(v), 0.] for v in xy.T)
        self.zero = None
        self.origin = None
        self.touch_reference = None
        self.touch_latched = False
        self.prefer_spin = True
        self.intersection_started = False
        self.profile_position_pass_pending = False
        self.profile_pending_rotation = None
        self.profile_lift_pending = False
        self.profile_verified = False
        self.fast_search = bool(config.get("fast_search",False))
        self.near_mouth_profile_alignment = bool(config.get("near_mouth_profile_alignment", False))
        self.fast_calibration = calibration
        self.local_profile_ready = False
        self.fast_spin_due = False
        self.surface_x_start_pending = False
        self.local_profile_tracker = LocalProfileTracker()
        self.partial_entry_recheck=PartialEntryRecheck()
        self.fast_profile_rescore=False
        self.initial_fine_deferred = False
        self.profile_mismatch_count = 0
        self.profile_near_stall_cycles = 0
        self.near_mouth_progress = NearMouthProgress()
        self.near_mouth_recovery_attempts = 0
        self.view_axis_search_pose = None
        self.view_axis_searches = 0
        self.profile_stall_rescans = 0
        self.near_spiral_attempts = 0
        self.near_x_seen_minus = False
        self.near_x_cycles = 0
        self.near_x_positive_votes = 0
        self.near_x_recovery_count = 0
        self.entry_descent_active = False
        self.continuous_search = config.get("continuous_search", False)
        self.velocity_search = None
        self.insertion_velocity_prepared = False
        self.insertion_relief_z = None
        self.insertion_relief_steps = 0
        self.insertion_relief_attempts = 0
        self.record = None
        self.search_timing = None
        self.entry_benchmark = config.get("entry_benchmark")
        self.stop_at_entry = config.get("stop_at_entry", bool(self.entry_benchmark))
        self.benchmark_times = {}
        self.benchmark_xy_steps = 0
        self.reactive_updates = 0
        self.reactive_motion_s = 0.
        self.blocked_retry_steps = 0
        self._last_lateral_command = None
        self._blocked_direction = None
        self.near_direction_guard = NearDirectionGuard()
        self._near_force_active = False
        self.near_effective_moves = 0
        self.near_effective_depth = None
        if config.get("velocity_search"):
            from franka_velocity_search import VelocitySearch
            self.velocity_search = VelocitySearch(servo.fa, watchdog_s=config.get("velocity_watchdog_s"))
        self.force_cursor = 0.
        self.tracking_force_gate = None

    def on_force_frame(self, stamp, sequence, sample):
        gate = self.tracking_force_gate
        if gate is not None:
            gate.on_frame(stamp, sequence, sample)

    def pose(self):
        return self.servo.fa.get_pose().matrix

    def wrench(self):
        return 10 * (self.inputs.raw_force() - self.zero)

    def _force_state(self, measured_pose=None, *, defer_sctc=False):
        sensor = self.wrench()
        frames = self.inputs.force_since(self.force_cursor)
        orientation = (self.pose() if measured_pose is None else measured_pose)[:3, :3]
        base, _ = wrench_control_frames(sensor, orientation, self.loop.aligned)
        selected = None
        if frames:
            self.force_cursor = frames[-1][0]
            compensated = 10 * (np.asarray([v for _, v in frames]) - self.zero)
            mapped = np.asarray([wrench_control_frames(v, orientation, self.loop.aligned)[0]
                                 for v in compensated])
            peaks = np.max(np.abs(mapped[:, :3]), axis=1)
            idx = int(np.argmax(peaks))
            if peaks[idx] > self.loop.config["sctc_release_threshold_N"]:
                selected = (compensated[idx], mapped[idx])
        if selected is not None:
            sensor, base = selected
        event = trial_force_event(
            base, sensor_fz_n=sensor[2], seeking_surface=False,
            contact_fz_n=self.loop.config["surface_contact_axial_fz_N"],
            release_n=self.loop.config["sctc_release_threshold_N"],
        )
        if (event == "stop_hard_force" and self.velocity_search is not None
                and self.velocity_search.active and not self.servo.dynamic_active
                and self.loop.config.get("frame_force_tracking")):
            # Match the existing three-frame tracking guard in the velocity
            # unloading branch. A single peak always sends zero immediately.
            event, sensor, base = self._confirm_dynamic_hard_peak(sensor, base)
        if defer_sctc and event == "sctc_release":
            event = "continue"
        if self.loop.stage.phase == "inserting" and not event.startswith("stop_"):
            rx, ry = fbta_absolute_tilt_deg(orientation)
            if fbta_axis_limit_exceeded(orientation, FBTA_MAX_AXIS_TILT_DEG):
                if self.velocity_search is not None and self.velocity_search.active:
                    self.velocity_search.send(np.zeros(6))
                if self.servo.dynamic_active:
                    self.servo.stop("fbta_tilt_limit")
                print(f"FB-TA absolute single-axis tilt limit: "
                      f"Rx={rx:+.3f} deg Ry={ry:+.3f} deg, "
                      f"limit={FBTA_MAX_AXIS_TILT_DEG:.1f} deg; stop for manual withdrawal", flush=True)
                event = "stop_fbta_tilt_limit"
        if event in ("sctc_release", "stop_hard_force"):
            from pathlib import Path
            window = self.inputs.force_since(time.monotonic() - 0.5)
            record = {"event": event, "phase": self.loop.stage.phase,
                      "sensor_N": list(sensor[:3]), "base_N": list(base[:3]),
                      "zero_raw": self.zero.tolist(), "raw_window": window}
            with Path("force_events.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            print(event, "base force N", np.round(base[:3],3), flush=True)
        return event, sensor, base

    def _confirm_dynamic_hard_peak(self, peak_sensor, peak_base):
        """Immediate zero, then require three consecutive >=10 N frames to hard-stop.

        This only runs in the continuous velocity task, where a zero command
        and a verified freshness watchdog are available. Position skills and
        other paths retain the original fail-closed stop.
        """
        from pathlib import Path
        self.velocity_search.send(np.zeros(6))
        started = time.monotonic()
        history = self.inputs.force_since(started - .10)
        print("Hold velocity for transient hard-force sample", list(peak_base[:3]), flush=True)
        with Path("force_events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"event":"hold_hard_force_peak","phase":self.loop.stage.phase,
                                  "sensor_N":list(peak_sensor[:3]),"base_N":list(peak_base[:3]),
                                  "zero_raw":self.zero.tolist(),"raw_window":history}) + "\n")
        orientation = self.pose()[:3,:3]
        def convert(raw):
            sensor = 10. * (np.asarray(raw) - self.zero)
            base, _ = wrench_control_frames(sensor, orientation, self.loop.aligned)
            return sensor, base
        hard_run = 0
        for _, raw in history:
            sensor, base = convert(raw)
            hard_run = hard_run + 1 if max(abs(v) for v in base[:3]) >= 10. else 0
            if hard_run >= 3:
                return "stop_hard_force", sensor, base
        cursor = max(self.force_cursor, history[-1][0] if history else started)
        self.force_cursor = cursor
        clear_hard = clear_soft = 0
        deadline = started + .15
        while time.monotonic() < deadline:
            self.inputs.raw_force()  # freshness remains fail-closed
            orientation = self.pose()[:3,:3]
            frames = self.inputs.force_since(cursor)
            for stamp, raw in frames:
                cursor = stamp
                self.force_cursor = stamp
                sensor, base = convert(raw)
                peak = max(abs(v) for v in base[:3])
                if peak >= 10.:
                    hard_run += 1
                    clear_hard = clear_soft = 0
                    if hard_run >= 3:
                        print("Persistent hard force: three consecutive frames", list(base[:3]), flush=True)
                        return "stop_hard_force", sensor, base
                else:
                    hard_run = 0
                    clear_hard += 1
                    clear_soft = clear_soft + 1 if peak <= self.loop.config["sctc_release_threshold_N"] else 0
                    if clear_hard >= 3 and peak > self.loop.config["sctc_release_threshold_N"]:
                        print("Transient hard peak cleared; SCTC release remains required", list(base[:3]), flush=True)
                        return "sctc_release", sensor, base
                    if clear_soft >= 3:
                        print("Transient hard peak cleared: three fresh safe frames", list(base[:3]), flush=True)
                        return "continue", sensor, base
            self.velocity_search.send(np.zeros(6))
            time.sleep(.005)
        print("Hard-force hold did not obtain fresh clear confirmation", flush=True)
        return "stop_hard_force", peak_sensor, peak_base

    def read_wrench(self):
        event, sensor, _ = self._force_state()
        return event, sensor[5]

    def zero_at_start(self):
        self.origin = self.pose()
        self.loop.stage.arrived()
        self.inputs.raw_force()
        started = time.monotonic()
        time.sleep(2)
        self.zero = self.inputs.zero_since(started)
        print("Airborne force zero raw", self.zero.tolist(), flush=True)
        self.force_cursor = time.monotonic()
        self.loop.stage.zero_ready()
        return self.inputs.observe_after(time.monotonic(), timeout=2.)

    def preflight(self):
        observation = self.zero_at_start()
        request = self.loop.cycle(self.origin, self.wrench(), observation,
                                  (0., 0., 0.), force_current=True)
        if request != {"intent": "touch_step", "dz_mm": -0.1}:
            raise RuntimeError(f"Unexpected first action: {request}")
        return {"first_intent": request, "xyz_mm": (self.origin[:3, 3]*1000).tolist()}

    def move_and_settle(self, goal, *, use_rotation=None, timeout_s=3.):
        from scipy.spatial.transform import Rotation

        current = self.pose()
        delta = goal[:3, 3] - current[:3, 3]
        spin = Rotation.from_matrix(current[:3, :3].T @ goal[:3, :3]).as_rotvec()
        if use_rotation is None:
            use_rotation = np.linalg.norm(spin) > math.radians(.05)
        if not use_rotation:
            spin = np.zeros(3)
        steps = max(1, math.ceil(np.linalg.norm(delta) / .0003),
                    math.ceil(np.linalg.norm(spin) / math.radians(1)))
        for index in range(1, steps + 1):
            fraction = index / steps
            waypoint = current.copy()
            waypoint[:3, 3] += fraction * delta
            waypoint[:3, :3] = current[:3, :3] @ Rotation.from_rotvec(fraction * spin).as_matrix()
            if use_rotation:
                waypoint[:3, :3] = Rotation.from_matrix(waypoint[:3, :3]).as_matrix()
            result = self._move_step(waypoint, use_rotation=use_rotation, timeout_s=timeout_s)
            if self.loop.stage.phase == "seeking_surface" and not self.servo.dynamic_active:
                break
        return result

    def _move_step(self, goal, *, use_rotation=False, timeout_s=3., relative_delta_m=None,
                   stop_at_contact=False):
        current = self.pose()
        with self.servo.lock:
            measured = self.servo._feedback_fresh_or_raise()
            delta = (goal[:3, 3] - current[:3, 3]
                     if relative_delta_m is None else relative_delta_m)
            if np.linalg.norm(delta) > .0005:
                raise ValueError("Target exceeds the persistent servo step limit")
            command = goal.copy()
            command[:3, 3] = measured + delta
            self.dispatch._submit(command, use_rotation=use_rotation)
        goal = command
        sequence = self.dispatch.model_seq
        started = time.monotonic()
        deadline = started + timeout_s
        history = []
        try:
            while time.monotonic() < deadline:
                self.servo.heartbeat()
                event, sensor, base = self._force_state()
                if event == "sctc_release":
                    self.release_and_replan(base)
                    raise ReplanAfterRelease("Released load; obtain fresh observations")
                if event != "continue":
                    raise RuntimeError(f"Motion interrupted by {event}")
                if use_rotation and self.continuous_search and self.loop.stage.phase == "search" and abs(sensor[5]) >= .2:
                    raise RuntimeError("Continuous spin interrupted by Mz limit")
                if stop_at_contact and (sensor[2] <= self.loop.config["surface_contact_axial_fz_N"]
                                        or max(abs(base[0]), abs(base[1])) >= self._lateral_contact_limit()):
                    self.servo.hold_measured()
                    return self.pose(), time.monotonic()
                if self.loop.stage.phase == "seeking_surface":
                    if self.wrench()[2] <= self.loop.config["surface_contact_axial_fz_N"]:
                        self.touch_latched = True
                        self.servo.stop("axis_touch_hole_face")
                        return self.pose(), time.monotonic()
                actual = self.pose()
                history.append((time.monotonic(), actual[:3, 3].copy()))
                history = history[-12:]
                with self.servo.lock:
                    active = self.servo.active_seq == sequence
                    complete = active and self.servo.active_done
                    if (active and not self.continuous_search and not use_rotation and time.monotonic() - started >= .35
                            and len(history) == 12
                            and max(np.linalg.norm(v - actual[:3, 3]) for _, v in history) < .00015):
                        self.servo.active_done = complete = True
                if complete:
                    return actual, time.monotonic()
                time.sleep(.01)
            raise RuntimeError("Pose target did not settle")
        except ReplanAfterRelease:
            raise
        except BaseException:
            self.servo.stop("trial_motion_interrupted")
            raise




    def release_and_replan(self, force_base, max_steps=4):
        threshold = self.loop.config["sctc_release_threshold_N"]
        try:
            for _ in range(max_steps):
                result = self.dispatch.release(self.pose(), force_base, threshold)
                if result is None:
                    raise RuntimeError("No SCTC target for overload")
                sequence = f"safety:{self.dispatch.safety_seq}"
                commanded_at = time.monotonic()
                deadline = commanded_at + 1.5
                low_since = None
                positions = []
                while time.monotonic() < deadline:
                    self.servo.heartbeat()
                    event, _, peak_force = self._force_state()
                    if event.startswith("stop_"):
                        raise RuntimeError(event)
                    frames = self.inputs.force_since(commanded_at)
                    orientation = self.pose()
                    position = orientation[:3, 3]
                    positions.append(position.copy())
                    positions = positions[-8:]
                    if frames:
                        stamp, raw = frames[-1]
                        sensor = 10 * (np.asarray(raw) - self.zero)
                        force_base, _ = wrench_control_frames(sensor, orientation[:3, :3], self.loop.aligned)
                        if max(abs(x) for x in force_base[:3]) <= threshold:
                            if low_since is None:
                                low_since = stamp
                        else:
                            low_since = None
                    with self.servo.lock:
                        active = self.servo.active_seq == sequence
                        settled = active and self.servo.active_done
                        stable = (len(positions) == 8
                                  and max(np.linalg.norm(v-position) for v in positions) < .00015)
                        unloaded = low_since is not None and stamp - low_since >= .1
                        if active and unloaded and (settled or stable):
                            self.servo.active_done = True
                    if active and unloaded and (settled or stable):
                        self.servo.clear_safety_lock()
                        print("SCTC unloaded; latest base force N",
                              np.round(force_base[:3],3), flush=True)
                        return
                    if settled and frames and low_since is None:
                        break
                    time.sleep(.01)
                else:
                    raise RuntimeError("SCTC release did not settle with fresh unloaded force")
                if max(abs(x) for x in force_base[:3]) <= threshold:
                    raise RuntimeError("SCTC release did not produce confirmed fresh force")
            raise RuntimeError("SCTC force did not clear within four steps")
        except BaseException:
            self.servo.stop("sctc_release_failed")
            raise


    def run(self, *, max_cycles=500, view_axis_resume=None):
        """Run one already positioned trial; caller owns the live connections."""
        if self.zero is None:
            self.preflight()
        if self.entry_benchmark:
            self.benchmark_times["start"] = time.monotonic()
        if self.search_timing is not None:
            self.search_timing.start_run()
        try:
            if view_axis_resume is not None:
                waypoints, center, start_at = view_axis_resume
                self.view_axis_search_pose = self.pose()
                self.view_axis_search_pose[:2, 3] = center
                self.view_axis_searches = 1
                self._run_view_axis_search(waypoints, center=center, start_at=start_at)
            if not self.loop.coarse_done:
                self._initial_contact()
            if self.entry_benchmark:
                self.benchmark_times["contact"] = time.monotonic()
            settled = time.monotonic()
            force_retries = 0
            velocity_replans = 0
            for cycle_index in range(1,max_cycles+1):
                timing_context=(self.search_timing.step(cycle_index,lambda: self.loop.stage.phase)
                                if self.search_timing is not None and self.loop.stage.phase=='search'
                                else nullcontext())
                with timing_context:
                    pose = self.pose()
                    if self.search_timing is not None:
                        self.search_timing.annotate(x_mm=pose[0,3]*1000.,y_mm=pose[1,3]*1000.,
                                                    z_mm=pose[2,3]*1000.)
                    if np.linalg.norm((pose[:2, 3] - self.origin[:2, 3]) * 1000) > 50:
                        raise RuntimeError("Trial lateral travel exceeded")
                    if self.touch_reference is None and self.origin[2, 3] - pose[2, 3] > .020:
                        raise RuntimeError("No initial surface within 20 mm")
                    reference = self.touch_reference if self.touch_reference is not None else self.origin
                    progress = 1000 * (pose[:3, 3] - reference[:3, 3])
                    if progress[2] < -21:
                        raise RuntimeError("Insertion travel exceeded")
                    if self.servo.dynamic_active:
                        self.servo.heartbeat()
                    phase = self.loop.stage.phase
                    if self.stop_at_entry and self.loop.coarse_done and progress[2] <= -SEARCH_DEPTH_MM + VELOCITY_DEPTH_TOLERANCE_MM + 1e-9:
                        event, _, _ = self._force_state()
                        if event == "continue":
                            self.benchmark_times["entry"] = time.monotonic()
                            return {"status": "entry", "depth_mm": float(-progress[2])}
                    try:
                        sensor = self.wrench()
                        unloaded_entry = (phase == "search" and self.loop.coarse_done
                                          and self.touch_reference is not None
                                          and (not self._axial_contact(sensor[2])
                                               or progress[2] <= -SEARCH_DEPTH_MM + VELOCITY_DEPTH_TOLERANCE_MM))
                        # Contact loss/depth progression is the fast force loop;
                        # do not wait for another vision frame before descending.
                        observation = self._observe_search(settled) if phase == "search" and not unloaded_entry else None
                        sensor = self.wrench()
                    except VelocitySkillEnded:
                        if not self.loop.config.get("recover_velocity_end") or velocity_replans >= 3:
                            raise
                        self._recover_clean_velocity_end()
                        if self.search_timing is not None:self.search_timing.annotate(outcome="velocity_replan")
                        velocity_replans += 1
                        settled = time.monotonic()
                        continue
                    except ReplanAfterRelease:
                        if self.search_timing is not None:self.search_timing.annotate(outcome="sctc_replan")
                        settled = time.monotonic()
                        continue
                    except RuntimeError as exc:
                        if not str(exc).startswith("SRI unavailable:") or force_retries >= 2:
                            raise
                        self._wait_for_position_recovery()
                        if self.search_timing is not None:self.search_timing.annotate(outcome="force_stream_replan")
                        force_retries += 1
                        settled = time.monotonic()
                        continue
                    if phase == "search" and observation and observation.get("rotation"):
                        metric = observation["rotation"]
                        self._update_profile_confidence(metric)
                        error = metric.get("centroid_error_px")
                        if error is not None:
                            print("Search error px", round(error,2), "overlap", round(metric["overlap"],3), flush=True)
                        if self.search_timing is not None:
                            self.search_timing.annotate(centroid_error_px=error,overlap=metric.get("overlap"),
                                                        profile_score_px=metric.get("profile_score_px"))
                    if self.record is not None and phase in ("search", "inserting"):
                        _, aligned_wrench = wrench_control_frames(sensor, pose[:3, :3], self.loop.aligned)
                        self.record.sample(1 if phase == "search" else 2, pose, aligned_wrench)
                        if self.search_timing is not None:
                            self.search_timing.annotate(csv_step=self.record.step)
                    if (phase=="search" and self.fast_search and self.local_profile_ready
                            and self.profile_pending_rotation is not None):
                        # Do not allow the depth gate to advance to insertion
                        # from an unscored, interrupted local Rz probe.
                        # The restore path starts with the normal live force check.
                        request={"intent":"fast_profile_restore"}
                    else:
                        request = self.loop.cycle(pose, sensor, observation, progress, force_current=True)
                    if self.search_timing is not None:
                        self.search_timing.annotate(intent=request.get("intent","none") if request else "none")
                    if self.touch_latched and phase == "seeking_surface" and (
                        not request or request.get("intent") not in ("stop", "sctc_release")
                    ):
                        if self.loop.stage.phase == "seeking_surface":
                            request = self.loop.stage.on_force("axis_touch_hole_face")
                        self.touch_latched = False
                    if request and request.get("signal") == "axis_touch_hole_face":
                        if self.touch_reference is None:
                            self.touch_reference = pose
                        self.loop.stage.on_vision({"move_cmd": "DQN_True"}, True)
                        settled = time.monotonic()
                        continue
                    if request and request.get("intent") == "stop":
                        raise RuntimeError(request["reason"])
                    try:
                        result = self._run_request(request, pose, sensor, observation, progress)
                    except VelocitySkillEnded:
                        recoverable_phase = (phase in ("search","inserting") or
                                             (phase == "seeking_surface" and self.loop.coarse_done))
                        if not self.loop.config.get("recover_velocity_end") or velocity_replans >= 3 or not recoverable_phase:
                            raise
                        # Reuse the existing rigorous clean-idle/hardware-contact
                        # verification. A lost velocity skill does not advance
                        # FB-TA moment history.
                        self._recover_clean_velocity_end()
                        if self.search_timing is not None:self.search_timing.annotate(outcome="velocity_replan")
                        velocity_replans += 1
                        settled = time.monotonic()
                        continue
                    except ReplanAfterRelease:
                        result = None
                        if self.search_timing is not None:self.search_timing.annotate(outcome="sctc_replan")
                    except RuntimeError as exc:
                        intent = request.get("intent") if request else None
                        if (intent not in ("centroid_step", "search_update", "visual_search", "fbta_cycle")
                                or not str(exc).startswith("SRI unavailable:")
                                or force_retries >= 2):
                            raise
                        self._wait_for_position_recovery()
                        if self.search_timing is not None:self.search_timing.annotate(outcome="force_stream_replan")
                        force_retries += 1
                        settled = time.monotonic()
                        print("SRI recovered after motion; replanning from fresh feedback", flush=True)
                        continue
                    force_retries = 0
                    if result in ("complete", "insertion_stalled"):
                        if self.record is not None:
                            self.record.close()
                            self.record = None
                        depth = 1000. * (self.touch_reference[2, 3] - self.pose()[2, 3])
                        if self.loop.config.get("hold_after_insertion") or result != "complete":
                            if self.velocity_search is not None:
                                self.velocity_search.stop()
                            print(f"Insertion endpoint: {result}, depth {depth:.3f} mm; awaiting manual withdrawal", flush=True)
                            return {"status": result, "depth_mm": float(depth),
                                    "withdrawal_mm": 0., "manual_withdrawal": True}
                        self.benchmark_times["insertion_complete"] = time.monotonic()
                        print(f"Insertion endpoint: complete, depth {depth:.3f} mm; monitored withdrawal begins", flush=True)
                        started = time.monotonic()
                        withdrawal_mm = self._withdraw_after_insertion(completed=True)
                        self.benchmark_times["withdrawal_complete"] = time.monotonic()
                        return {"status": result, "depth_mm": float(depth),
                                "withdrawal_mm": withdrawal_mm, "withdrawal_completed": True,
                                "withdrawal_elapsed_s": time.monotonic()-started,
                                "insertion_elapsed_s": (self.benchmark_times["insertion_complete"]-self.benchmark_times["start"]
                                                        if "start" in self.benchmark_times else None)}
                    settled = time.monotonic()
            raise RuntimeError("Trial step limit reached")
        finally:
            if self.velocity_search is not None:
                self.velocity_search.stop()
            self.servo.stop("trial_finished")
            if self.entry_benchmark:
                end = time.monotonic()
                start = self.benchmark_times["start"]
                print("Entry benchmark", json.dumps({"mode": self.entry_benchmark,
                      "elapsed_s": round(end - start, 3), "xy_steps": self.benchmark_xy_steps,
                      "reactive_updates": self.reactive_updates,
                      "reactive_motion_s": round(self.reactive_motion_s, 3),
                      "blocked_retry_steps": self.blocked_retry_steps,
                      "milestones_s": {key: round(value - start, 3)
                                      for key, value in self.benchmark_times.items()}}), flush=True)

    def _coarse_wrist_move(self, target_joints, target_pose):
        """One unwrapped wrist-only position command with force supervision."""
        from scipy.spatial.transform import Rotation

        if self.velocity_search is not None:
            self.velocity_search.stop()
        if self.servo.dynamic_active:
            self.servo.stop("coarse_wrist_handoff")
        arm=self.servo.fa
        q=np.asarray(arm.get_joints(),dtype=float)
        goal=np.asarray(target_joints,dtype=float)
        margin=math.radians(8.)
        if (q.shape!=(7,) or goal.shape!=(7,) or not np.isfinite(goal).all()
                or not -2.8973+margin<=goal[6]<=2.8973-margin
                or np.max(np.abs(goal[:6]-q[:6]))>math.radians(2.)):
            raise RuntimeError("Wrist-only motion outside reviewed joint/pose margin")
        delta_deg=math.degrees(abs(goal[6]-q[6]))
        # Fast small wrist steps; keep large angle slew bounded.
        duration=max(.6,delta_deg/30.)
        def check():
            event,sensor,base=self._force_state()
            if event=="sctc_release":
                if not arm.is_skill_done():arm.stop_skill()
                self._release_search_load(base)
            if event!="continue" or abs(sensor[5])>=.2:
                raise RuntimeError(f"Wrist scan inhibited by {event}, Mz={sensor[5]:.3f} Nm")
        check()
        if delta_deg>.08 or np.max(np.abs(goal[:6]-q[:6]))>math.radians(.1):
            arm.goto_joints(goal.tolist(),duration=duration,use_impedance=False,block=False,
                            ignore_errors=False,force_thresholds=[10,10,10,3,3,3])
        deadline=time.monotonic()+duration+4.
        stable=0
        try:
            while time.monotonic()<deadline:
                check()
                actual=self.pose();qnow=np.asarray(arm.get_joints(),dtype=float)
                pos_mm=1000*np.linalg.norm(actual[:3,3]-target_pose[:3,3])
                angle_deg=math.degrees(Rotation.from_matrix(target_pose[:3,:3].T@actual[:3,:3]).magnitude())
                if (arm.is_skill_done() and np.max(np.abs(qnow-goal))<math.radians(.5)
                        and pos_mm<=1. and angle_deg<=.5):
                    stable+=1
                    if stable>=3:
                        return actual,time.monotonic()
                else:
                    stable=0
                time.sleep(.015)
            raise RuntimeError(f"Wrist-only coarse waypoint did not settle: {pos_mm:.3f} mm, {angle_deg:.3f} deg")
        finally:
            if not arm.is_skill_done():arm.stop_skill()

    def _coarse_move(self, target):
        if self.entry_benchmark in ("fast", "local", "warm", "reactive", "reactive_guard"):
            from scipy.spatial.transform import Rotation

            angle_deg = math.degrees(Rotation.from_matrix(target[:3, :3] @ self.pose()[:3, :3].T).magnitude())
            return self._position_matrix(target, duration=max(1.8, angle_deg / 4.))
        return self._position_matrix(target)

    def _initial_contact(self):
        start_z = self.pose()[2, 3]
        floor_z = start_z - self.loop.config.get("initial_contact_travel_mm", 17.) / 1000.
        for attempt in range(3):
            try:
                if (self.entry_benchmark in ("local", "warm", "reactive", "reactive_guard")
                        and not self.loop.config.get("initial_contact_position")):
                    goal = self.pose()
                    axis=None
                    if self.fbta_motion_mode=="sequential":
                        goal,axis=insertion_axial_target(goal,floor_z)
                    else:
                        goal[2, 3] = floor_z
                    _, reason = self._move_with_velocity(goal, rotate=False, contact=True,
                                                         contact_speed_mps=.0012,contact_axis=axis)
                else:
                    reason = self._descend_until_contact(floor_z)
                break
            except RuntimeError as exc:
                if attempt == 2 or not str(exc).startswith("SRI unavailable:"):
                    raise
                self._wait_for_position_recovery()
                print("SRI recovered during initial approach; retrying descent", flush=True)
        if reason != "contact":
            raise RuntimeError(f"Initial approach ended with {reason}")
        self.touch_reference = self.pose()
        self.loop.stage.on_force("axis_touch_hole_face")
        self.loop.stage.on_vision({"move_cmd": "DQN_True"}, True)

    def _descend_until_contact(self, floor_z):
        import copy

        import rospy
        from franka_interface_msgs.msg import RunLoopProcessInfoState, SensorDataGroup
        from frankapy import FrankaConstants, SensorDataMessageType
        from frankapy.proto import ShouldTerminateSensorMessage
        from frankapy.proto_utils import make_sensor_group_msg, sensor_proto2ros_msg

        arm = self.servo.fa
        start = arm.get_pose()
        travel = start.translation[2] - floor_z
        if travel <= .00001:
            return "travel_limit"
        target = copy.deepcopy(start)
        target.translation = start.translation.copy()
        target.translation[2] = floor_z
        duration = float(max(5., 25. * travel / .017))
        contact = self.loop.config["surface_contact_axial_fz_N"]
        self.inputs.raw_force()
        force_min_z = math.inf
        force_peak = 0.
        description = f"TrialDescent-{time.monotonic_ns()}"
        status = None

        def receive_status(message):
            nonlocal status
            status = message

        topic = "/run_loop_process_info_state_publisher_node_1/run_loop_process_info_state"
        baseline = rospy.wait_for_message(topic, RunLoopProcessInfoState, timeout=2.)
        if not baseline.is_fresh or baseline.is_running_skill or baseline.new_skill_available:
            raise RuntimeError("Franka has not finished the preceding motion")
        subscription = rospy.Subscriber(topic, RunLoopProcessInfoState, receive_status, queue_size=1)
        submitted = False
        publisher = rospy.Publisher(FrankaConstants.DEFAULT_SENSOR_PUBLISHER_TOPIC,
                                    SensorDataGroup, queue_size=1)
        connect_deadline = time.monotonic() + 1.5
        while not publisher.get_num_connections() and time.monotonic() < connect_deadline:
            time.sleep(.02)
        if not publisher.get_num_connections():
            subscription.unregister()
            publisher.unregister()
            raise RuntimeError("Franka termination topic has no subscriber")
        termination = make_sensor_group_msg(
            termination_handler_sensor_msg=sensor_proto2ros_msg(
                ShouldTerminateSensorMessage(timestamp=0., should_terminate=True),
                SensorDataMessageType.SHOULD_TERMINATE))

        def descent_finished():
            report = status
            if (report is None or not report.is_fresh or report.is_running_skill
                    or report.new_skill_available):
                return False
            if report.done_skill_id != report.current_skill_id:
                return False
            if report.current_skill_description == description:
                return True
            # The run loop clears the description when the goal is preempted.
            return (report.skill_preempted
                    and report.current_skill_id != baseline.current_skill_id
                    and report.result_skill_id == report.current_skill_id
                    and report.time_skill_finished_in_robot_time
                        > baseline.time_skill_finished_in_robot_time)

        try:
            submitted = True
            arm.goto_pose(target, duration=duration, use_impedance=False, block=False,
                          ignore_errors=False, force_thresholds=[10, 10, 10, 3, 3, 3],
                          skill_desc=description)
            deadline = time.monotonic() + duration + 2
            while time.monotonic() < deadline:
                event, sensor, base = self._force_state()
                force_min_z = min(force_min_z, float(sensor[2]))
                force_peak = max(force_peak, max(abs(float(f)) for f in base[:3]))
                if event == "sctc_release":
                    return "sctc_release"
                if event != "continue":
                    raise RuntimeError(f"Descent interrupted by {event}")
                if sensor[2] <= contact:
                    print(f"Surface contact Fz={sensor[2]:.3f} N", flush=True)
                    return "contact"
                if (self.loop.config.get("initial_contact_position") and self.loop.stage.phase == "seeking_surface"
                        and max(abs(base[0]), abs(base[1])) >= SEARCH_LATERAL_FORCE_N):
                    return "lateral_contact"
                if descent_finished():
                    if self.pose()[2, 3] - floor_z > .001:
                        raise RuntimeError("Descent ended before reaching its travel limit")
                    return "travel_limit"
                time.sleep(.005)
            raise RuntimeError("Descent did not finish within its trajectory window")
        finally:
            if submitted and not descent_finished():
                # Cancel the goal even when FrankaPy's local in-skill flag is stale.
                publisher.publish(termination)
                arm._client.cancel_goal()
                stop_deadline = time.monotonic() + 3
                while time.monotonic() < stop_deadline and not descent_finished():
                    publisher.publish(termination)
                    time.sleep(.01)
                if not descent_finished():
                    subscription.unregister()
                    publisher.unregister()
                    raise RuntimeError("ROS did not confirm the commanded descent stopped")
            subscription.unregister()
            publisher.unregister()
            if submitted:
                arm.is_skill_done()
            print(f"Descent Z mm: {1000*start.translation[2]:.3f} -> "
                  f"{1000*self.pose()[2, 3]:.3f} (floor {1000*floor_z:.3f}); "
                  f"SRI min Fz {force_min_z:.3f} N, peak axis {force_peak:.3f} N", flush=True)

    def _start_servo(self):
        for attempt in range(3):
            try:
                self._start_servo_once()
                return
            except RuntimeError as exc:
                if not str(exc).startswith("SRI unavailable:"):
                    raise
                self.servo.stop("sri_stale_during_servo_start")
                if attempt == 2:
                    raise
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    try:
                        self.inputs.raw_force()
                        break
                    except RuntimeError:
                        time.sleep(.02)
                else:
                    raise RuntimeError("SRI did not recover while stopped") from exc
                print("SRI recovered while stopped; retrying servo start", flush=True)

    def _start_servo_once(self):
        self.servo.start_servo()
        deadline = time.monotonic() + 3
        stable = []
        while time.monotonic() < deadline:
            self.servo.heartbeat()
            self.inputs.raw_force()
            try:
                position = self.servo._feedback_fresh_or_raise()
                stable.append(position)
                stable = stable[-20:]
                if len(stable) == 20 and max(np.linalg.norm(v-position) for v in stable) < .00015:
                    return
                time.sleep(.02)
            except RuntimeError:
                time.sleep(.01)
        raise RuntimeError("Servo did not provide fresh feedback")

    def _run_request(self, request, pose, sensor, observation, progress):
        intent = request.get("intent") if request else None
        if intent == "fast_profile_restore":
            return self._recover_pending_fast_profile()
        if (intent not in ("sctc_release", "stop") and self.loop.stage.phase == "search"
                and not self.loop.coarse_done and self.touch_reference is not None
                and progress[2] < -.4):
            # A near-fit peg may enter before coarse rotation is complete.
            # Never drag or spin an engaged peg. Recover the surface clearance
            # with a slow, force-supervised axial lift and refresh the image.
            if self.velocity_search is None or -pose[2,2] < math.cos(math.radians(5.)):
                raise RuntimeError("Pre-coarse entry requires safe axial clearance")
            upward = -pose[:3,2]
            lift = (.5 - progress[2]) / upward[2]
            actual, reason = self._move_with_velocity(translation_target(pose,lift*upward),
                rotate=False,withdrawal=True,withdrawal_speed_mps=.001,withdrawal_lateral=True)
            if reason == "withdrawal_lateral" or actual[2,3] < self.touch_reference[2,3] + .0003:
                raise RuntimeError("Pre-coarse clearance not verified")
            print("Early entry before coarse scan: lifted above surface for fresh alignment",flush=True)
            return None
        if (intent not in ("sctc_release", "stop") and self.loop.stage.phase == "search"
                and self.loop.coarse_done and self.touch_reference is not None
                and not self._axial_contact(sensor[2])):
            self._continue_unloaded_entry()
            return None
        if intent == "sctc_release":
            if self.velocity_search is not None and self.loop.coarse_done:
                self._release_search_load(request["force_base"])
            if not self.servo.dynamic_active:
                self._start_servo()
            self.release_and_replan(request["force_base"])
        elif intent == "coarse_scan":
            if self.loop.coarse_done:
                return None
            if self.entry_benchmark:
                self.benchmark_times["coarse_start"] = time.monotonic()
            self._log_alignment("before_coarse_scan", pose, observation)
            with (self.search_timing.operation("coarse") if self.search_timing is not None else nullcontext()):
                result = self.execution.apply(request, pose, camera_tangents=self.tangents,
                                              move_step=2, mz=sensor[5])
            self.profile_position_pass_pending = False
            self.profile_verified = bool(result.get("profile_verified", False))
            self.profile_mismatch_count = 0
            print(f"Coarse scan best angle: {result['best_angle_deg']} deg", flush=True)
            if self.entry_benchmark:
                self.benchmark_times["coarse_end"] = time.monotonic()
                print("Coarse samples", result.get("sample_count", 31), flush=True)
            self._log_alignment("after_coarse_scan")
            self._finish_coarse_profile(observation)
        elif intent == "fbta_cycle":
            self._prepare_insertion_velocity()
            relief = self._unload_insertion_lateral() if self.velocity_search is not None else None
            if relief == "insertion_stalled":
                return relief
            if relief == "lateral_pending":
                # A work-batch boundary is not an insertion failure. Read
                # fresh force on the next cycle, maintaining the 3 N gate.
                return None
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue":
                raise RuntimeError(f"Insertion interrupted by {event}")
            if self._ordinary_lateral_peak(sensor,base) >= INSERTION_LATERAL_FORCE_N:
                return None
            # The concurrent mode can resume a pending angular target.
            if self.fbta_pending is not None:
                return self._resume_fbta_rotation()
            pose = self.pose()
            measured_depth = 1000. * (pose[2, 3] - self.touch_reference[2, 3])
            tolerance = VELOCITY_DEPTH_TOLERANCE_MM if self.velocity_search is not None else 0.
            at_depth = measured_depth <= -self.insertion_depth_mm + tolerance
            blocked_axially = self._axial_contact(sensor[2])
            if not (at_depth or blocked_axially):
                self._advance_if_unloaded()
                return None
            _, wrench = wrench_control_frames(sensor, pose[:3, :3], self.loop.aligned)
            mx, my = fbta_moments_in_tilt_axes(wrench)
            if at_depth and not blocked_axially:
                print(f"Starting withdrawal at {measured_depth:.3f} mm: axial pressure {-sensor[2]:.3f} N, "
                      f"lateral N {list(base[:2])}, Mx {mx:.4f} My {my:.4f}", flush=True)
                return "complete"
            # A single force sample near either threshold can be transitory.
            # Require five fresh consecutive samples before beginning FB-TA.
            if not self._stable_fbta_contact():
                self._advance_if_unloaded()
                return None
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue":
                raise RuntimeError(f"FB-TA precheck interrupted by {event}")
            if not self._axial_contact(sensor[2]) or self._ordinary_lateral_peak(sensor,base) >= INSERTION_LATERAL_FORCE_N:
                self._advance_if_unloaded()
                return None
            pose = self.pose()
            measured_depth = 1000. * (pose[2, 3] - self.touch_reference[2, 3])
            at_depth = measured_depth <= -self.insertion_depth_mm + tolerance
            _, wrench = wrench_control_frames(sensor, pose[:3, :3], self.loop.aligned)
            mx, my = fbta_moments_in_tilt_axes(wrench)
            # Recontact establishes the stable sample used by the original
            # selector and the pre-rotation sample for diagnostics.
            if self.fbta_last_reached_rotation is not None:
                from scipy.spatial.transform import Rotation
                drift_deg = math.degrees(Rotation.from_matrix(
                    pose[:3,:3] @ self.fbta_last_reached_rotation.T).magnitude())
                print(f"FB-TA recontact orientation drift after verified "
                      f"rotation: {drift_deg:.4f} deg", flush=True)
            action, decision_reason = self.policy.suggest(
                min(measured_depth, -self.insertion_depth_mm) if at_depth else measured_depth,
                mx, my, -.1)
            dm_x, dm_y = self.policy.moment_changes(mx, my)
            prior = None if self.policy.previous_action is None else self.policy.previous_action + 1
            source = "rotation_pair" if self.policy.previous_rotation_changes is not None else "stable_contact"
            print(f"FB-TA decision depth {measured_depth:.3f} mm: "
                  f"Mx {mx:+.4f} My {my:+.4f} dAbsMx {dm_x:+.4f} dAbsMy {dm_y:+.4f}, "
                  f"previous={prior} next={action} reason={decision_reason} feedback={source} frame=aligned_base",
                  flush=True)
            if action == 0:
                return "complete"
            from franka_trial_targets import fbta_tilt_target
            target = fbta_tilt_target(pose, action, measured_depth, step_deg=self.fbta_step_deg)
            self.fbta_pending = FbtaMotion.create(
                action, measured_depth, mx, my, pose, target,
                tilt_only=self.fbta_motion_mode=="sequential")
            return self._resume_fbta_rotation()
        elif intent == "visual_search":
            self._run_visual_search(request, pose, observation)
        elif intent in ("search_update", "centroid_step"):
            from franka_trial_targets import centroid_translation_mm, spin_target
            command = request.get("spin")
            candidate = request.get("centroid") or observation.get("candidate")
            metric = observation["rotation"]
            # A small, measured local spiral resolves the projection
            # ambiguity only after vision and wrist alignment are verified.
            if (self.loop.config.get("near_mouth_spiral") and self.loop.coarse_done
                    and self.profile_verified and not self.profile_lift_pending
                    and self.touch_reference is not None
                    and observation.get("profile_spin")
                    and metric.get("overlap",0.)>=.90
                    and profile_rotation_matched(metric)
                    and self.near_spiral_attempts<2
                    and -.8<=1000.*(self.touch_reference[2,3]-pose[2,3])<=1.5):
                self._run_near_mouth_spiral()
                return None
            intersection = metric.get("intersection_dx_px") is not None
            fast_local = self.fast_search and self.local_profile_ready and self.loop.coarse_done
            fine_xy = (self.near_mouth_profile_alignment and fast_local
                       and self.entry_benchmark in ("reactive", "reactive_guard")
                       and self.touch_reference is not None)
            if not fine_xy and not (self.loop.config.get("force_aware_near")
                                    and near_search_window(metric)[0] < .0015):
                correction_mm = self._near_x_overshoot_detected(pose, metric, candidate)
                if correction_mm:
                    self._near_mouth_x_correction(correction_mm, source="vision")
                    return None
            if fine_xy and self._recheck_stalled_xy(pose, metric):
                return None
            # A convincing profile score is not proof of physical insertion.
            # If we keep revisiting the same near-mouth depth, schedule a
            # bounded fresh fine scan rather than endlessly oscillating XY.
            near_limit, _ = near_search_window(metric)
            if (not fine_xy and self.loop.coarse_done and self.profile_verified and self.touch_reference is not None
                    and near_limit < .0015
                    and -.8 <= 1000.*(self.touch_reference[2,3]-pose[2,3]) <= .25):
                self.profile_near_stall_cycles += 1
            elif not fine_xy:
                self.profile_near_stall_cycles = 0
            if not fine_xy and self.profile_near_stall_cycles >= 25 and self.profile_stall_rescans < 2:
                self.profile_near_stall_cycles=0
                self.profile_stall_rescans+=1
                if fast_local:
                    self.local_profile_tracker.reset()
                    self.fast_spin_due=True
                    print("Near-mouth unchanged: refresh local spin direction",flush=True)
                else:
                    self.profile_verified=False
                    self.profile_lift_pending=True
                    print("Near-mouth search repeated without entry: fresh bounded fine scan",
                          self.profile_stall_rescans,flush=True)
            centroid_error = (math.hypot(metric["intersection_dx_px"], metric["intersection_dy_px"])
                              if intersection else math.inf)
            ready_for_scan = (self.loop.coarse_done and observation.get("profile_spin")
                              and request.get("profile_spin")
                              and profile_centroids_aligned(metric)
                              and not self.profile_position_pass_pending
                              and (not self.profile_verified or self.profile_mismatch_count >= 3))
            recovery_scan = (self.loop.coarse_done and self.profile_lift_pending
                             and self.touch_reference is not None and observation.get("profile_spin"))
            if fast_local:
                # Use a measured local turn between position updates.
                ready_for_scan = recovery_scan = False
                depth_mm = 1000.*(self.touch_reference[2,3]-pose[2,3])
                if self.partial_entry_recheck.observe(
                        depth_mm, near_limit<.0015 and profile_value(metric) is not None):
                    # A partly entered peg must not spin in the hole. If
                    # depth has stopped progressing, lift only the measured
                    # engagement, rescore a small local window, and recontact.
                    self.profile_pending_rotation=self.pose()[:3,:3].copy()
                    self.fast_profile_rescore=True
                    self.profile_lift_pending=True
                    print(f"Partial-entry depth {depth_mm:.3f} mm stalled; "
                          "schedule five-angle unloaded Rz recheck",flush=True)
                    return None
                eligible = (self.fast_spin_due and request.get("profile_spin")
                            and profile_centroids_aligned(metric)
                            and profile_value(metric) is not None
                            and metric.get("centroid_error_px",math.inf)<=12.)
                if eligible and self.profile_lift_pending and depth_mm <= .25:
                    self.fast_spin_due=False
                    self.profile_lift_pending=False
                    try:
                        self._fine_scan_micro_lift(local=True)
                    except ReplanAfterRelease:
                        self.profile_lift_pending=True
                        self.fast_spin_due=True
                        raise
                    self.local_profile_tracker.reset()
                    self.profile_position_pass_pending=True
                    return None
                if eligible and not self.profile_lift_pending and -.5 <= depth_mm <= .35:
                    sign=self.local_profile_tracker.choose(pose[:2,3])
                    if sign is not None:
                        self.fast_spin_due=False
                        self._fast_profile_probe(observation,sign)
                        self.profile_position_pass_pending=True
                        return None
            if ready_for_scan or recovery_scan:
                if not recovery_scan and pose[2, 3] > self.touch_reference[2, 3] + .0005:
                    self._advance_if_unloaded()
                    return None
                self._service_search_motion()
                print(f"Centroid aligned: {centroid_error:.3f} px; "
                      f"begin 21-angle fine scan", flush=True)
                # A completed or interrupted scan always returns to a fresh
                # position-alignment pass before the next angular scan.
                self.profile_position_pass_pending = True
                try:
                    if self.profile_lift_pending or self.initial_fine_deferred:
                        # A blocked or intentionally deferred fine scan is
                        # done only after the current close-up centroid pass.
                        self.profile_lift_pending = False
                        self.initial_fine_deferred = False
                        self._fine_scan_micro_lift()
                    elif self.profile_pending_rotation is not None:
                        # The preceding scan did not finish. Revisit its best
                        # actually scored angle before a new scan can begin.
                        goal = self.pose()
                        goal[:3, :3] = self.profile_pending_rotation
                        from scipy.spatial.transform import Rotation
                        relative = Rotation.from_matrix(self.pose()[:3, :3].T @ goal[:3, :3]).as_rotvec()
                        q7 = float(self.servo.fa.get_joints()[6])
                        margin = math.radians(8.)
                        if not -2.8973 + margin <= q7 + relative[2] <= 2.8973 - margin:
                            self.profile_pending_rotation = None
                            raise ProfilePoseNotSettled("Best fine angle outside wrist margin; rescan reachable angles")
                        if np.linalg.norm(relative) > math.radians(.25):
                            if self.velocity_search is not None:
                                self._move_with_velocity(goal, rotate=True, angle_tolerance_deg=.15)
                            else:
                                self._move_in_search(goal, use_rotation=True)
                        self.profile_pending_rotation = None
                        print("Restored best measured angle; refresh centroid", flush=True)
                    else:
                        self._align_profile_spin()
                except ReplanAfterRelease:
                    # SCTC has already supervised the release. Replan from a
                    # fresh image; the next fine pass begins with micro-lift.
                    self.profile_lift_pending = True
                    raise
                except ProfilePoseNotSettled as exc:
                    reason = str(exc).lower()
                    if not any(key in reason for key in (
                            "joint-7", "wrist margin", "no valid fine-scan contours")):
                        self.profile_lift_pending = True
                        print("Physical fine-rotation interruption: schedule 0.5 mm micro-lift", flush=True)
                    print(f"Fine scan deferred; return to centroid alignment: {exc}", flush=True)
                except RuntimeError as exc:
                    if not str(exc).startswith("Velocity target did not settle"):
                        raise
                    self.profile_lift_pending = True
                    print(f"Fine rotation did not settle; schedule micro-lift: {exc}", flush=True)
                self.prefer_spin = False
                return None
            # Piper's positive RZ is opposite to Franka's tool +Z with the peg pointing down.
            tool_command = {"rotate_add": "rotate_dec", "rotate_dec": "rotate_add"}.get(command)
            target = spin_target(pose, tool_command, self.execution.spin_deg, sensor[5],
                                 limit_deg=None) if tool_command else None
            if target is not None and (self.prefer_spin or not request.get("centroid")):
                actual, _ = self._position_matrix(target)
                relative = pose[:3, :3].T @ actual[:3, :3]
                actual_deg = math.degrees(math.atan2(relative[1, 0], relative[0, 0]))
                self.prefer_spin = False
                self.execution.spin_deg += actual_deg
                print(f"Spin {command}: measured tool Z {actual_deg:+.3f} deg, "
                      f"accumulated {self.execution.spin_deg:+.3f} deg", flush=True)
            else:
                candidate = request.get("centroid") or observation.get("candidate")
                if candidate or (fine_xy and intersection):
                    command = (candidate or {}).get("move_cmd", "")
                    if self.entry_benchmark in ("reactive", "reactive_guard") and self.loop.coarse_done and intersection:
                        self.intersection_started = True
                        self.prefer_spin = command != "probe_base_minus_x"
                        before_xy=self.pose()[:2,3].copy()
                        self._track_intersection(observation)
                        self.profile_position_pass_pending = False
                        if fast_local:
                            self.fast_spin_due=True
                        # Do not wait for the next image if the peg has unloaded.
                        self._advance_if_unloaded()
                        if self.loop.config.get("force_aware_near") and self._near_force_active:
                            actual=self.pose()
                            depth=1000.*(self.touch_reference[2,3]-actual[2,3])
                            if self.near_effective_depth is None or depth>=self.near_effective_depth+.2:
                                self.near_effective_depth=depth
                                self.near_effective_moves=0
                            elif np.linalg.norm(actual[:2,3]-before_xy)>=.00015:
                                self.near_effective_moves+=1
                            if (self.near_effective_moves>=5 and depth<SEARCH_DEPTH_MM-.25
                                    and self.profile_stall_rescans<2 and self.profile_verified):
                                self.near_effective_moves=0
                                self.profile_stall_rescans+=1
                                if fast_local:
                                    self.local_profile_tracker.reset()
                                    self.fast_spin_due=True
                                else:
                                    self.profile_verified=False
                                    self.profile_lift_pending=True
                                print("Five effective near-mouth moves without depth progress; recheck fine angle",flush=True)
                        return None
                    if self.fast_search and not self.loop.coarse_done:
                        approach=calibrated_fast_approach(metric,self.fast_calibration)
                        if approach is not None:
                            delta,speed=approach
                            print(f"Fast far centroid approach: delta {delta.tolist()} mm, "
                                  f"speed bound {speed*1000.:.2f} mm/s",flush=True)
                            self._position_xy(delta,surface_speed_mps=speed)
                            self.profile_position_pass_pending=False
                            self._log_alignment("after_fast_approach",pose=self.pose())
                            self._advance_if_unloaded()
                            return None
                    if command == "probe_base_minus_x":
                        self.intersection_started = True
                        self.prefer_spin = False
                        self._position_xy(np.array([-1., 0., 0.]))
                        self.profile_position_pass_pending = False
                        self._log_alignment("after_minus_x_probe")
                        self._advance_if_unloaded()
                        return None
                    self.prefer_spin = True
                    if intersection:
                        self.intersection_started = True
                    step_mm = 3. if (not intersection or metric.get("overlap",0.) < .80) else 1.
                    direction = centroid_translation_mm(command, 10, *self.tangents)
                    delta = step_mm * direction / np.linalg.norm(direction)
                    self._position_xy(delta)
                    self.profile_position_pass_pending = False
                    if fast_local:
                        self.fast_spin_due=True
                    self._log_alignment("after_xy", pose=self.pose())
                    self._advance_if_unloaded()
                elif request.get("profile_spin"):
                    self._advance_if_unloaded()
                    if fast_local:
                        self.fast_spin_due=True
        elif intent == "touch_step":
            if not self.loop.coarse_done:
                raise RuntimeError("Unexpected touch step before the initial approach")
            self._advance_if_unloaded()
        elif self.loop.stage.phase == "search" and observation and observation.get("rotation"):
            self._advance_if_unloaded()
        return None

    def _run_visual_search(self, request, pose, observation):
        metric = observation["rotation"]
        surface_x_probe = self.loop.config.get("surface_x_probe", False)
        centroid_error = metric.get("centroid_error_px")
        coarse_distance_px = self.loop.config.get("coarse_centroid_max_px", 12.)
        # A thin or central overlap can have a centered intersection even
        # while the full peg is far from the opening.
        far_for_fine = centroid_error is not None and centroid_error > coarse_distance_px
        fine = not far_for_fine and metric.get("intersection_dx_px") is not None
        delta = visual_search_delta(metric, self.fast_calibration, use_intersection=fine)
        if delta is None:
            raise RuntimeError("No valid calibration or centroid coordinates for visual search")
        depth_mm = 1000. * (self.touch_reference[2, 3] - pose[2, 3])
        if surface_x_probe and not fine:
            self.surface_x_start_pending = False
        locating_x_start = surface_x_probe and self.surface_x_start_pending
        if (not locating_x_start and self.fast_spin_due and request.get("profile_spin")
                and not self.profile_lift_pending and -.5 <= depth_mm <= .35
                and profile_value(metric) is not None and not profile_rotation_matched(metric)):
            sign = self.local_profile_tracker.choose(pose[:2, 3])
            self.fast_spin_due = False
            if sign is not None:
                # Surface friction can move the peg after turning stops.
                # Capture both scores at the same unloaded height.
                if not self._lift_until_fine_unloaded(min_clearance_m=.00035):
                    self._unload_insertion_lateral()
                    self.fast_spin_due = True
                    return
                self._fast_profile_probe(observation, sign)
                return
        if (surface_x_probe and self.loop.coarse_done and fine and not locating_x_start
                and math.hypot(metric["intersection_dx_px"], metric["intersection_dy_px"])
                <= INTERSECTION_CENTROID_DEADBAND_PX):
            floor = self.touch_reference[2, 3] - SEARCH_DEPTH_MM / 1000.
            measured, outcome = self._probe_view_axis_depth(floor)
            if self._spiral_depth_reached(measured, floor):
                return
            if outcome == "contact":
                self.surface_x_start_pending = True
                print("Intersection centroids aligned; axial probe contacted above entry depth. "
                      "Locate the +3 px X-search start.", flush=True)
            elif outcome == "lateral_contact":
                self._unload_insertion_lateral(trigger_n=SEARCH_LATERAL_FORCE_N)
            return
        edge_step = (bottom_edge_search_step(metric, self.fast_calibration, surface_x_probe=surface_x_probe)
                     if self.loop.coarse_done and fine and (not surface_x_probe or locating_x_start) else None)
        mode = "intersection" if fine else "coarse"
        y_error = None
        if edge_step is not None:
            mode, delta, y_error = edge_step
        coverage = metric.get("aperture_coverage")
        if self.loop.coarse_done and coverage is not None:
            y_text = f"{y_error:+.3f} mm" if y_error is not None else "n/a"
            raw = metric.get("raw_aperture_coverage", coverage)
            gap = metric.get("lowest_row_gap_px" if surface_x_probe else "bottom_row_gap_px")
            gap_text = f"{gap:+.2f} px" if gap is not None else "n/a"
            gap_label = "lowest row" if surface_x_probe else "bottom edge"
            print(f"Bottom edge feedback {mode}: {gap_label} peg minus hole {gap_text}, aperture {raw:.3%}, Y residual {y_text}, "
                  f"depth {depth_mm:.3f} mm, XY request {delta.tolist()} mm", flush=True)
        if mode == "aligned" and surface_x_probe:
            self._run_surface_x_probe(pose[:2, 3])
            return
        if not np.any(delta):
            self._advance_if_unloaded()
            return
        if self.loop.coarse_done and depth_mm > .35:
            self._advance_if_unloaded()
            floor = self.touch_reference[2, 3] - SEARCH_DEPTH_MM / 1000.
            current = self.pose()
            if self._spiral_depth_reached(current, floor) or pose[2, 3] - current[2, 3] > .00015:
                return
        # Shallow contact can be caused by tilt. Use the same force-regulated
        # surface move as at first contact instead of lifting for every XY step.
        self._position_xy(np.r_[delta, 0.], xy_tolerance_m=.00005 if fine else .00012)
        self.fast_spin_due = self.loop.coarse_done
        self._advance_if_unloaded()

    def _recheck_stalled_xy(self, pose, metric):
        depth_mm = 1000. * (self.touch_reference[2, 3] - pose[2, 3])
        if not (-.5 <= depth_mm <= .35 and metric.get("overlap", 0.) >= .80
                and metric.get("guidance_overlap", 0.) >= .85
                and metric.get("intersection_dx_px") is not None):
            self.near_mouth_progress.reset()
            return False
        if not self.near_mouth_progress.observe(pose[:2, 3], depth_mm):
            return False
        if self.near_mouth_recovery_attempts >= 2:
            raise RuntimeError("Near-mouth XY search stalled: no measured depth progress after X and XY probes")
        x_only = self.near_mouth_recovery_attempts == 0
        print(f"Near-mouth search stalled at depth {depth_mm:.3f} mm; "
              f"start {'two-sided X' if x_only else 'local XY'} depth probes", flush=True)
        self.near_mouth_recovery_attempts += 1
        self.near_mouth_progress.reset()
        self._run_near_mouth_spiral(radius_mm=.65, hold_on_progress=True, x_only=x_only)
        self.fast_spin_due = True
        return True

    def _finish_coarse_profile(self, observation):
        if not observation.get("profile_spin"):
            return
        if self.loop.config.get("verify_lifted_fine_scan"):
            print("Rz validation: score -5 to +5 degrees at 1 degree intervals before recontact", flush=True)
            self._align_profile_spin_lifted(step_deg=1.)
            return
        if self.fast_search and self.near_mouth_profile_alignment:
            self.local_profile_ready = True
            self.fast_spin_due = bool(self.loop.config.get("surface_x_probe"))
            print("Coarse complete; recontact for position alignment and intermittent Rz probes", flush=True)
            return
        if not self.loop.config.get("coarse_then_fine"):
            return
        onset_overlap = float((observation.get("rotation") or {}).get("overlap", 0.))
        if onset_overlap < .80:
            self.initial_fine_deferred = True
            self.profile_verified = False
            print(f"Coarse complete at initial overlap {onset_overlap:.3f}; "
                  "recontact and position-align before the fine scan", flush=True)
            return
        print("Coarse completed; run the complete fine scan at the same lifted height", flush=True)
        self._align_profile_spin_lifted()
        self.profile_position_pass_pending = False
        self.profile_lift_pending = False
        print("Coarse and fine complete; recontact for closed-loop position/rotation", flush=True)

    def _stationary_profile_frame(self):
        """Stop the active skill, then accept only a physically still frame."""
        from scipy.spatial.transform import Rotation

        def errors(first, second):
            position = np.linalg.norm(first[:3, 3] - second[:3, 3])
            angle = Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()
            return position, math.degrees(angle)

        def stable_since(anchor, current):
            position, angle = errors(anchor, current)
            return position <= .00005 and angle <= .10

        self._service_search_motion()
        if self.velocity_search is not None and self.velocity_search.active:
            self.velocity_search.stop()
        if self.servo.dynamic_active:
            self.servo.stop("stationary_profile_capture")
        deadline = time.monotonic() + 3.
        anchor = None
        settled_since = None
        while time.monotonic() < deadline:
            self._service_search_motion()
            pose = self.pose()
            if anchor is None or not stable_since(anchor, pose):
                anchor = pose.copy()
                settled_since = time.monotonic()
            elif time.monotonic() - settled_since >= .12:
                def hold_still():
                    self._service_search_motion()
                    if not stable_since(anchor, self.pose()):
                        raise ProfilePoseNotSettled("Rz capture window moved")
                try:
                    packet = self.inputs.observe_after(
                        time.monotonic(), timeout=min(.75, deadline - time.monotonic()),
                        service_motion=hold_still)
                    hold_still()
                    measured = self.pose()
                    if not stable_since(anchor, measured):
                        raise ProfilePoseNotSettled("Rz capture window moved")
                    return packet, measured
                except ProfilePoseNotSettled:
                    anchor = None
                except RuntimeError as exc:
                    if str(exc) != "No fresh post-settle Kinect frame":
                        raise
                    anchor = None
            time.sleep(.01)
        raise ProfilePoseNotSettled("No fresh stationary Rz frame within the pose window")

    def _fast_profile_probe(self, observation, sign):
        """One score-guided physical micro-turn, then return to XY search."""
        from scipy.spatial.transform import Rotation

        self._service_search_motion()
        anchor=self.pose()
        baseline=profile_value(observation["rotation"])
        if baseline is None:
            return
        q7=float(self.servo.fa.get_joints()[6])
        margin=math.radians(8.)
        step_deg = sign * 1.0
        if not -2.8973+margin <= q7+math.radians(step_deg) <= 2.8973-margin:
            self.local_profile_tracker.result(sign,baseline,None)
            print("Local profile probe skipped: wrist margin",flush=True)
            return
        try:
            baseline_frame, anchor = self._stationary_profile_frame()
            baseline = profile_value(baseline_frame.get("rotation") or {})
            if baseline is None:
                return
            goal=anchor.copy()
            goal[:3,:3]=anchor[:3,:3]@Rotation.from_euler("z",step_deg,degrees=True).as_matrix()
            for attempt in range(1, 3):
                self._move_with_velocity(goal, rotate=True, angle_tolerance_deg=.12,
                                         local_search_spin=True)
                fresh, measured = self._stationary_profile_frame()
                rv = Rotation.from_matrix(anchor[:3,:3].T @ measured[:3,:3]).as_rotvec(degrees=True)
                xyz_error_mm = np.linalg.norm(measured[:3, 3] - anchor[:3, 3]) * 1000.
                if xyz_error_mm > .30:
                    raise ProfilePoseNotSettled(f"Rz moved {xyz_error_mm:.3f} mm between stationary frames")
                if abs(rv[2] - step_deg) <= .18 and np.linalg.norm(rv[:2]) <= .35:
                    break
                print(f"Stationary Rz sample {attempt}: requested {step_deg:+.2f} deg, "
                      f"measured {rv[2]:+.3f} deg", flush=True)
            else:
                raise ProfilePoseNotSettled("Local Rz did not reach the requested angle at rest")
            candidate=profile_value(fresh.get("rotation") or {})
            accepted=self.local_profile_tracker.result(sign,baseline,candidate)
            if not accepted:
                restore=self.pose()
                restore[:3,:3]=anchor[:3,:3]
                self._move_with_velocity(restore,rotate=True,angle_tolerance_deg=.12,
                                         local_search_spin=True)
            self.profile_pending_rotation=None
            self.profile_verified=True
            self.profile_mismatch_count=0
            print(f"Local closed-loop Rz probe {step_deg:+.2f} deg: baseline "
                  f"{baseline}, candidate {candidate}, "
                  f"{'accepted' if accepted else 'restored'}",flush=True)
        except ReplanAfterRelease:
            self.profile_pending_rotation=anchor[:3,:3].copy()
            self.profile_lift_pending=True
            self.fast_spin_due=True
            self.local_profile_tracker.result(sign,baseline,None)
            print("Local profile probe blocked by SCTC; short recovery only",flush=True)
            raise
        except ProfilePoseNotSettled as exc:
            self.profile_pending_rotation=anchor[:3,:3].copy()
            self.profile_lift_pending=True
            self.local_profile_tracker.result(sign,baseline,None)
            print(f"Local profile turn interrupted: {exc}; short recovery only",flush=True)
            return
        except RuntimeError as exc:
            if str(exc)!="No fresh post-settle Kinect frame":
                raise
            self.profile_pending_rotation=anchor[:3,:3].copy()
            self.profile_lift_pending=True
            self.local_profile_tracker.result(sign,baseline,None)
            print("Local profile capture unavailable; short recovery only",flush=True)
            return
        self._advance_if_unloaded()

    def _recover_pending_fast_profile(self):
        """Restore the last scored orientation before further search/descent."""
        if self.profile_pending_rotation is None:
            return None
        pose=self.pose()
        event,sensor,base=self._force_state(pose)
        if event=="sctc_release":
            self._release_search_load(base)
        if event!="continue":
            raise RuntimeError(f"Pending local profile restoration interrupted by {event}")
        surface=self.touch_reference[2,3]
        if pose[2,3] <= surface-(SEARCH_DEPTH_MM-VELOCITY_DEPTH_TOLERANCE_MM)/1000.:
            # Never rotate an engaged peg following an unverified image.
            raise RuntimeError("Unexpected entry during unverified local Rz; hold for manual clearance")
        if self._ordinary_lateral_peak(sensor,base)>=INSERTION_LATERAL_FORCE_N:
            relief=self._unload_insertion_lateral()
            if relief=="insertion_stalled":
                raise RuntimeError("Local profile recovery lateral force not cleared")
            return None
        restored_in_place = False
        if (self.near_mouth_profile_alignment and not self.fast_profile_rescore
                and pose[2, 3] >= surface - .00035 and abs(sensor[5]) < .2):
            from scipy.spatial.transform import Rotation
            target = pose.copy()
            target[:3, :3] = self.profile_pending_rotation
            residual = Rotation.from_matrix(pose[:3, :3].T @ target[:3, :3]).magnitude()
            try:
                if residual > math.radians(.12):
                    self._move_with_velocity(target, rotate=True, angle_tolerance_deg=.12,
                                             local_search_spin=True)
                restored_in_place = True
            except ProfilePoseNotSettled:
                pass
        if not restored_in_place:
            if not self._lift_until_fine_unloaded():
                return None
            self._restore_lifted_profile_rotation(self.profile_pending_rotation)
        if self.fast_profile_rescore:
            print("Partial entry: short 5-angle recheck at verified clearance",flush=True)
            self._align_profile_spin_lifted(local=True)
            self.local_profile_tracker.reset()
            self.fast_profile_rescore=False
        self.profile_pending_rotation=None
        self.profile_lift_pending=False
        self.profile_verified=True
        self.fast_spin_due=False
        self.profile_position_pass_pending=True
        print("Restored last verified Rz; recontact before next position step",flush=True)
        self._advance_if_unloaded()
        return None

    def _lift_until_fine_unloaded(self, *, min_clearance_m=None):
        """Lift only until fresh near-zero axial force and physical clearance."""
        if self.touch_reference is None or self.velocity_search is None:
            raise RuntimeError("Fine unloaded clearance requires live velocity and surface reference")
        start=self.pose()
        surface=self.touch_reference[2,3]
        up=-start[:3,2]
        if up[2]<math.cos(math.radians(5.)):
            raise RuntimeError("Fine clearance requires near-vertical axial lift")
        if start[2,3]<=surface-(SEARCH_DEPTH_MM-VELOCITY_DEPTH_TOLERANCE_MM)/1000.:
            raise RuntimeError("Fully entered peg must not rotate during search")
        # Zero load alone does not prove geometric clearance. Use a very
        # small margin, retaining the previous 0.2 mm for partial entry.
        partial=start[2,3]<surface-.00035 or self.fast_profile_rescore
        clearance = .0002 if partial else .0001
        if min_clearance_m is not None:
            if not 0. < min_clearance_m <= .0005:
                raise ValueError("Fine clearance exceeds the local lift budget")
            clearance = max(clearance, min_clearance_m)
        min_z=surface+clearance
        max_z=max(start[2,3],min(surface+.0008,start[2,3]+.002*up[2]))
        if min_z>max_z+1e-9:
            raise RuntimeError("Fine unloaded clearance outside reviewed lift bounds")
        self.velocity_search.start()
        deadline=time.monotonic()+8.
        stable=0
        cursor=time.monotonic()
        verifying=False
        try:
            while time.monotonic()<deadline:
                pose=self.pose()
                event,sensor,base=self._force_state(pose)
                if event=="sctc_release":
                    self.velocity_search.send(np.zeros(6))
                    self._release_search_load(base)
                if event!="continue":
                    raise RuntimeError(f"Fine zero-force lift interrupted by {event}")
                lateral=self._ordinary_lateral_peak(sensor,base)
                if lateral>=INSERTION_LATERAL_FORCE_N:
                    return False
                displacement=pose[:3,3]-start[:3,3]
                progress=float(np.dot(displacement,up))
                if (np.linalg.norm(displacement-progress*up)>.0015 or
                    np.dot(-pose[:3,2],up)<math.cos(math.radians(1.))):
                    raise RuntimeError("Fine unloaded lift deviated from verified axial direction")
                clear=(pose[2,3]>=min_z and abs(sensor[2])<=FINE_ZERO_AXIAL_N
                       and lateral<=FINE_ZERO_LATERAL_N and abs(sensor[5])<.2)
                if clear:
                    self.velocity_search.send(np.zeros(6))
                    if not verifying:
                        cursor=time.monotonic()
                        stable=0
                        verifying=True
                    else:
                        frames=self.inputs.force_since(cursor)
                        if frames:
                            cursor=frames[-1][0]
                            for _,raw in frames:
                                w=10*(np.asarray(raw)-self.zero)
                                good=(abs(w[2])<=FINE_ZERO_AXIAL_N and
                                      np.max(np.abs(w[:2]))<=FINE_ZERO_LATERAL_N and abs(w[5])<.2)
                                stable=stable+1 if good else 0
                        if stable>=FINE_CLEAR_FRAMES:
                            print(f"Fine clearance at near-zero load: lifted {progress*1000.:.3f} mm; "
                                  f"Fz {sensor[2]:+.3f} N, lateral peak {lateral:.3f} N",flush=True)
                            return True
                else:
                    verifying=False;stable=0;cursor=time.monotonic()
                    room=max(0.,(max_z-pose[2,3])/up[2])
                    if room<=.000015:
                        self.velocity_search.send(np.zeros(6))
                        raise RuntimeError("Fine lift reached clearance budget without near-zero force")
                    speed=.00065 if abs(sensor[2])>.5 or min_z-pose[2,3]>.0002 else .00025
                    speed=min(speed,6.*room)
                    self.velocity_search.send(np.r_[up*speed,np.zeros(3)])
                time.sleep(.01)
            raise RuntimeError("Fine lift did not confirm unloaded clearance")
        finally:
            if self.velocity_search.active:self.velocity_search.send(np.zeros(6))

    def _fine_scan_micro_lift(self, *, local=False):
        """Unjam fine spin, restore the best measured yaw, then scan in free air."""
        if self.touch_reference is None:
            raise RuntimeError("Fine micro-lift requires a surface reference")
        start = self.pose()
        upward = -start[:3, 2]
        if upward[2] < .95:
            raise RuntimeError("Fine micro-lift requires a near-vertical peg")
        # Cap each lift at 0.5 mm and never accumulate clearance above the
        # established touch plane. All existing force checks remain active.
        event, sensor, base = self._force_state()
        if event == "sctc_release":
            self._release_search_load(base)
        if event != "continue":
            raise RuntimeError(f"Fine micro-lift interrupted by {event}")
        if self.fast_search and self.velocity_search is not None:
            if not self._lift_until_fine_unloaded():
                self.profile_lift_pending=True
                return
            if self.profile_pending_rotation is not None:
                self._restore_lifted_profile_rotation(self.profile_pending_rotation)
                self.profile_pending_rotation=None
            self._align_profile_spin_lifted(local=local)
            self._advance_if_unloaded()
            print("Fine zero-force lift scan finished; recontact",flush=True)
            return
        measured_mm = 0.
        already_clear = (start[2, 3] >= self.touch_reference[2, 3] + .00025
                         and not self._axial_contact(sensor[2]))
        if not already_clear:
            remaining_mm = 1000. * (self.touch_reference[2, 3] + .0008 - start[2, 3]) / upward[2]
            lift_mm = min(.5, remaining_mm)
            if lift_mm < .2:
                raise RuntimeError("Fine micro-lift clearance budget exhausted; no recontact")
            goal = translation_target(start, lift_mm * upward)
            if self.velocity_search is not None:
                actual, _ = self._move_with_velocity(goal, rotate=False)
            else:
                actual, _ = self._position_matrix(goal, duration=1.5)
            measured_mm = 1000. * float(np.dot(actual[:3, 3] - start[:3, 3], upward))
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue":
                raise RuntimeError(f"Fine micro-lift interrupted by {event}")
            print(f"Fine jam micro-lift: requested {lift_mm:.3f} mm; measured {measured_mm:.3f} mm; "
                  f"Fz {sensor[2]:.3f} N", flush=True)
            if measured_mm < .2 or self._axial_contact(sensor[2]):
                raise RuntimeError("Fine micro-lift did not relieve axial contact; no recontact")
        # Never discard an already scored best pose. Restore it while airborne
        # before establishing the anchor for the next complete fine scan.
        if self.profile_pending_rotation is not None:
            self._restore_lifted_profile_rotation(self.profile_pending_rotation)
            self.profile_pending_rotation = None
        self._align_profile_spin_lifted(local=local)
        # An incomplete/failed lifted scan propagates the error and remains
        # lifted. Only a verified best-angle restoration permits recontact.
        self._advance_if_unloaded()
        print("Fine micro-lift scan finished at verified best angle; recontact", flush=True)

    def _restore_lifted_profile_rotation(self, rotation, target_translation=None):
        from scipy.spatial.transform import Rotation

        for attempt in range(2):
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue" or self._axial_contact(sensor[2]) or abs(sensor[5]) >= .2:
                raise RuntimeError("Best-angle restoration is not unloaded; no recontact")
            pose = self.pose()
            delta = Rotation.from_matrix(pose[:3, :3].T @ rotation).as_rotvec()
            q7 = float(self.servo.fa.get_joints()[6])
            margin = math.radians(8.)
            if not -2.8973 + margin <= q7 + delta[2] <= 2.8973 - margin:
                raise RuntimeError("Best lifted fine angle exceeds wrist margin; no recontact")
            position_error = (np.linalg.norm(pose[:3, 3] - target_translation)
                              if target_translation is not None else 0.)
            if np.linalg.norm(delta) <= math.radians(.25) and position_error <= .00025:
                return
            goal = pose.copy()
            goal[:3, :3] = rotation
            if target_translation is not None:
                goal[:3, 3] = target_translation
            self._position_matrix(goal, duration=max(1.8, math.degrees(np.linalg.norm(delta))/4.))
        actual = self.pose()
        residual = Rotation.from_matrix(actual[:3, :3].T @ rotation).magnitude()
        position_error = (np.linalg.norm(actual[:3, 3] - target_translation)
                          if target_translation is not None else 0.)
        if (target_translation is not None and self.velocity_search is not None
                and residual <= math.radians(.5) and .00025 < position_error <= .001):
            # The yaw is already correct. Finish the small XYZ correction
            # through the force-supervised velocity path rather than repeating
            # pose-mode rotation and accumulating another positioning error.
            goal = actual.copy()
            goal[:3, 3] = target_translation
            self._move_with_velocity(goal, rotate=False)
            actual = self.pose()
            residual = Rotation.from_matrix(actual[:3, :3].T @ rotation).magnitude()
            position_error = np.linalg.norm(actual[:3, 3] - target_translation)
        if residual > math.radians(.5) or position_error > .0006:
            raise RuntimeError(f"Best lifted fine pose not restored ({math.degrees(residual):.3f} deg, "
                               f"{position_error*1000:.3f} mm); no recontact")

    def _align_profile_spin_lifted(self, *, local=False, step_deg=FINE_SPIN_STEP_DEG):
        """Score stationary, measured orientations using the coarse position path."""
        from scipy.spatial.transform import Rotation

        if self.velocity_search is not None:
            self.velocity_search.stop()
        anchor = self.pose()
        anchor_q = np.asarray(self.servo.fa.get_joints(),dtype=float)
        q7_anchor = float(anchor_q[6])
        use_wrist = bool(self.loop.config.get("coarse_wrist_only"))
        margin = math.radians(8.)
        scan_range = 1. if local else FINE_SPIN_RANGE_DEG
        angles = np.arange(-scan_range, scan_range + step_deg / 2., step_deg)
        feasible = {float(a) for a in angles
                    if -2.8973 + margin <= q7_anchor + math.radians(a) <= 2.8973 - margin}
        direction = 1. if q7_anchor <= 0. else -1.
        steps = [direction * a for a in np.arange(step_deg, scan_range + step_deg / 2., step_deg)]
        path = [float(a) for a in angles] if use_wrist else [0.] + steps + [-a for a in steps]
        scores = []

        def check_clear():
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue":
                raise RuntimeError(f"Lifted fine spin interrupted by {event}")
            if self._axial_contact(sensor[2]) or abs(sensor[5]) >= .2:
                raise RuntimeError("Lifted fine spin is not unloaded; no recontact")

        for angle in path:
            if angle not in feasible:
                continue
            check_clear()
            goal = anchor.copy()
            goal[:3, :3] = anchor[:3, :3] @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
            current = self.pose()
            relative = Rotation.from_matrix(current[:3, :3].T @ goal[:3, :3]).as_rotvec()
            q7 = float(self.servo.fa.get_joints()[6])
            if not -2.8973 + margin <= q7 + relative[2] <= 2.8973 - margin:
                continue
            if (np.linalg.norm(relative) > math.radians(.08)
                    or np.linalg.norm(current[:3, 3] - goal[:3, 3]) > .00015):
                if use_wrist:
                    target_q = anchor_q.copy(); target_q[6] += math.radians(angle)
                    self._coarse_wrist_move(target_q, goal)
                else:
                    self._position_matrix(goal, duration=max(1.8, math.degrees(np.linalg.norm(relative))/4.))
            reached = self.pose()
            rv = Rotation.from_matrix(anchor[:3, :3].T @ reached[:3, :3]).as_rotvec()
            actual_deg = math.degrees(rv[2])
            if (np.linalg.norm(reached[:3, 3] - anchor[:3, 3]) > .001
                    or math.degrees(np.linalg.norm(rv[:2])) > .5
                    or abs(actual_deg - angle) > .75):
                print(f"Lifted fine sample skipped: target {angle:+.2f}, actual {actual_deg:+.2f} deg", flush=True)
                continue
            values = []
            for _ in range(1):
                check_clear()
                try:
                    observation = self._observe_search(time.monotonic())
                except RuntimeError as exc:
                    if str(exc) != "No fresh post-settle Kinect frame":
                        raise
                    break
                observed = self.pose()
                drift_deg = math.degrees(Rotation.from_matrix(reached[:3, :3].T @ observed[:3, :3]).magnitude())
                if np.linalg.norm(observed[:3, 3] - reached[:3, 3]) > .0003 or drift_deg > .35:
                    break
                metric = observation.get("rotation") or {}
                error, coverage = metric.get("profile_score_px"), metric.get("profile_coverage")
                if (error is None or coverage is None or not math.isfinite(error)
                        or error < 0 or not math.isfinite(coverage) or not 0 <= coverage <= 1):
                    break
                values.append((error, coverage))
            if len(values) != 1:
                print(f"Lifted fine sample not stationary/valid at {actual_deg:+.2f} deg; skip", flush=True)
                continue
            error, coverage = map(float, np.median(values, axis=0))
            scores.append((error, coverage, actual_deg, reached[:3, :3].copy(),
                           np.asarray(self.servo.fa.get_joints(),dtype=float)))
            print(f"Lifted fine sample target {angle:+.2f}, measured {actual_deg:+.3f} deg: "
                  f"E={error:.3f} px C={coverage:.3f}", flush=True)
        if not scores:
            raise RuntimeError("No valid lifted fine samples; no recontact")
        best, raw_best = choose_stable_fine_angle(scores)
        print(f"Fine score minimum {raw_best[2]:+.3f} deg E={raw_best[0]:.3f} C={raw_best[1]:.3f}; "
              f"exact minimum selected {best[2]:+.3f} deg E={best[0]:.3f} C={best[1]:.3f}", flush=True)
        if use_wrist:
            best_pose=anchor.copy();best_pose[:3,:3]=best[3]
            self._coarse_wrist_move(best[4],best_pose)
        self._restore_lifted_profile_rotation(best[3], anchor[:3, 3])
        check_clear()
        # Confirm the best orientation before allowing physical contact again.
        measured = [row[2] for row in scores]
        if (len(scores) < max(3, math.ceil(len(feasible)/2))
                or (any(a < 0 for a in feasible) and not any(a < -.2 for a in measured))
                or (any(a > 0 for a in feasible) and not any(a > .2 for a in measured))):
            raise RuntimeError("Insufficient stationary samples on both reachable sides; no recontact")
        self.profile_pending_rotation = None
        self.profile_verified = True
        if not local:
            self.local_profile_ready=True
            self.fast_spin_due=False
        self.profile_mismatch_count = 0
        print(f"Lifted fine scan selected measured {best[2]:+.3f} deg: E={best[0]:.3f} px "
              f"C={best[1]:.3f}; valid {len(scores)}/{len(feasible)} samples", flush=True)
        return best[0]

    def _align_profile_spin(self):
        from scipy.spatial.transform import Rotation

        anchor = self.pose()

        def check_force():
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
                raise ReplanAfterRelease("SCTC during fine scan; refresh centroid")
            mz = sensor[5]
            if event != "continue":
                raise RuntimeError(f"Profile spin interrupted: {event}, Mz={mz:.3f}")
            if abs(mz) >= .2:
                raise ProfilePoseNotSettled(f"Mz={mz:.3f} Nm during fine spin")

        def probe(angle, *, score=True):
            check_force()
            goal = anchor.copy()
            goal[:3, :3] = anchor[:3, :3] @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
            actual = self.pose()
            local_delta = Rotation.from_matrix(actual[:3, :3].T @ goal[:3, :3]).as_rotvec()
            q7 = float(self.servo.fa.get_joints()[6])
            margin = math.radians(8.)
            if not -2.8973 + margin <= q7 + local_delta[2] <= 2.8973 - margin:
                raise ProfilePoseNotSettled(f"Joint-7 travel unavailable at {angle:+.1f} deg")

            def pose_error():
                actual = self.pose()
                position_mm = 1000 * np.linalg.norm(actual[:3, 3] - goal[:3, 3])
                angle_error = Rotation.from_matrix(goal[:3, :3] @ actual[:3, :3].T).as_rotvec()
                return position_mm, angle_error

            def check_pose():
                position_mm, angle_error = pose_error()
                residual_deg = math.degrees(np.linalg.norm(angle_error))
                if position_mm > 1. or residual_deg > .5:
                    raise ProfilePoseNotSettled(f"{position_mm:.3f} mm, {residual_deg:.3f} deg")

            position_mm, angle_error = pose_error()
            if position_mm > .12 or np.linalg.norm(angle_error) > math.radians(.25):
                try:
                    if self.velocity_search is not None:
                        self._move_with_velocity(goal, rotate=True, angle_tolerance_deg=.15)
                    elif self.continuous_search:
                        self._move_in_search(goal, use_rotation=True)
                    else:
                        self._position_matrix(goal, duration=1.2)
                except RuntimeError as exc:
                    if str(exc).startswith("Velocity target did not settle"):
                        raise ProfilePoseNotSettled(str(exc)) from exc
                    raise
                if self.entry_benchmark not in ("fast", "local", "warm", "reactive", "reactive_guard"):
                    time.sleep(.15)
            if score:
                # Associate the image with the reached pose, even when the
                # commanded angle was missed. Keep the original XYZ reference.
                reached = self.pose()
                reached_angle = Rotation.from_matrix(anchor[:3, :3].T @ reached[:3, :3]).as_rotvec()
                realized_deg = math.degrees(reached_angle[2])
                if abs(realized_deg - angle) > .25 or math.degrees(np.linalg.norm(reached_angle[:2])) > .5:
                    raise ProfilePoseNotSettled(f"Fine sample angle: requested {angle:+.1f}, measured {realized_deg:+.3f} deg")
                goal[:3, :3] = reached[:3, :3]
            else:
                realized_deg = angle
            check_pose()

            velocity = self.velocity_search
            hold = velocity is not None and velocity.active

            def hold_angle():
                check_force()
                position_mm, angle_error = pose_error()
                if position_mm > 1.:
                    raise ProfilePoseNotSettled(f"{position_mm:.3f} mm during profile capture")
                correction = angle_error * min(4., .035 / max(np.linalg.norm(angle_error), 1e-12))
                velocity.send(np.r_[np.zeros(3), correction])

            values = []
            try:
                for _ in range(3 if score else int(hold)):
                    if hold:
                        observation = self.inputs.observe_after(time.monotonic(), timeout=2., service_motion=hold_angle)
                    else:
                        observation = self._observe_search(time.monotonic())
                    check_pose()
                    metric = observation.get("rotation") or {}
                    if metric.get("profile_score_px") is not None:
                        values.append((metric["profile_score_px"], metric["profile_coverage"]))
            finally:
                if hold and velocity.active:
                    velocity.send(np.zeros(6))
            if not score:
                return None
            result = tuple(np.median(values, axis=0)) if len(values) == 3 else (math.inf, 0.)
            print(f"Profile spin tool Z offset requested {angle:+.1f}, measured {realized_deg:+.2f} deg: "
                  f"{result[0]:.3f} px, "
                  f"coverage {result[1]:.3f}", flush=True)
            return (*result, realized_deg)

        angles = np.arange(-FINE_SPIN_RANGE_DEG, FINE_SPIN_RANGE_DEG + FINE_SPIN_STEP_DEG / 2,
                           FINE_SPIN_STEP_DEG)
        q7_anchor = float(self.servo.fa.get_joints()[6])
        margin = math.radians(8.)
        feasible = {float(angle) for angle in angles
                    if -2.8973 + margin <= q7_anchor + math.radians(angle) <= 2.8973 - margin}
        if len(feasible) != len(angles):
            print(f"Fine scan joint-7 travel permits {len(feasible)}/{len(angles)} samples", flush=True)
        # Start at the present angle and step toward the side with more joint
        # travel. Cross to the other side in the same 0.5-degree increments.
        direction = 1. if q7_anchor <= 0. else -1.
        steps = [direction * a for a in np.arange(FINE_SPIN_STEP_DEG,
                                                FINE_SPIN_RANGE_DEG + FINE_SPIN_STEP_DEG / 2,
                                                FINE_SPIN_STEP_DEG)]
        path = [0.] + steps + list(reversed([0.] + steps[:-1])) + [-a for a in steps]
        scores = {}
        last_angle = 0.
        try:
            for angle in path:
                if angle not in feasible:
                    continue
                if angle in scores:
                    probe(angle, score=False)
                else:
                    error, coverage, realized_deg = probe(angle)
                    if math.isfinite(error) and error >= 0 and math.isfinite(coverage) and 0 <= coverage <= 1:
                        scores[angle] = (error, coverage, realized_deg)
                last_angle = angle
            if not scores:
                raise ProfilePoseNotSettled("No valid fine-scan contours")
            error, coverage, selected_deg = min(scores.values(), key=lambda row: (row[0], -row[1]))
            # Return to the best measured angle in small, force-supervised increments.
            while abs(selected_deg - last_angle) > FINE_SPIN_STEP_DEG:
                last_angle += math.copysign(FINE_SPIN_STEP_DEG, selected_deg-last_angle)
                probe(last_angle, score=False)
            probe(selected_deg, score=False)
        except (ProfilePoseNotSettled, ReplanAfterRelease, VelocitySkillEnded):
            best = min(scores.values(), key=lambda row: (row[0], -row[1])) if scores else None
            selected_deg = best[2] if best else 0.
            self.profile_pending_rotation = anchor[:3, :3] @ Rotation.from_euler(
                "z", selected_deg, degrees=True).as_matrix()
            print(f"Interrupted fine scan retains best measured offset {selected_deg:+.2f} deg "
                  f"from {len(scores)} samples", flush=True)
            raise
        self.profile_verified = True
        self.local_profile_ready=True
        self.fast_spin_due=False
        self.profile_mismatch_count = 0
        print(f"Fine scan selected measured tool Z offset {selected_deg:+.2f} deg: "
              f"E={error:.3f} px, coverage={coverage:.3f}, "
              f"samples={len(scores)}/{len(angles)}", flush=True)
        return error

    def _log_alignment(self, stage, pose=None, observation=None):
        error = None
        if pose is None:
            pose = self.pose()
            try:
                observation = self._observe_search(time.monotonic(), timeout=.55)
            except (ReplanAfterRelease, VelocitySkillEnded):
                raise
            except RuntimeError as exc:
                # Alignment logging is diagnostic, not a motion decision. A
                # missed frame is recorded; the next control cycle waits for
                # a fresh image while maintaining the original force guard.
                if str(exc) != "No fresh post-settle Kinect frame" and (
                        self.continuous_search and (self.servo.dynamic_active or
                        (self.velocity_search is not None and self.velocity_search.active))):
                    raise
                error = str(exc)
        metric = (observation or {}).get("rotation") or {}
        record = {
            "stage": stage,
            "xyz_mm": (pose[:3, 3] * 1000).tolist(),
            "rotation_base_from_tool": pose[:3, :3].tolist(),
            "dx_px": metric.get("centroid_dx_px"),
            "dy_px": metric.get("centroid_dy_px"),
            "overlap": metric.get("overlap"),
            "vision_error": error,
        }
        print("Alignment", json.dumps(record), flush=True)

    def _near_x_overshoot_detected(self, pose, metric, candidate):
        """Detect overshoot using the existing image command, not a stored world target."""
        if not self.loop.coarse_done or not self.profile_verified or self.touch_reference is None:
            return False
        command = (candidate or {}).get("move_cmd", "")
        words = set(command.split(","))
        if command == "probe_base_minus_x" or "w" in words:
            self.near_x_seen_minus = True
        depth = 1000.*(self.touch_reference[2,3] - pose[2,3])
        near = (-.25 <= depth <= .65
                and metric.get("overlap", 0.) >= .80
                and metric.get("guidance_overlap", 0.) >= .90
                and metric.get("centroid_error_px", float("inf")) <= 12.)
        if not near:
            self.near_x_cycles = 0
            self.near_x_positive_votes = 0
            return False
        self.near_x_cycles += 1
        # A series of +X image requests after -X probing establishes reversal.
        positive = "s" in words and "w" not in words
        self.near_x_positive_votes += int(positive)
        if (positive and self.near_x_seen_minus and self.near_x_recovery_count < 4
                and self.near_x_cycles >= 12 and self.near_x_positive_votes >= 4):
            self.near_x_recovery_count += 1
            # The original image-space error remains the feedback. Each new
            # correction is bounded; no second action without new evidence.
            error_y = max(0., float(metric.get("centroid_dy_px", 0.)))
            correction = float(np.clip(.12 * error_y, .25, .7))
            print(f"Near-hole visual -X overshoot recovery {self.near_x_recovery_count}/4: "
                  f"{self.near_x_cycles} near observations, {self.near_x_positive_votes} +X requests; "
                  f"correction {correction:.3f} mm", flush=True)
            self.near_x_cycles = 0
            self.near_x_positive_votes = 0
            return correction
        return False

    def operator_x_correction(self, correction_mm):
        self._near_mouth_x_correction(correction_mm, source="operator")

    def _near_mouth_x_correction(self, correction_mm, *, source):
        """One bounded near-mouth correction; retain the original force zero."""
        if self.loop.stage.phase != "search" or self.touch_reference is None:
            raise RuntimeError("Operator correction requires confirmed search phase")
        start = self.pose()
        depth_mm = 1000. * (self.touch_reference[2, 3] - start[2, 3])
        if not -.25 <= depth_mm <= .65 or -start[2, 2] < .99 or not 0 < correction_mm <= 1.:
            raise RuntimeError("Operator correction outside the reviewed near-mouth band")
        def sample():
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue" or abs(sensor[5]) >= .2:
                raise RuntimeError(f"Near-mouth correction held for {event}; Mz={sensor[5]:.3f}")
            pose = self.pose()
            if self.record is not None:
                _, wrench = wrench_control_frames(sensor, pose[:3, :3], self.loop.aligned)
                self.record.sample(1, pose, wrench)
            return sensor
        try:
            sample()
            # Relieve face contact with a single small vertical lift; no change of Rz.
            clear_goal = translation_target(start, np.array([0., 0., .5]))
            self._move_with_velocity(clear_goal, rotate=False)
            if self._axial_contact(sample()[2]):
                raise RuntimeError("Operator micro-lift did not remove face contact")
            airborne_start = self.pose()
            self._position_xy(np.array([correction_mm, 0., 0.]), keep_airborne=True)
            sample()
            actual = 1000. * (self.pose()[:3, 3] - airborne_start[:3, 3])
            if not max(.10, correction_mm*.5) <= actual[0] <= correction_mm+.30 or abs(actual[1]) > .3:
                raise RuntimeError(f"Operator X correction measured out of range: {actual.tolist()}")
            print(f"{source}-guided +X correction measured mm", actual.tolist(),
                  "unchanged Rz; force-guided descent", flush=True)
            self._advance_if_unloaded()
            sample()
        except BaseException:
            if self.velocity_search is not None:
                self.velocity_search.stop()
            raise

    def _position_xy(self, delta_mm, *, keep_airborne=False, surface_speed_mps=.0014, xy_tolerance_m=.00012):
        if (self.entry_benchmark == "reactive_guard" and np.linalg.norm(delta_mm) > .55
                and self._same_blocked_direction(delta_mm)):
            delta_mm = delta_mm * (.55 / np.linalg.norm(delta_mm))
            self.blocked_retry_steps += 1
        continuous = (self.continuous_search and self.loop.stage.phase == "search"
                      and (self.loop.coarse_done or self.velocity_search is not None))
        if self.entry_benchmark == "baseline" and not self.loop.coarse_done:
            continuous = False
        if self.entry_benchmark:
            self.benchmark_xy_steps += 1
        if self.servo.dynamic_active and not continuous:
            self.servo.stop("xy_position_control")
        start = self.pose()
        if self.fbta_motion_mode=="sequential":
            delta_mm=local_tangent_from_base_xy(delta_mm[:2],start[:3,:3])
        goal = translation_target(start, delta_mm)
        face = (not keep_airborne and continuous and self.velocity_search is not None and self.touch_reference is not None
                and start[2,3] <= self.touch_reference[2,3] + .0005)
        if face:
            actual, reason = self._move_surface_xy(goal, speed_limit_mps=surface_speed_mps,
                                                   xy_tolerance_m=xy_tolerance_m)
        elif continuous:
            actual, reason = self._move_in_search(goal, use_rotation=False)
        else:
            actual, reason = self._position_matrix(goal, duration=1.2)
        actual_mm = 1000 * (actual[:3, 3] - start[:3, 3])
        print("XY requested and measured mm", delta_mm.tolist(), actual_mm.tolist(), flush=True)
        if not face and np.dot(actual_mm[:2], delta_mm[:2]) <= 0:
            raise RuntimeError("Measured XY motion did not advance in the requested direction")

    def _move_surface_xy(self, goal, *, speed_limit_mps=.0014, xy_tolerance_m=.00012):
        """Move tangentially while regulating normal contact, not fixed Z."""
        if not 0. < speed_limit_mps <= .0019:
            raise ValueError("Surface speed outside reviewed Cartesian velocity envelope")
        if self.servo.dynamic_active:
            self.servo.stop("surface_contact_handoff")
        self.velocity_search.start()
        ref=self.touch_reference[2,3]
        floor=ref-(SEARCH_DEPTH_MM if self.loop.coarse_done else .2)/1000.
        ceiling=ref+.0012
        deadline=time.monotonic()+6.
        last_phase=None
        while time.monotonic()<deadline:
            pose=self.pose()
            event,sensor,base=self._force_state(pose)
            if event=="sctc_release":
                self._release_search_load(base)
            if event!="continue":raise RuntimeError(event)
            pressure=-sensor[2]
            if self.loop.coarse_done and pose[2,3]<=floor+VELOCITY_DEPTH_TOLERANCE_MM/1000.:
                self.velocity_search.send(np.zeros(6))
                return pose,"face_depth_gate"
            lateral=self._ordinary_lateral_peak(sensor,base)
            if (self.loop.coarse_done and self.fast_search and self.near_mouth_profile_alignment
                    and lateral >= SEARCH_LATERAL_FORCE_N):
                self.velocity_search.send(np.zeros(6))
                self._unload_insertion_lateral(trigger_n=SEARCH_LATERAL_FORCE_N)
                raise ReplanAfterRelease("Get a fresh observation after surface lateral unloading")
            error=goal[:2,3]-pose[:2,3]
            e=np.linalg.norm(error)
            if e<=xy_tolerance_m and 1.<=pressure<=3.:
                self.velocity_search.send(np.zeros(6))
                return pose,"face_xy_reached"
            vz,scale=surface_contact_velocity(sensor[2],lateral,
                                               pose[2,3],floor,ceiling)
            # Before coarse scan the old 0.2 mm depth bound still applies.
            # If that bound is reached in free air, permit slow XY only.
            if (not self.loop.coarse_done and pressure<1. and pose[2,3]<=floor+.00002
                    and lateral<SEARCH_LATERAL_FORCE_N):
                scale=.25
            xy_cap=min(speed_limit_mps,math.sqrt(max(0.,.002**2-vz**2)))
            xy=error*min(4.,xy_cap/max(e,1e-12))*scale
            if e<=xy_tolerance_m:xy=np.zeros(2)
            if self.fbta_motion_mode=="sequential":
                linear,phase=segmented_surface_command(xy,vz,pressure,pose[:3,:3])
                if last_phase!=phase:
                    self.velocity_search.send(np.zeros(6))
                    last_phase=phase
                linear*=min(1.,.002/ max(np.linalg.norm(linear),1e-12))
                self._send_tracking_velocity(linear,np.zeros(3))
            else:
                self._send_tracking_velocity(np.r_[xy,vz],np.zeros(3))
            time.sleep(.01)
        self.velocity_search.send(np.zeros(6))
        return self.pose(),"face_refresh"

    def _spiral_depth_reached(self, pose, floor):
        return pose[2,3]<=floor+VELOCITY_DEPTH_TOLERANCE_MM/1000.

    def _spiral_probe(self, floor):
        """Press after the waypoint; when unloaded keep descending to entry."""
        pose=self.pose()
        if self._spiral_depth_reached(pose,floor):return True
        event,sensor,base=self._force_state(pose)
        if event=="sctc_release":self._release_search_load(base)
        if event!="continue":raise RuntimeError(event)
        if max(abs(base[0]),abs(base[1]))>=INSERTION_LATERAL_FORCE_N:
            self._unload_insertion_lateral()
            return False
        if self._axial_contact(sensor[2]):return False
        if max(abs(base[0]),abs(base[1]))>=SEARCH_LATERAL_FORCE_N:return False
        if self.near_mouth_profile_alignment:
            goal,axis=insertion_axial_target(pose,floor)
        else:
            goal=pose.copy();goal[2,3]=floor
            axis=None
        actual,reason=self._move_with_velocity(goal,rotate=False,contact=True,contact_speed_mps=.0005,
                                               contact_axis=axis)
        return self._spiral_depth_reached(actual,floor)

    def _spiral_xy_step(self, target_xy, center, floor, ceiling):
        """At most one short tangential movement under low axial pressure."""
        start=self.pose()
        err=np.asarray(target_xy)-start[:2,3]
        e=np.linalg.norm(err)
        # A skipped or unloaded waypoint must not create a long jump.
        goal=start[:2,3]+err*min(1.,.00025/max(e,1e-12))
        deadline=time.monotonic()+1.7
        last_phase=None
        while time.monotonic()<deadline:
            pose=self.pose()
            if np.linalg.norm(pose[:2,3]-center)>.0016:
                raise RuntimeError("Near-mouth spiral left reviewed local corridor")
            if self._spiral_depth_reached(pose,floor):
                self.velocity_search.send(np.zeros(6));return "entered"
            event,sensor,base=self._force_state(pose)
            if event=="sctc_release":self._release_search_load(base)
            if event!="continue":raise RuntimeError(event)
            lateral=max(abs(base[0]),abs(base[1]))
            if lateral>=INSERTION_LATERAL_FORCE_N:
                self.velocity_search.send(np.zeros(6))
                self._unload_insertion_lateral()
                return "lateral_relief"
            pressure=-sensor[2]
            if pressure<1.:
                self.velocity_search.send(np.zeros(6));return "probe"
            err=goal-pose[:2,3];e=np.linalg.norm(err)
            if e<=.000065:
                self.velocity_search.send(np.zeros(6));return "reached"
            # In the final search use approximately 1–1.5 N face
            # contact; correct only excess pressure, never actively lift far.
            vz=min(.0003,max(0.,(pressure-1.5)*.00025),
                   max(0.,ceiling-pose[2,3])*4.)
            scale=max(0.,min(1.,(4.-pressure)/2.))
            xy=err*min(6.,.0009/max(e,1e-12))*scale
            if self.near_mouth_profile_alignment:
                linear,phase=segmented_surface_command(xy,vz,pressure,pose[:3,:3])
                if phase!=last_phase:
                    self.velocity_search.send(np.zeros(6))
                    last_phase=phase
            else:
                linear=np.r_[xy,vz]
            self._send_tracking_velocity(linear,np.zeros(3))
            time.sleep(.01)
        self.velocity_search.send(np.zeros(6))
        return "refresh"

    def _run_surface_x_probe(self, center):
        """Settle visual Y and verify contact at each fixed X waypoint."""
        surface = self.touch_reference[2, 3]
        floor = surface - SEARCH_DEPTH_MM / 1000.
        offsets_mm = -SURFACE_PROBE_STEP_MM * np.arange(SURFACE_X_PROBE_STEPS + 1)
        y_goal = center[1]
        print(f"Surface X probe visual start XY {center * 1000.} mm", flush=True)
        for offset in offsets_mm:
            needs_clearance = False
            target = np.array([center[0] + offset / 1000., y_goal])
            corrections = 0
            attempt = 0
            while attempt < 3:
                attempt += 1
                try:
                    goal = self.pose()
                    if self._spiral_depth_reached(goal, floor):
                        return
                    if needs_clearance:
                        if not self._lift_until_fine_unloaded(min_clearance_m=.00035):
                            self._unload_insertion_lateral(trigger_n=SEARCH_LATERAL_FORCE_N)
                            continue
                        goal = self.pose()
                        goal[:2, 3] = target
                        pose, outcome = self._move_with_velocity(goal, rotate=False, view_probe_xy=True)
                        if isinstance(outcome, str) or np.linalg.norm(pose[:2, 3] - target) > VIEW_AXIS_XY_TOLERANCE_M:
                            continue
                    else:
                        goal[:2, 3] = target
                        pose, outcome = self._move_surface_xy(goal, xy_tolerance_m=.00005)
                        if outcome not in ("face_xy_reached", "face_depth_gate"):
                            continue
                    if self._spiral_depth_reached(pose, floor):
                        print(f"Surface X probe verified entry at offset {offset:+.2f} mm", flush=True)
                        return
                    pose, outcome = self._probe_view_axis_depth(floor)
                    if self._spiral_depth_reached(pose, floor):
                        print(f"Surface X probe verified entry at offset {offset:+.2f} mm", flush=True)
                        return
                    if outcome != "contact":
                        continue
                    y_errors = []
                    settled = time.monotonic()
                    for _ in range(SURFACE_PROBE_Y_FRAMES):
                        observation = self._observe_search(settled)
                        settled = time.monotonic()
                        metric = (observation or {}).get("rotation") or {}
                        error_y = view_transverse_error_mm(metric, self.fast_calibration,
                                                           scale_partial_overlap=True)
                        if error_y is not None:
                            y_errors.append(error_y)
                    if len(y_errors) != SURFACE_PROBE_Y_FRAMES:
                        continue
                    error_y = float(np.median(y_errors))
                    if abs(error_y) > SURFACE_PROBE_Y_TOLERANCE_MM:
                        if corrections >= SURFACE_PROBE_Y_CORRECTIONS:
                            raise RuntimeError(f"Surface X probe Y did not settle at offset {offset:+.2f} mm")
                        correction_y = float(np.clip(.5 * error_y, -SURFACE_PROBE_Y_MAX_STEP_MM,
                                                     SURFACE_PROBE_Y_MAX_STEP_MM))
                        target[1] = self.pose()[1, 3] + correction_y / 1000.
                        corrections += 1
                        attempt = 0
                        needs_clearance = False
                        print(f"Surface X probe offset {offset:+.2f} mm; median Y error {error_y:+.3f} mm; "
                              f"correct Y {correction_y:+.3f} mm with X held", flush=True)
                        continue
                    pose, outcome = self._probe_view_axis_depth(floor)
                    if self._spiral_depth_reached(pose, floor):
                        print(f"Surface X probe verified entry at offset {offset:+.2f} mm", flush=True)
                        return
                    if outcome != "contact":
                        continue
                    y_goal = target[1]
                    depth_mm = (surface - pose[2, 3]) * 1000.
                    sensor = self.wrench()
                    print(f"Surface X probe offset {offset:+.2f} mm; measured XY {pose[:2, 3] * 1000.} mm; "
                          f"depth {depth_mm:.3f} mm; pressure {-sensor[2]:.2f} N; "
                          f"median Y error {error_y:+.3f} mm", flush=True)
                    if self.record is not None:
                        _, aligned = wrench_control_frames(sensor, pose[:3, :3], self.loop.aligned)
                        self.record.sample(1, pose, aligned)
                    break
                except ReplanAfterRelease:
                    needs_clearance = True
                    print(f"Surface X probe offset {offset:+.2f} mm replan {attempt}/3 after force relief", flush=True)
            else:
                raise RuntimeError(f"Surface X probe could not verify offset {offset:+.2f} mm")
        raise RuntimeError(f"Surface X probe completed {-offsets_mm[-1]:.2f} mm along -X without measured entry")

    def _run_view_axis_search(self, waypoints, *, center=None, start_at=1):
        """Reach and verify each planned XY before probing the surface."""
        start = self.pose()
        if center is None:
            center = start[:2, 3].copy()
        surface = self.touch_reference[2, 3]
        floor = surface - SEARCH_DEPTH_MM / 1000.
        if self.servo.dynamic_active:
            self.servo.stop("view_axis_handoff")
        try:
            for index, offset in enumerate(waypoints[start_at - 1:], start_at):
                label = f"{index}/{len(waypoints)}"
                target = center + offset / 1000.
                for attempt in range(1, 4):
                    try:
                        if self._spiral_depth_reached(self.pose(), floor):
                            return
                        if not self._lift_until_fine_unloaded(min_clearance_m=.00035):
                            self._unload_insertion_lateral()
                            continue
                        goal = self.pose()
                        if np.linalg.norm(goal[:2, 3] - center) > .0016:
                            raise RuntimeError(f"View-axis waypoint {index} left the local search corridor")
                        goal[:2, 3] = target
                        _, outcome = self._move_with_velocity(goal, rotate=False, view_probe_xy=True)
                        measured = self.pose()
                        error_mm = np.linalg.norm(measured[:2, 3] - target) * 1000.
                        if isinstance(outcome, str) or error_mm > VIEW_AXIS_XY_TOLERANCE_M * 1000.:
                            print(f"View-axis waypoint {label} retry {attempt}: "
                                  f"{outcome if isinstance(outcome, str) else 'unsettled XY'}, "
                                  f"XY error {error_mm:.3f} mm", flush=True)
                            continue
                        print(f"View-axis waypoint {label} reached: "
                              f"target {target * 1000.} mm; measured {measured[:2, 3] * 1000.} mm",
                              flush=True)
                        # Use the force-supervised touchdown result at the
                        # instant of contact, before elastic load relaxes.
                        pose, outcome = self._probe_view_axis_depth(floor)
                        if self._spiral_depth_reached(pose, floor):
                            print(f"View-axis waypoint {index}: verified entry", flush=True)
                            return
                        if outcome != "contact":
                            print(f"View-axis waypoint {label} retry {attempt}: "
                                  f"downward result {outcome}", flush=True)
                            continue
                        depth_mm = (surface - pose[2, 3]) * 1000.
                        sensor = self.wrench()
                        print(f"View-axis waypoint {label} probed: "
                              f"depth {depth_mm:.3f} mm; pressure {-sensor[2]:.2f} N",
                              flush=True)
                        if self.record is not None:
                            _, aligned = wrench_control_frames(sensor, pose[:3, :3], self.loop.aligned)
                            self.record.sample(1, pose, aligned)
                        break
                    except VelocitySkillEnded:
                        if not self.loop.config.get("recover_velocity_end"):
                            raise
                        self._recover_clean_velocity_end()
                        print(f"View-axis waypoint {label} retry {attempt}: "
                              "velocity skill ended; idle verified", flush=True)
                    except ReplanAfterRelease:
                        print(f"View-axis waypoint {label} retry {attempt}: SCTC release",
                              flush=True)
                else:
                    raise RuntimeError(f"View-axis waypoint {label} could not be verified")
        finally:
            if self.velocity_search.active:
                self.velocity_search.send(np.zeros(6))

    def _probe_view_axis_depth(self, floor):
        pose = self.pose()
        goal, axis = insertion_axial_target(pose, floor)
        return self._move_with_velocity(goal, rotate=False, contact=True,
                                        contact_speed_mps=.00018, contact_axis=axis)

    def _run_near_mouth_spiral(self, *, radius_mm=1., hold_on_progress=False, x_only=False):
        """Free from visual waits: measured XY microstep, press, repeat."""
        self.near_spiral_attempts+=1
        start=self.pose()
        center=start[:2,3].copy()
        ref=self.touch_reference[2,3]
        floor=ref-SEARCH_DEPTH_MM/1000.
        ceiling=ref+.0012
        if x_only:
            offsets = [0., .15, .30, .15, 0., -.15, -.30, -.15, 0.]
            points = np.column_stack((offsets, np.zeros(len(offsets))))
            print("Near-mouth X probes: nine waypoints within +/-0.30 mm", flush=True)
        else:
            points=near_mouth_spiral_points(radius_mm,.2,.3)
            print(f"Near-mouth spiral {self.near_spiral_attempts}: {len(points)} waypoints, "
                  f"radius {radius_mm:.2f} mm, pitch 0.3 mm, spacing 0.2 mm",flush=True)
        if self.servo.dynamic_active:self.servo.stop("spiral_handoff")
        self.velocity_search.start()
        try:
            for i,offset in enumerate(points):
                try:
                    # Take the first probe at the visual center itself.
                    if i and self._spiral_xy_step(center+offset/1000.,center,floor,ceiling)=="entered":
                        print("Spiral entry during lateral step",i,flush=True);return
                    if self._spiral_probe(floor):
                        print("Spiral entry: reached existing depth gate at waypoint",i,flush=True);return
                except ReplanAfterRelease:
                    print("Spiral waypoint unloaded by SCTC; proceed from fresh pose",i,flush=True)
                    continue
                pose=self.pose()
                sensor=self.wrench()
                print(f"Spiral waypoint {i+1}/{len(points)}: pressure {-sensor[2]:.2f} N "
                      f"depth {(ref-pose[2,3])*1000.:.3f} mm",flush=True)
                if self.record is not None:
                    _,aligned=wrench_control_frames(sensor,pose[:3,:3],self.loop.aligned)
                    self.record.sample(1,pose,aligned)
                if hold_on_progress and start[2,3] - pose[2,3] >= .00015 and max(abs(sensor[:2])) < SEARCH_LATERAL_FORCE_N:
                    print(f"Near-mouth XY search retained waypoint {i+1}; measured depth increased",flush=True)
                    return
            if hold_on_progress:
                print("Bounded near-mouth XY search found no deeper waypoint",flush=True)
                return
            print("Spiral exhausted without entry; request fresh fine profile",flush=True)
            self.profile_verified=False
            self.profile_lift_pending=True
        finally:
            if self.velocity_search.active:self.velocity_search.send(np.zeros(6))

    def _move_in_search(self, goal, *, use_rotation):
        if self.velocity_search is not None:
            return self._move_with_velocity(goal, rotate=use_rotation)
        if not self.servo.dynamic_active:
            self._start_servo()
        return self.move_and_settle(goal, use_rotation=use_rotation)

    def _track_intersection(self, observation):
        from franka_trial_targets import centroid_translation_mm

        if self.servo.dynamic_active:
            self.servo.stop("velocity_handoff")
        self.velocity_search.start()
        self.benchmark_xy_steps += 1
        start = time.monotonic()
        pose = self.pose()
        last_xy = pose[:2, 3].copy()
        distance = 0.
        floor = self.touch_reference[2, 3] - SEARCH_DEPTH_MM / 1000.
        contact = self.loop.config["surface_contact_axial_fz_N"]
        stamp = start
        snapshot = self.inputs.latest_observation()
        generation = snapshot[1] if snapshot else 0
        cautious = False
        motion_phase=None
        gate = None
        guard_status = guard_force = None
        if self.loop.config.get("frame_force_tracking"):
            self._service_search_motion()
            def map_force(raw):
                compensated = 10 * (np.asarray(raw) - self.zero)
                return wrench_control_frames(compensated, pose[:3, :3], self.loop.aligned)[0][:3]
            gate = TrackingForceGate(self.velocity_search.send, map_force)
            self.tracking_force_gate = gate
        try:
            while True:
                expired = time.monotonic() - start >= 1.5
                if gate is None:
                    if expired:
                        break
                    event, sensor, base = self._force_state()
                    if event == "sctc_release":
                        self._release_search_load(base)
                    if event != "continue":
                        raise RuntimeError(f"Reactive motion interrupted by {event}")
                else:
                    guard_status, base = gate.snapshot()
                    waiting_for_clear = guard_status in ("hold_over_limit", "hold_until_clear")
                    if expired:
                        break
                    if waiting_for_clear:
                        self.inputs.raw_force()
                        gate.wake.wait(.005)
                        gate.wake.clear()
                        continue
                    if guard_status is not None:
                        break
                    if base is None:
                        self.inputs.raw_force()
                        gate.wake.wait(.005)
                        gate.wake.clear()
                        continue
                    sensor = self.wrench()
                pose = self.pose()
                distance += np.linalg.norm(pose[:2, 3] - last_xy)
                last_xy = pose[:2, 3].copy()
                if distance >= .0015 or pose[2, 3] <= floor + VELOCITY_DEPTH_TOLERANCE_MM / 1000.:
                    break
                # Whenever axial contact is lost, do not wait for vision.
                # Use the same force-gated depth bound and zero lateral motion.
                if self.loop.coarse_done and sensor[2] > contact:
                    vz, _ = surface_contact_velocity(sensor[2],self._ordinary_lateral_peak(sensor,base),
                                    pose[2,3],floor,self.touch_reference[2,3]+.0012)
                    if vz >= -1e-8:
                        break
                    self._last_lateral_command = None
                    segmented=self.fbta_motion_mode=="sequential"
                    axial=(local_axial_from_world_z(vz,pose[:3,:3])
                           if segmented else np.array([0.,0.,vz]))
                    command_v=np.r_[axial,np.zeros(3)]
                    if gate is None:
                        if segmented and motion_phase!="z":
                            self.velocity_search.send(np.zeros(6))
                            motion_phase="z"
                        self.velocity_search.send(command_v)
                        time.sleep(.01)
                    else:
                        gate.set_command(command_v,phase="z" if segmented else None)
                        gate.wake.wait(.01)
                        gate.wake.clear()
                    continue
                snapshot = self.inputs.latest_observation()
                if snapshot and snapshot[1] > generation:
                    stamp, generation, observation = snapshot
                    self.reactive_updates += 1
                metric = observation.get("rotation") or {}
                candidate = observation.get("candidate") or {}
                command = candidate.get("move_cmd")
                fine_xy = self.near_mouth_profile_alignment and self.local_profile_ready and self.fast_search
                centroid_delta = (calibrated_near_centroid_step(metric, self.fast_calibration)
                                  if fine_xy else None)
                if (time.monotonic() - stamp > .4 or metric.get("intersection_dx_px") is None
                        or (not command and centroid_delta is None)):
                    break
                if fine_xy and command == "probe_base_minus_x" and centroid_delta is None:
                    # An older vision process may still send the saturated-mask
                    # probe. A missing calibrated direction cannot be replaced
                    # by unbounded -X; the outer loop will check measured progress.
                    break
                # Give the next fine scan a fresh, near-aligned centroid.
                if (not fine_xy
                        and self.loop.coarse_done and profile_centroids_aligned(metric)
                        and not (self.profile_verified and self.profile_mismatch_count < 3)
                        and abs(sensor[5]) < .2
                        and pose[2, 3] <= self.touch_reference[2, 3] + .0005
                        and (not self.profile_position_pass_pending
                             or distance >= FINE_POSITION_PASS_TRAVEL_M)):
                    break
                if centroid_delta is not None:
                    direction = np.r_[centroid_delta, 0.]
                else:
                    direction = (np.array([-1., 0., 0.]) if command == "probe_base_minus_x"
                                 else centroid_translation_mm(command, 10, *self.tangents))
                if not np.any(direction):
                    break
                distance_limit, speed_limit = near_search_window(metric)
                self._near_force_active=bool(self.loop.config.get("force_aware_near")
                                             and (centroid_delta is not None or distance_limit < .0015))
                if self._near_force_active:
                    # The tangent preference follows the same positional
                    # feedback as the active search, with force still gating motion.
                    if centroid_delta is not None:
                        hint = centroid_delta
                    else:
                        hint = (float(metric.get("centroid_dx_px") or 0.) * self.tangents[0]
                                + float(metric.get("centroid_dy_px") or 0.) * self.tangents[1])
                    steered,changes,avoided=self.near_direction_guard.steer(
                        direction[:2],base[:2],pose[:2,3],tangent_hint=hint[:2])
                    if changes:
                        print("Near-hole newly blocked components",changes,
                              "base force N",list(base[:2]),flush=True)
                    if avoided and not cautious:
                        self.blocked_retry_steps+=1
                        cautious=True
                        print("Near-hole force-aware redirect",direction[:2].tolist(),
                              "->",steered.tolist(),flush=True)
                    direction=np.r_[steered,0.]
                    distance_limit=.0005
                    speed_limit=.0007
                    if centroid_delta is not None:
                        distance_limit = .0006
                        speed_limit = .00085
                else:
                    if self.entry_benchmark == "reactive_guard" and self._same_blocked_direction(direction):
                        if not cautious:self.blocked_retry_steps+=1
                        cautious=True
                    if cautious:
                        distance_limit=min(distance_limit,.00055)
                        speed_limit=min(speed_limit,.0008)
                if centroid_delta is not None:
                    distance_limit = min(distance_limit, np.linalg.norm(centroid_delta) / 1000.)
                if distance >= distance_limit:
                    break
                linear = direction / np.linalg.norm(direction) * speed_limit
                regulator=near_low_pressure_velocity if self._near_force_active else surface_contact_velocity
                vz, scale = regulator(sensor[2],self._ordinary_lateral_peak(sensor,base),
                                     pose[2,3],floor,self.touch_reference[2,3]+.0012)
                linear[:2] *= scale
                segmented=self.fbta_motion_mode=="sequential"
                if segmented:
                    linear,phase=segmented_surface_command(linear[:2],vz,-sensor[2],pose[:3,:3])
                else:
                    linear[2] = vz
                    phase=None
                if gate is None:
                    if segmented and phase!=motion_phase:
                        self.velocity_search.send(np.zeros(6))
                        motion_phase=phase
                    self._send_tracking_velocity(linear, np.zeros(3))
                    time.sleep(.01)
                else:
                    norm = np.linalg.norm(linear[:2])
                    self._last_lateral_command = linear[:2] / norm if norm >= 1e-6 and phase!="z" else None
                    gate.set_command(np.r_[linear, np.zeros(3)],phase=phase)
                    gate.wake.wait(.01)
                    gate.wake.clear()
        finally:
            self.reactive_motion_s += time.monotonic() - start
            if gate is not None:
                try:
                    guard_status, guard_force, last_frame = gate.close()
                finally:
                    self.tracking_force_gate = None
                if last_frame is not None:
                    self.force_cursor = max(self.force_cursor, last_frame)
                for status, force, elapsed_ms in gate.transitions:
                    print(f"Tracking force {status}: base N {force}, "
                          f"receipt to zero publish {elapsed_ms:.3f} ms", flush=True)
        if gate is None:
            self.velocity_search.send(np.zeros(6))
        elif guard_status == "sctc_release":
            self._release_search_load(guard_force)
        elif guard_status == "await_fresh_vision":
            raise ReplanAfterRelease("Get a fresh observation after transient overload")
        elif guard_status is not None:
            raise RuntimeError(f"Reactive motion interrupted by {guard_status}")
        print(f"Reactive XY window {distance * 1000:.3f} mm, total vision updates {self.reactive_updates}", flush=True)

    def _update_profile_confidence(self, metric):
        if not self.profile_verified:
            return
        self.profile_mismatch_count = (0 if profile_rotation_matched(metric)
                                       else min(3,self.profile_mismatch_count+1))

    def _same_blocked_direction(self, direction):
        if self._blocked_direction is None:
            return False
        xy = np.asarray(direction)[:2]
        if np.dot(xy, self._blocked_direction) >= .8 * np.linalg.norm(xy):
            return True
        self._blocked_direction = None
        return False

    def _send_tracking_velocity(self, linear, angular):
        if self.entry_benchmark == "reactive_guard":
            xy = linear[:2]
            norm = np.linalg.norm(xy)
            self._last_lateral_command = xy / norm if norm >= .0001 else None
        self.velocity_search.send(np.r_[linear, angular])

    def _observe_search(self, settled_at, timeout=2.):
        streaming = self.servo.dynamic_active or (self.velocity_search is not None and self.velocity_search.active)
        service = self._service_search_motion if self.continuous_search and streaming else None
        return self.inputs.observe_after(settled_at, timeout=timeout, service_motion=service)

    def _service_search_motion(self):
        if self.servo.dynamic_active:
            self.servo.heartbeat()
        event, _, base = self._force_state()
        if event == "sctc_release":
            self._release_search_load(base)
        if event != "continue":
            raise RuntimeError(f"Search motion interrupted by {event}")
        if self.velocity_search is not None and self.velocity_search.active:
            self.velocity_search.send(np.zeros(6))

    def _release_search_load(self, base):
        if self.velocity_search is not None and self.velocity_search.active:
            if self.entry_benchmark == "reactive_guard" and self._last_lateral_command is not None:
                last=np.asarray(self._last_lateral_command)
                force=np.asarray(base[:2])
                # Do not mark an XY direction blocked by an axial-only overload.
                if np.any((last*force<0.) & (np.abs(force)>=2.5) & (np.abs(last)>=.15)):
                    self._blocked_direction=last.copy()
                    if self.loop.config.get("force_aware_near") and self._near_force_active:
                        changes=self.near_direction_guard.notice(last,force,self.pose()[:2,3])
                        if changes:print("Near-hole SCTC blocked components",changes,flush=True)
            self._release_with_velocity(base)
            self.prefer_spin = False
            raise ReplanAfterRelease("Get a fresh observation after unloading")
        if not self.servo.dynamic_active:
            self._start_servo()
        self.release_and_replan(base)
        raise ReplanAfterRelease("Get a fresh observation after unloading")

    def _sctc_live_step(self, force_base, threshold):
        from franka_fbta_observe import legacy_release_step_mm
        step = np.asarray(legacy_release_step_mm(force_base, threshold), dtype=float)
        phase = self.loop.stage.phase
        # At the hole face unload normal pressure before attempting more
        # tangential motion. No change to the 5 N trigger or 10 N hard gate.
        if phase in ("search", "seeking_surface") and step[2] != 0.:
            step[:2] = 0.
        if phase == "inserting" and np.any(step[:2]):
            step[:2] *= INSERTION_LATERAL_STEP_MM / np.linalg.norm(step[:2])
        return step

    def _release_with_velocity(self, force_base):
        threshold = self.loop.config["sctc_release_threshold_N"]
        from_pose = self.pose()[:3, 3].copy()
        try:
            for _ in range(20):
                start = self.pose()[:3, 3].copy()
                step_mm = self._sctc_live_step(force_base, threshold)
                target = start + step_mm / 1000.
                direction = np.sign(step_mm)
                insertion_xy = self.loop.stage.phase == "inserting" and np.any(step_mm[:2])
                settle_m = INSERTION_LATERAL_SETTLE_M if insertion_xy else .000025
                stationary_m = .00001 if insertion_xy else .00002
                speed_mps = INSERTION_LATERAL_SPEED_MPS if insertion_xy else .00035
                unloaded_since = None
                stationary_samples = 0
                last_position = start
                step_deadline = time.monotonic() + 1.5
                while True:
                    # Actual pose and latest force are sampled together.
                    pose = self.pose()
                    event, _, peak = self._force_state(pose)
                    if event.startswith("stop_"):
                        raise RuntimeError(f"Velocity release interrupted by {event}")
                    pose = self.pose()
                    fresh, _ = wrench_control_frames(self.wrench(), pose[:3, :3], self.loop.aligned)
                    now = time.monotonic()
                    if max(abs(v) for v in fresh[:3]) >= 10.:
                        self.velocity_search.send(np.zeros(6))
                        # The next force-state call classifies persistence;
                        # never issue a displacement from a new hard sample.
                        time.sleep(.005)
                        continue
                    live_step = self._sctc_live_step(fresh, threshold)
                    if now >= step_deadline:
                        self.velocity_search.send(np.zeros(6))
                        force_base = fresh
                        break
                    if not np.any(live_step):
                        self.velocity_search.send(np.zeros(6))
                        if event == "continue":
                            if unloaded_since is None:
                                unloaded_since = now
                            elif now - unloaded_since >= .10:
                                print("SCTC velocity unloaded; measured XYZ mm",
                                      ((pose[:3, 3] - from_pose) * 1000.).tolist(), flush=True)
                                return
                        else:
                            unloaded_since = None
                    else:
                        unloaded_since = None
                        if not np.array_equal(np.sign(live_step), direction):
                            # A newly overloaded axis or a released/reversed
                            # axis invalidates the old displacement target.
                            self.velocity_search.send(np.zeros(6))
                            print("SCTC live direction replan", step_mm.tolist(), "->",
                                  live_step.tolist(), "force N", list(fresh[:3]), flush=True)
                            force_base = fresh
                            break
                        remaining = (target - pose[:3, 3]) * direction
                        # Do not send a command opposite to the current load
                        # to claw back tiny compliance/position overshoot.
                        active = (remaining > settle_m) & (direction != 0.)
                        if np.linalg.norm(pose[:3, 3] - last_position) > stationary_m:
                            last_position = pose[:3, 3].copy()
                            stationary_samples = 0
                        else:
                            stationary_samples += 1
                        if not np.any(active) or stationary_samples >= 40:
                            self.velocity_search.send(np.zeros(6))
                            force_base = fresh
                            break
                        error = direction * remaining * active
                        self.velocity_search.send(np.r_[error * min(6., speed_mps / np.linalg.norm(error)), np.zeros(3)])
                    time.sleep(.01)
            raise RuntimeError("SCTC force did not clear within 20 velocity steps")
        except BaseException:
            self.velocity_search.stop()
            raise

    def _stable_fbta_contact(self):
        """Confirm actual continuous axial blockage with low lateral force."""
        if self.velocity_search is not None and self.velocity_search.active:
            self.velocity_search.send(np.zeros(6))
        cursor = time.monotonic()
        deadline = cursor + .15
        valid = 0
        while time.monotonic() < deadline:
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue":
                raise RuntimeError(f"FB-TA contact confirmation interrupted by {event}")
            if not self._axial_contact(sensor[2]) or self._ordinary_lateral_peak(sensor,base) >= INSERTION_LATERAL_FORCE_N:
                return False
            frames = self.inputs.force_since(cursor)
            if frames:
                cursor = frames[-1][0]
                orientation = self.pose()[:3, :3]
                for _, raw in frames:
                    wrench = 10 * (np.asarray(raw) - self.zero)
                    mapped, _ = wrench_control_frames(wrench, orientation, self.loop.aligned)
                    if not self._axial_contact(wrench[2]) or self._ordinary_lateral_peak(wrench,mapped) >= INSERTION_LATERAL_FORCE_N:
                        return False
                    valid += 1
                if valid >= FBTA_STABLE_CONTACT_FRAMES:
                    return True
            time.sleep(.01)
        # The force stream has not provided a stable five-frame contact.
        return False

    def _resume_fbta_rotation(self):
        """Execute the selected angle, then continue axial insertion."""
        step = self.fbta_pending
        step.attempts += 1
        single_rotation = self.fbta_motion_mode == "sequential" and self.velocity_search is not None
        moments_after = None
        try:
            completed, moments_after = self._execute_fbta_once(step)
        except ReplanAfterRelease:
            # The normal SCTC unload has already run. Next cycle rechecks
            # stage and force from the newly measured XYZ.
            completed = False
        finally:
            if single_rotation:
                self.fbta_pending = None
        if completed:
            self.policy.completed(step.action, step.mx, step.my,
                                  moments_after=moments_after if self.fbta_use_rotation_pair else None)
            if not single_rotation:
                self.fbta_last_reached_rotation = step.rotation.copy()
            self.fbta_pending = None
            self.fbta_no_motion_steps = 0
            print(f"FB-TA verified action {step.action}: "
                  f"{step.attempts} attempt(s); advance moment history", flush=True)
            self._advance_if_unloaded()
            return None
        if single_rotation:
            self.fbta_no_motion_steps += 1
            print(f"FB-TA action {step.action}: no measured tilt; "
                  f"{self.fbta_no_motion_steps} consecutive ineffective actions", flush=True)
            if self.fbta_no_motion_steps >= FBTA_MAX_NO_PROGRESS_ATTEMPTS:
                return "insertion_stalled"
            self._advance_if_unloaded()
            return None
        remaining = step.note_incomplete(self.pose())
        print(f"FB-TA pending action {step.action}: remaining {remaining:.4f} deg, "
              f"attempt {step.attempts}, no-progress {step.no_progress_attempts}; "
              "retain moment history", flush=True)
        if step.no_progress_attempts >= FBTA_MAX_NO_PROGRESS_ATTEMPTS:
            print("FB-TA rotation repeatedly unable to reach its target under "
                  "force limits; hold for manual withdrawal", flush=True)
            return "insertion_stalled"
        return None

    def _execute_fbta_once(self, step):
        """Measure the angular action separately from the next stuck state."""
        target = step.target_at(self.pose())
        self.fbta_command_dispatched = False
        self.fbta_attempt_ticks = []
        self.fbta_pressure_samples = []
        started = time.monotonic()
        outcome = "interrupted"
        completed = False
        try:
            if self.fbta_motion_mode == "sequential" and self.velocity_search is not None:
                actual, reason = self._move_with_velocity(
                    target, rotate=True, angle_tolerance_deg=FBTA_TILT_SETTLE_DEG, insertion_tilt=True)
                wrench = self._fbta_wrench_before_unload()
                mx_after, my_after = fbta_moments_in_tilt_axes(wrench)
                print(f"FB-TA moments before unload: Mx {step.mx:+.4f} -> {mx_after:+.4f}, "
                      f"My {step.my:+.4f} -> {my_after:+.4f} Nm frame=aligned_base", flush=True)
                completed = (self.fbta_command_dispatched
                             and step.applied_tilt_deg(actual) >= FBTA_MIN_MEASURED_TILT_DEG)
                if completed:
                    self.fbta_last_reached_rotation = actual[:3, :3].copy()
                outcome = reason if completed else "single_rotation_no_measured_tilt"
                return completed, (float(mx_after), float(my_after))
            try:
                if self.velocity_search is not None:
                    _, reason = self._move_with_velocity(
                        target, rotate=True, angle_tolerance_deg=FBTA_TILT_SETTLE_DEG, insertion_tilt=True)
                    outcome = ("lateral_interrupted_pending" if reason == "insertion_force_changed"
                               else "angle_settled")
                else:
                    if not self.servo.dynamic_active:
                        self._start_servo()
                    self.move_and_settle(target)
                    self.fbta_command_dispatched = True
                    outcome = "angle_settled"
            except ReplanAfterRelease:
                # This is a successful SCTC unloading, not a hard safety
                # stop. The angle may already have arrived when it tripped.
                outcome = "sctc_interrupted_pending"
            # Read the actual orientation after the normal stop/unload.
            # Do not demand an additional force-stable hold at that angle:
            # the next FB-TA cycle constructs the stable stuck state first.
            completed = step.angle_error_deg(self.pose()) <= FBTA_TILT_SETTLE_DEG
            if completed:
                outcome = "angle_verified_after_" + outcome
            elif outcome == "angle_settled":
                outcome = "pose_drift_pending"
            return completed, None
        finally:
            dispatched = self.fbta_command_dispatched
            try:
                actual = self.pose()
            except Exception:
                # A failed telemetry read must not mask the safety reason.
                print("FB-TA final readback unavailable", flush=True)
            else:
                self._record_fbta_execution(step.action, step.mx, step.my,
                                            step.before, target, actual,
                                            step.start_depth_mm, outcome,
                                            dispatched=dispatched, completed=completed)
                dt = np.diff(self.fbta_attempt_ticks) * 1000.
                print(f"FB-TA action timing: cycle_s {time.monotonic()-started:.3f}, "
                      f"updates {len(self.fbta_attempt_ticks)}, "
                      f"loop median_ms {np.median(dt) if len(dt) else 0.:.3f}, "
                      f"loop p95_ms {np.percentile(dt,95) if len(dt) else 0.:.3f}, "
                      f"remaining_deg {step.angle_error_deg(actual):.4f}, "
                      f"full_pose_error_deg {step.full_orientation_error_deg(actual):.4f}", flush=True)
                if self.fbta_pressure_samples:
                    pressures=np.asarray(self.fbta_pressure_samples)
                    print(f"FB-TA {self.fbta_motion_mode} axial pressure: median {np.median(pressures):.3f} N, "
                          f"range [{pressures.min():.3f}, {pressures.max():.3f}] N", flush=True)

    def _fbta_wrench_before_unload(self):
        stopped = time.monotonic()
        while True:
            event, _, _ = self._force_state(defer_sctc=True)
            if event != "continue":
                raise RuntimeError(f"FB-TA post-rotation reading interrupted by {event}")
            frames = self.inputs.force_since(stopped)
            if frames:
                raw = np.asarray(frames[-1][1])
                _, wrench = wrench_control_frames(10. * (raw - self.zero), self.pose()[:3, :3], self.loop.aligned)
                return wrench
            if time.monotonic() - stopped >= .15:
                raise RuntimeError("SRI unavailable: no fresh post-rotation force sample")
            time.sleep(.005)

    def _record_fbta_execution(self, action, mx, my, before, target, actual, depth_mm, reason,
                               *, dispatched, completed):
        """Log measured cumulative motion and the verified transition separately."""
        from scipy.spatial.transform import Rotation
        requested = np.degrees(Rotation.from_matrix(target[:3,:3] @ before[:3,:3].T).as_rotvec())
        measured = np.degrees(Rotation.from_matrix(actual[:3,:3] @ before[:3,:3].T).as_rotvec())
        projection = float(np.dot(measured[:2], requested[:2]) / max(np.linalg.norm(requested[:2]), 1e-12))
        applied = projection >= FBTA_MIN_MEASURED_TILT_DEG
        print(f"FB-TA depth {depth_mm:.3f} mm Mx {mx:.4f} My {my:.4f} "
              f"action {action} measured tilt deg {measured.tolist()} "
              f"outcome={reason} measured_applied={applied} "
              f"dispatched={dispatched} history_updated={completed}", flush=True)
        return applied

    def _prepare_insertion_velocity(self):
        if self.velocity_search is None:
            return
        if not self.insertion_velocity_prepared:
            self.velocity_search.stop()
            self.velocity_search.insertion_profile = True
            self.insertion_velocity_prepared = True
            print("Search velocity ended; FB-TA will use a fresh velocity task", flush=True)
        elif (self.velocity_search.renewal_due() or
              (self.velocity_search.active and
               time.monotonic()-self.velocity_search.started_monotonic>=FBTA_VELOCITY_RENEW_S)):
            event, _, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue":
                raise RuntimeError(f"FB-TA velocity renewal interrupted by {event}")
            self.velocity_search.stop()
            print("FB-TA velocity task renewed between actions", flush=True)
            raise ReplanAfterRelease("Refresh FB-TA force and pose after velocity renewal")

    def _lateral_contact_limit(self):
        if self.loop.stage.phase == "inserting" or self.entry_descent_active:
            return INSERTION_LATERAL_FORCE_N
        return SEARCH_LATERAL_FORCE_N

    def _ordinary_lateral_peak(self,sensor,base):
        return float(np.max(np.abs(lateral_components(
            sensor,base,sequential=self.fbta_motion_mode=="sequential"))))

    def _axial_contact(self, sensor_fz):
        if self.loop.stage.phase == "inserting":
            return sensor_fz < -INSERTION_AXIAL_PRESSURE_N
        return sensor_fz <= self.loop.config["surface_contact_axial_fz_N"]

    def _continue_unloaded_entry(self):
        """Before the depth gate, prioritize force-supervised Z on contact loss."""
        event, sensor, base = self._force_state()
        if event == "sctc_release":
            self._release_search_load(base)
        if event != "continue":
            raise RuntimeError(f"Entry descent interrupted by {event}")
        if self._axial_contact(sensor[2]):
            return
        lateral_gate=(SEARCH_LATERAL_FORCE_N if self.loop.config.get("force_aware_near")
                      and self.loop.coarse_done else INSERTION_LATERAL_FORCE_N)
        if self._ordinary_lateral_peak(sensor,base) >= lateral_gate:
            if self.velocity_search is None:
                return
            relief = self._unload_insertion_lateral(trigger_n=lateral_gate)
            if relief in ("insertion_stalled", "lateral_pending"):
                print("Entry lateral load remains; refresh feedback before advancing", flush=True)
                return
        self.entry_descent_active = True
        try:
            print("Axis unloaded: descend to the existing insertion-depth gate", flush=True)
            self._advance_if_unloaded()
        finally:
            self.entry_descent_active = False

    def _unload_insertion_lateral(self, *, withdrawal=False, trigger_n=INSERTION_LATERAL_FORCE_N):
        """Release current lateral overload; reset independent insertion episodes."""
        if trigger_n not in (SEARCH_LATERAL_FORCE_N,INSERTION_LATERAL_FORCE_N):
            raise ValueError("Unexpected lateral release gate")
        clear_n=min(INSERTION_RELIEF_CLEAR_N,trigger_n-.3)
        velocity = self.velocity_search
        z = self.pose()[2, 3]
        # A successful unload can be followed by another distinct overload
        # at the same depth after FB-TA. Do not accumulate its old quota.
        if (not withdrawal or self.insertion_relief_z is None
                or z <= self.insertion_relief_z - VELOCITY_DEPTH_TOLERANCE_MM / 1000.):
            self.insertion_relief_z = z
            self.insertion_relief_steps = 0
            self.insertion_relief_attempts = 0
        retry_limit = WITHDRAWAL_RELIEF_RETRY_LIMIT if withdrawal else INSERTION_RELIEF_RETRY_LIMIT
        attempt_limit = WITHDRAWAL_RELIEF_ATTEMPT_LIMIT if withdrawal else INSERTION_RELIEF_ATTEMPT_LIMIT
        local_attempts = 0
        use_local=self.fbta_motion_mode=="sequential"
        direction = np.zeros(2)
        clear_count = np.zeros(2, dtype=int)
        while True:
            event, sensor, base = self._force_state()
            if event == "sctc_release":
                self._release_search_load(base)
            if event != "continue":
                raise RuntimeError(f"Insertion lateral relief interrupted by {event}")
            force = lateral_components(sensor,base,sequential=use_local)
            trigger = np.sign(force) * (np.abs(force) >= trigger_n)
            # Preserve the same-sign latch through a transient drop below
            # 2.7 N. A real sign reversal immediately cancels the old direction.
            keep = (direction != 0.) & (force * direction > 0.)
            direction = np.where(keep, direction, trigger)
            clear_count = np.where(keep, clear_count, 0)
            held = (direction != 0.) & (force * direction < clear_n)
            clear_count = np.where(held, clear_count + 1, 0)
            direction = np.where(clear_count >= INSERTION_RELIEF_STABLE_SAMPLES, 0., direction)
            if not np.any(direction):
                return "unloaded" if local_attempts else None
            move_direction = direction * (force * direction >= clear_n)
            if not np.any(move_direction):
                if velocity.active:
                    velocity.send(np.zeros(6))
                time.sleep(.01)
                continue
            if (self.insertion_relief_steps >= retry_limit or
                    self.insertion_relief_attempts >= attempt_limit):
                # Hysteresis is an engineering aid, not an additional task
                # condition. At the bounded limit, if the original 3 N
                # condition is actually satisfied, permit the next axial
                # or FB-TA control instead of declaring a false stall.
                if np.max(np.abs(force)) < trigger_n:
                    print(f"FB-TA lateral nominal gate satisfied: {force.tolist()} N; "
                          "continue next control", flush=True)
                    return "unloaded"
                print(f"FB-TA lateral relief batch: {self.insertion_relief_steps} measured steps, "
                      f"{self.insertion_relief_attempts} attempts; force {force.tolist()} N", flush=True)
                if velocity.active:
                    velocity.send(np.zeros(6))
                if withdrawal:
                    return "insertion_stalled"
                # Refresh current state and re-enter force control; do not
                # rotate or penetrate while the actual lateral gate is unmet.
                return "lateral_pending"
            if self.servo.dynamic_active:
                self.servo.stop("insertion_lateral_relief_handoff")
            velocity.start()
            initial_pose=self.pose()
            start=initial_pose[:3,3].copy()
            basis=(sensor_axes_in_base(initial_pose[:3,:3],self.loop.aligned)[:,:2]
                   if use_local else np.eye(3)[:,:2])
            step_mm = INSERTION_LATERAL_STEP_MM * move_direction / max(1., np.linalg.norm(move_direction))
            target = step_mm / 1000.
            self.insertion_relief_attempts += 1
            local_attempts += 1
            settled_clear = np.zeros(2, dtype=int)
            print(f"FB-TA lateral relief attempt {self.insertion_relief_attempts}: "
                  f"{'sensor local' if use_local else 'base'} force N {force.tolist()}, "
                  f"XY command mm {step_mm.tolist()}", flush=True)
            try:
                for _ in range(160):
                    event, sensor, base = self._force_state()
                    if event == "sctc_release":
                        self._release_search_load(base)
                    if event != "continue":
                        raise RuntimeError(f"Insertion lateral relief interrupted by {event}")
                    live_pose=self.pose()
                    actual = basis.T@(live_pose[:3,3]-start)
                    remaining = (target - actual) * move_direction
                    force=lateral_components(sensor,base,sequential=use_local)
                    projection = force * move_direction
                    below = projection < clear_n
                    settled_clear = np.where(below, settled_clear + 1, 0)
                    done = ((move_direction == 0.) | (remaining <= INSERTION_LATERAL_SETTLE_M)
                            | (projection <= 0.)
                            | (settled_clear >= INSERTION_RELIEF_STABLE_SAMPLES))
                    if np.all(done):
                        break
                    active = (~done) & (~below)
                    error = remaining * move_direction * active
                    if np.any(active):
                        xy = error * min(6., INSERTION_LATERAL_SPEED_MPS / np.linalg.norm(error))
                        live_basis=(sensor_axes_in_base(live_pose[:3,:3],self.loop.aligned)[:,:2]
                                    if use_local else basis)
                        velocity.send(np.r_[live_basis@xy, np.zeros(3)])
                    else:
                        # Verify the drop without moving further, allowing
                        # a rebound to reactivate the SAME microstep target.
                        velocity.send(np.zeros(6))
                    time.sleep(.01)
                else:
                    print("FB-TA lateral microstep could not settle; hold for withdrawal", flush=True)
                    return "insertion_stalled"
            finally:
                if velocity.active:
                    velocity.send(np.zeros(6))
            actual = self.pose()[:3,3]
            measured = (basis.T@(actual-start)) * 1000.
            progress = float(np.dot(measured, step_mm / np.linalg.norm(step_mm)))
            counted = progress >= INSERTION_RELIEF_MEASURED_MIN_MM
            if counted:
                self.insertion_relief_steps += 1
            # Stable below-clear readings or a force reversal end this latch.
            finished_axis = ((settled_clear >= INSERTION_RELIEF_STABLE_SAMPLES)
                             | (force * move_direction <= 0.)) & (move_direction != 0.)
            direction = np.where(finished_axis, 0., direction)
            clear_count = np.where(finished_axis, 0, clear_count)
            print("FB-TA lateral relief measured XY mm", measured.tolist(),
                  ("sensor local force N" if use_local else "base force N"), force.tolist(), "counted", counted,
                  "effective steps", self.insertion_relief_steps, flush=True)
            time.sleep(.01)

    def _move_with_velocity(self, goal, *, rotate, contact=False, angle_tolerance_deg=.25,
                            withdrawal=False, contact_speed_mps=.0007, insertion_tilt=False,
                            withdrawal_speed_mps=.002, withdrawal_lateral=False, contact_axis=None,
                            local_search_spin=False, view_probe_xy=False):
        from scipy.spatial.transform import Rotation

        if self.servo.dynamic_active:
            self.servo.stop("velocity_handoff")
        self.velocity_search.start()
        path_start = self.pose()[:3,3].copy()
        sequential_tilt = insertion_tilt and self.fbta_motion_mode=="sequential"
        if sequential_tilt or local_search_spin:
            # Explicitly terminate the previous translation command before
            # issuing an angular-only control packet.
            self.velocity_search.send(np.zeros(6))
        if insertion_tilt and not sequential_tilt:
            if self.touch_reference is None:
                raise RuntimeError("FB-TA pressure control requires a surface reference")
            # Rotations may move along the peg axis; never restore the old
            # Cartesian Z target after relieving force. Respect the original
            # insertion depth and bound each compliant excursion.
            insert_floor = self.touch_reference[2,3] - self.insertion_depth_mm/1000.
            pressure_floor = max(insert_floor, path_start[2]-FBTA_PRESSURE_FINE_TRAVEL_M)
            pressure_ceiling = min(self.touch_reference[2,3]-.0005,
                                   path_start[2]+FBTA_PRESSURE_FINE_TRAVEL_M)
        if contact_axis is not None:
            contact_axis=np.asarray(contact_axis,dtype=float)
            if not contact or contact_axis.shape!=(3,) or not np.isfinite(contact_axis).all() or abs(np.linalg.norm(contact_axis)-1.)>1e-6:
                raise ValueError("Invalid contact-axis target")
        distance_m = np.linalg.norm(goal[:3, 3] - path_start)
        duration = 20.
        if contact:
            duration = max(duration, distance_m / contact_speed_mps + 5.)
        if rotate:
            rotation_deg = math.degrees(Rotation.from_matrix(goal[:3, :3] @ self.pose()[:3, :3].T).magnitude())
            duration = max(duration, rotation_deg / 1.5 + 4.)
        if sequential_tilt:
            duration = FBTA_SINGLE_ROTATION_S
        if withdrawal:
            if not 0. < withdrawal_speed_mps <= .002:
                raise ValueError("Withdrawal speed outside reviewed bound")
            duration = max(duration, distance_m / withdrawal_speed_mps + 5.)
        if local_search_spin:
            if not rotate or contact or insertion_tilt or withdrawal:
                raise ValueError("Local spin is a search-only angular probe")
            duration=3.
        if view_probe_xy:
            if rotate or contact or insertion_tilt or withdrawal:
                raise ValueError("View-axis waypoint move must be horizontal only")
            duration = 2.5
        deadline = time.monotonic() + duration
        stable = 0
        while time.monotonic() < deadline:
            if insertion_tilt:
                self.fbta_attempt_ticks.append(time.monotonic())
                pose = self.pose()
                event, sensor, base = self._force_state(pose, defer_sctc=sequential_tilt)
                self.fbta_pressure_samples.append(max(-float(sensor[2]),float(base[2])))
            else:
                event, sensor, base = self._force_state()
                pose = None
            if event == "sctc_release":
                if local_search_spin:
                    # Search-phase spin retains its existing unloading gate.
                    self.velocity_search.send(np.zeros(6))
                self._release_search_load(base)
            if event != "continue":
                raise RuntimeError(f"Velocity move interrupted: {event}, Mz={sensor[5]:.3f}")
            if rotate and not insertion_tilt and abs(sensor[5]) >= .2:
                self.velocity_search.send(np.zeros(6))
                raise ProfilePoseNotSettled(f"Velocity Rz spin inhibited by Mz={sensor[5]:.3f} Nm")
            if pose is None:
                pose = self.pose()
            if local_search_spin and (
                self._ordinary_lateral_peak(sensor,base)>=INSERTION_LATERAL_FORCE_N or
                pose[2,3] < self.touch_reference[2,3]-.00035):
                self.velocity_search.send(np.zeros(6))
                raise ProfilePoseNotSettled("Local spin encountered lateral load or partial entry")
            if view_probe_xy and (
                pose[2, 3] < self.touch_reference[2, 3] + .00005 or self._axial_contact(sensor[2])
                or self._ordinary_lateral_peak(sensor,base) >= SEARCH_LATERAL_FORCE_N):
                self.velocity_search.send(np.zeros(6))
                return pose, "view_axis_recontact"
            # Sequential insertion tilt defers unloading to recontact.
            if insertion_tilt and not sequential_tilt and max(abs(base[0]), abs(base[1])) >= INSERTION_LATERAL_FORCE_N:
                self.velocity_search.send(np.zeros(6))
                return pose, "insertion_force_changed"
            if withdrawal and (-pose[2,2] < math.cos(math.radians(5.)) or
                    np.dot(pose[:3,2], goal[:3,2]) < math.cos(math.radians(1.))):
                self.velocity_search.send(np.zeros(6))
                raise RuntimeError("Unexpected peg tilt during monitored withdrawal")
            if withdrawal and withdrawal_lateral and self._ordinary_lateral_peak(sensor,base) >= INSERTION_LATERAL_FORCE_N:
                self.velocity_search.send(np.zeros(6))
                return pose, "withdrawal_lateral"
            if contact and self._axial_contact(sensor[2]):
                self.velocity_search.send(np.zeros(6))
                return pose, "contact"
            if contact and self._ordinary_lateral_peak(sensor,base) >= self._lateral_contact_limit():
                if self.loop.stage.phase not in ("search", "inserting") and not self.loop.coarse_done:
                    raise RuntimeError("Initial descent inhibited by lateral force")
                self.velocity_search.send(np.zeros(6))
                print(f"Descent held for lateral force; Z {pose[2, 3] * 1000:.3f} mm", flush=True)
                return pose, "lateral_contact"
            error = goal[:3, 3] - pose[:3, 3]
            angle = Rotation.from_matrix(goal[:3, :3] @ pose[:3, :3].T).as_rotvec() if rotate else np.zeros(3)
            angle_magnitude = np.linalg.norm(angle)
            if sequential_tilt:
                angle=peg_axis_error_rad(goal[:3,:3],pose[:3,:3])
                angle_magnitude=np.linalg.norm(angle)
                # The pointing error is perpendicular to the measured
                # local Z axis. A tilted peg may require base-world Z
                # angular velocity, but has no local self-spin component.
                down=pose[:3,2]
                angle-=down*float(np.dot(angle,down))
            if contact and pose[2, 3] <= goal[2, 3] + VELOCITY_DEPTH_TOLERANCE_MM / 1000.:
                self.velocity_search.send(np.zeros(6))
                return pose, "travel_limit"
            if contact:
                if contact_axis is None:
                    deviation=np.linalg.norm(error[:2])
                else:
                    # Intentional tilted-axis XY travel is not a fault;
                    # deviations orthogonal to its planned line still stop.
                    displacement=pose[:3,3]-path_start
                    deviation=np.linalg.norm(displacement-contact_axis*np.dot(displacement,contact_axis))
                if deviation>.0006:
                    self.velocity_search.send(np.zeros(6))
                    raise RuntimeError("Velocity descent deviated from planned axis")
            position_reached = insertion_tilt or local_search_spin or np.linalg.norm(error) <= .00012
            if view_probe_xy:
                position_reached = np.linalg.norm(error[:2]) <= VIEW_AXIS_XY_TOLERANCE_M
            if position_reached and angle_magnitude <= math.radians(angle_tolerance_deg):
                self.velocity_search.send(np.zeros(6))
                if sequential_tilt:
                    return pose, "single_rotation_target_reached"
                stable += 1
                if stable >= 3:
                    return pose, time.monotonic()
            else:
                stable = 0
                speed_limit = contact_speed_mps if contact else (withdrawal_speed_mps if withdrawal else .002)
                linear = error * min(4., speed_limit / max(np.linalg.norm(error), 1e-12))
                angular_gain = 10. if insertion_tilt else 4.
                angular_limit = .018 if insertion_tilt else .035
                angular = angle * min(angular_gain, angular_limit / max(np.linalg.norm(angle), 1e-12))
                if sequential_tilt or local_search_spin:
                    linear=np.zeros(3)
                elif view_probe_xy:
                    linear[2] = 0.
                    linear *= min(1., .0009 / max(np.linalg.norm(linear), 1e-12))
                elif insertion_tilt:
                    # Parallel fast axial force regulation and angular
                    # tracking. Lateral release and SCTC above retain priority.
                    vz, rotation_scale = fbta_axial_pressure_velocity(
                        sensor[2],base[2],max(abs(base[0]),abs(base[1])),
                        pose[2,3],pressure_floor,pressure_ceiling)
                    up = -pose[:3,2]
                    linear = up * (vz/up[2])
                    angular *= rotation_scale
                elif contact_axis is not None and self.fbta_motion_mode=="sequential":
                    # Z phase: do not correct a global XY position error
                    # simultaneously with penetration along the peg axis.
                    remaining=max(0.,float(np.dot(error,contact_axis)))
                    linear=contact_axis*min(speed_limit,4.*remaining)
                self._send_tracking_velocity(linear, angular)
                if insertion_tilt and np.linalg.norm(angular) > 1e-9:
                    self.fbta_command_dispatched = True
            time.sleep(.01)
        pose = self.pose()
        if sequential_tilt:
            self.velocity_search.send(np.zeros(6))
            return pose, "single_rotation_window_complete"
        position_mm = 1000. * np.linalg.norm(goal[:3, 3] - pose[:3, 3])
        angular_deg = math.degrees(Rotation.from_matrix(goal[:3, :3] @ pose[:3, :3].T).magnitude()) if rotate else 0.
        if local_search_spin:
            self.velocity_search.send(np.zeros(6))
            raise ProfilePoseNotSettled(f"Local Rz residual {angular_deg:.3f} deg")
        if view_probe_xy:
            self.velocity_search.send(np.zeros(6))
            return pose, "view_axis_not_settled"
        raise RuntimeError(f"Velocity target did not settle after {duration:.1f} s: "
                           f"position error {position_mm:.3f} mm, angle error {angular_deg:.3f} deg")

    def _withdraw_after_insertion(self, *, completed=True):
        """Force-supervised slow axial removal followed by safe airborne clearance."""
        start = self.pose()
        upward = -start[:3, 2]
        if not completed:
            raise RuntimeError("Stalled insertion requires supervised manual withdrawal")
        if upward[2] < math.cos(math.radians(5.)):
            raise RuntimeError("Automatic withdrawal requires a confirmed near-vertical peg")
        if self.touch_reference is None:
            raise RuntimeError("Automatic withdrawal requires a verified contact reference")
        depth = max(0., 1000. * (self.touch_reference[2, 3] - start[2, 3]))
        if not 0. <= depth <= self.insertion_depth_mm + .5:
            raise RuntimeError("Automatic withdrawal depth outside reviewed bound")
        if self.velocity_search is None:
            raise RuntimeError("Automatic withdrawal requires the force-supervised velocity controller")
        slow_end_mm = min(70., (depth + 5.) / upward[2])
        print(f"Insertion complete; monitored withdrawal: first {slow_end_mm:.2f} mm at 1 mm/s, "
              "then airborne clearance to 70 mm", flush=True)
        self.velocity_search.stop()
        self.velocity_search.start()
        self.insertion_relief_z = None
        self.insertion_relief_steps = self.insertion_relief_attempts = 0
        relief_anchor_mm = 0.
        for endpoint_mm, speed, inside in ((slow_end_mm,.001,True),(70.,.002,False)):
            for _ in range(40):
                try:
                    current = self.pose()
                    progress_mm = float(1000. * np.dot(current[:3, 3] - start[:3, 3], upward))
                    if progress_mm >= endpoint_mm - .12:
                        break
                    if inside:
                        if progress_mm >= relief_anchor_mm + VELOCITY_DEPTH_TOLERANCE_MM:
                            self.insertion_relief_z = None
                            relief_anchor_mm = progress_mm
                        relief = self._unload_insertion_lateral(withdrawal=True)
                        if relief == "insertion_stalled":
                            raise RuntimeError("Withdrawal lateral force could not be relieved safely")
                        current = self.pose()
                        progress_mm = float(1000. * np.dot(current[:3, 3] - start[:3, 3], upward))
                    # Retain any force-relief XY shift; only demand the
                    # remaining displacement along the initial peg axis.
                    remaining_mm = max(0., endpoint_mm - progress_mm)
                    actual, reason = self._move_with_velocity(
                        translation_target(current, remaining_mm * upward), rotate=False,
                        withdrawal=True, withdrawal_speed_mps=speed, withdrawal_lateral=inside)
                    if reason == "withdrawal_lateral":
                        continue
                    actual_progress = float(1000. * np.dot(actual[:3, 3] - start[:3, 3], upward))
                    if actual_progress >= endpoint_mm - .5:
                        break
                    raise RuntimeError(f"Withdrawal did not reach verified segment: {actual_progress:.3f} mm")
                except ReplanAfterRelease:
                    continue
                except RuntimeError as exc:
                    if not str(exc).startswith("SRI unavailable:"):
                        raise
                    self._wait_for_position_recovery()
                    print("SRI recovered during withdrawal; retaining the axial endpoint", flush=True)
            else:
                raise RuntimeError("Automatic withdrawal repeatedly encountered excessive force")
        self.velocity_search.stop()
        actual = self.pose()
        measured = float(1000. * np.dot(actual[:3, 3] - start[:3, 3], upward))
        if measured < 69.5 or actual[2, 3] < self.touch_reference[2, 3] + .020:
            raise RuntimeError(f"Withdrawal clearance insufficient: {measured:.3f} mm")
        print("Withdrawal complete:", round(measured,3), "mm", flush=True)
        print("WITHDRAWN", *(actual[:3, 3]*1000.), flush=True)
        return measured

    def _position_matrix(self, target, *, duration=4.):
        if self.velocity_search is not None:
            self.velocity_search.stop()
        from scipy.spatial.transform import Rotation

        if self.servo.dynamic_active:
            self.servo.stop("position_control")
        arm = self.servo.fa
        goal = arm.get_pose()
        goal.translation = target[:3, 3].copy()
        goal.rotation = Rotation.from_matrix(target[:3, :3]).as_matrix()
        submitted = False
        try:
            event, _, base = self._force_state()
            if event == "sctc_release":
                self._start_servo()
                self.release_and_replan(base)
                raise ReplanAfterRelease("Refresh vision after SCTC")
            if event != "continue":
                raise RuntimeError(event)
            arm.goto_pose(goal, duration=duration, use_impedance=False, block=False,
                          ignore_errors=False, force_thresholds=[10, 10, 10, 3, 3, 3])
            submitted = True
            deadline = time.monotonic() + duration + 2.
            while time.monotonic() < deadline:
                event, _, base = self._force_state()
                if event == "sctc_release":
                    arm.stop_skill()
                    self._start_servo()
                    self.release_and_replan(base)
                    raise ReplanAfterRelease("Refresh vision after SCTC")
                if event != "continue":
                    raise RuntimeError(event)
                if arm.is_skill_done():
                    break
                time.sleep(.005)
            else:
                raise RuntimeError("XY position motion timed out")
        except RuntimeError as exc:
            if submitted and str(exc).startswith("SRI unavailable:"):
                arm._client.cancel_goal()
            raise
        finally:
            if not self.servo.dynamic_active and not arm.is_skill_done():
                arm.stop_skill()
        return self.pose(), time.monotonic()

    def _wait_for_position_recovery(self):
        import rospy
        from franka_interface_msgs.msg import RunLoopProcessInfoState

        if self.velocity_search is not None:
            self.velocity_search.stop()
        if self.servo.dynamic_active:
            self.servo.stop("sri_stale_during_search")
        topic = "/run_loop_process_info_state_publisher_node_1/run_loop_process_info_state"
        deadline = time.monotonic() + 3
        fresh_since = None
        while time.monotonic() < deadline:
            report = rospy.wait_for_message(topic, RunLoopProcessInfoState, timeout=.5)
            try:
                self.inputs.raw_force()
                force_fresh = True
            except RuntimeError:
                force_fresh = False
            if (force_fresh and report.is_fresh and not report.is_running_skill
                    and not report.new_skill_available):
                now = time.monotonic()
                if fresh_since is None:
                    fresh_since = now
                elif now - fresh_since >= .25:
                    return
            else:
                fresh_since = None
            time.sleep(.02)
        raise RuntimeError("Search recovery could not verify stopped motion and fresh SRI")

    def _recover_clean_velocity_end(self):
        import rospy
        from franka_interface_msgs.msg import RobotState, RunLoopProcessInfoState

        deadline = time.monotonic() + 2.
        while True:
            report = rospy.wait_for_message(
                "/run_loop_process_info_state_publisher_node_1/run_loop_process_info_state",
                RunLoopProcessInfoState, timeout=1.)
            state = rospy.wait_for_message("/robot_state_publisher_node_1/robot_state", RobotState, timeout=1.)
            clean = (report.is_fresh and not report.is_running_skill and not report.new_skill_available
                     and not report.skill_preempted and report.current_skill_id == report.done_skill_id
                     and report.current_skill_id == report.result_skill_id
                     and report.time_skill_finished_in_robot_time > report.time_skill_started_in_robot_time
                     and state.robot_mode == 1 and not any(state.cartesian_contact) and not any(state.joint_contact)
                     and not any(state.cartesian_collision) and not any(state.joint_collision))
            if clean:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Velocity action ended without confirmed idle, clear contact state")
            time.sleep(.05)
        self._wait_for_position_recovery()
        event, _, _ = self._force_state()
        if event != "continue":
            raise RuntimeError(f"Velocity action ended with unresolved force: {event}")
        self.prefer_spin = False
        if self._last_lateral_command is not None:
            self._blocked_direction = self._last_lateral_command.copy()
        if self.loop.stage.phase=="inserting":
            self.velocity_search.insertion_profile=True
            print("Insertion velocity ended early; clean idle and force rechecked",flush=True)
        else:
            print("Velocity action completed early; idle confirmed, refreshing vision", flush=True)

    def _advance_if_unloaded(self):
        phase = self.loop.stage.phase
        if phase not in ("seeking_surface", "search", "inserting") or self.touch_reference is None:
            raise RuntimeError("Recontact requires an established surface reference")
        event, sensor, base = self._force_state()
        if event == "sctc_release":
            if self.velocity_search is not None:
                self._release_search_load(base)
            if not self.servo.dynamic_active:
                self._start_servo()
            self.release_and_replan(base)
            raise ReplanAfterRelease("Get a fresh observation after unloading")
        if event != "continue":
            raise RuntimeError(f"Recontact interrupted by {event}")
        if (self._axial_contact(sensor[2])
                or self._ordinary_lateral_peak(sensor,base) >= self._lateral_contact_limit()):
            return
        depth_limit_m = -(self.insertion_depth_mm if phase == "inserting" else
                          (SEARCH_DEPTH_MM if self.loop.coarse_done else .2)) / 1000.
        floor_z = self.touch_reference[2, 3] + depth_limit_m
        if self.pose()[2, 3] <= floor_z + .00001:
            return
        if (self.continuous_search and (self.loop.coarse_done or
                (self.velocity_search is not None and self.entry_benchmark != "baseline"))
                and (phase in ("search", "seeking_surface") or self.velocity_search is not None)):
            reason = self._servo_recontact(floor_z)
            if phase == "seeking_surface":
                self.touch_latched = reason == "contact"
                if not self.touch_latched:
                    self.loop.stage.on_force("axis_touch_hole_face")
            if reason == "contact":
                self._log_alignment("after_recontact")
            print(f"Continuous recontact ended with {reason}", flush=True)
            return
        if self.servo.dynamic_active:
            self.servo.stop("recontact_handoff")
        for attempt in range(3):
            try:
                reason = self._descend_until_contact(floor_z)
                break
            except RuntimeError as exc:
                if not str(exc).startswith("SRI unavailable:") or attempt == 2:
                    raise
                self._wait_for_position_recovery()
                print("SRI recovered; retrying descent from current Z", flush=True)
        event, _, base = self._force_state()
        if event == "sctc_release":
            if not self.servo.dynamic_active:
                self._start_servo()
            self.release_and_replan(base)
            raise ReplanAfterRelease("Get a fresh observation after unloading")
        if event != "continue":
            raise RuntimeError(f"Recontact recovery interrupted by {event}")
        if reason == "contact" and phase in ("seeking_surface", "search"):
            self._log_alignment("after_recontact")
        if phase == "seeking_surface":
            if reason == "contact":
                self.touch_latched = True
            elif reason == "travel_limit":
                # The descent reached the legacy search insertion-depth boundary.
                self.loop.stage.on_force("axis_touch_hole_face")
        print(f"Recontact ended with {reason}", flush=True)

    def _servo_recontact(self, floor_z):
        if self.velocity_search is not None:
            pose=self.pose()
            inserting=self.loop.stage.phase=="inserting"
            if inserting or self.fbta_motion_mode=="sequential":
                goal,axis=insertion_axial_target(pose,floor_z)
                print(("FB-TA" if inserting else "Search")+" local Z descent along measured peg direction",
                      axis.tolist(), "requested dXYZ mm",((goal[:3,3]-pose[:3,3])*1000.).tolist(),flush=True)
            else:
                goal=pose.copy()
                goal[2,3]=floor_z
                axis=None
            speed=.0007 if inserting else .00045
            _,reason=self._move_with_velocity(goal,rotate=False,contact=True,
                                             contact_speed_mps=speed,contact_axis=axis)
            return reason
        if not self.servo.dynamic_active:
            self._start_servo()
        reference = self.pose()[:3, 3].copy()
        commanded_z = reference[2]
        next_update = time.monotonic()
        last_progress = next_update
        lowest_z = reference[2]
        deadline = next_update + 12.
        while time.monotonic() < deadline:
            self._service_search_motion()
            pose = self.pose()
            if (np.linalg.norm(pose[:2, 3] - reference[:2]) > .0005
                    or pose[2, 3] > reference[2] + .0003):
                raise RuntimeError("Continuous descent moved sideways or upward")
            sensor = self.wrench()
            base, _ = wrench_control_frames(sensor, pose[:3, :3], self.loop.aligned)
            if self._axial_contact(sensor[2]):
                self.servo.hold_measured()
                return "contact"
            if max(abs(base[0]), abs(base[1])) >= self._lateral_contact_limit():
                raise RuntimeError("Continuous recontact inhibited by lateral force")
            remaining = pose[2, 3] - floor_z
            if remaining <= .00001:
                self.servo.hold_measured()
                return "travel_limit"
            now = time.monotonic()
            if pose[2, 3] < lowest_z - .00005:
                lowest_z, last_progress = pose[2, 3], now
            if now - last_progress > 2.:
                raise RuntimeError("Continuous descent made no measured progress")
            if now >= next_update and commanded_z > floor_z:
                target = reference.copy()
                target[2] = max(floor_z, commanded_z - .0001)
                feedback = self.servo._feedback_fresh_or_raise()
                if np.linalg.norm(target - feedback) <= .00045:
                    self.dispatch.model_seq += 1
                    self.servo.advance_descent(target, self.dispatch.model_seq)
                    commanded_z = target[2]
                    print("Continuous Z target and actual mm", round(commanded_z * 1000, 3),
                          round(pose[2, 3] * 1000, 3), flush=True)
                next_update = now + .10
            time.sleep(.005)
        raise RuntimeError("Continuous recontact timed out")


def main():
    import argparse
    from pathlib import Path
    from types import SimpleNamespace
    import subprocess
    from franka_pose_servo import FrankaDynamicServoV2

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--record-csv", type=Path)
    parser.add_argument("--fbta-step-deg", type=float, choices=(.2,.3), default=.2)
    parser.add_argument("--fbta-motion-mode", choices=("sequential","concurrent_axial"), default="sequential")
    parser.add_argument("--fbta-rotation-pair", action="store_true",
                        help="Select using the prior rotation's paired moment samples instead of stable contacts")
    parser.add_argument("--max-cycles", type=int, default=500,
                        help="Runtime iteration budget (includes non-motion retries)")
    parser.add_argument("--production-reactive", action="store_true")
    parser.add_argument("--near-mouth-spiral", action="store_true")
    parser.add_argument("--near-mouth-profile-alignment", action="store_true")
    parser.add_argument("--force-aware-near", action="store_true")
    parser.add_argument("--fast-search", action="store_true",
                        help="Calibrated adaptive far approach and local closed-loop Rz probes")
    parser.add_argument("--frame-force-tracking", action="store_true")
    parser.add_argument("--initial-contact-travel-mm", type=float, default=17.)
    parser.add_argument("--initial-contact-position", action="store_true")
    parser.add_argument("--coarse-seed-deg", type=int)
    parser.add_argument("--entry-benchmark", choices=("baseline", "fast", "local", "warm", "reactive", "reactive_guard"))
    parser.add_argument("--continuous-search", action="store_true")
    parser.add_argument("--velocity-search", action="store_true")
    parser.add_argument("--velocity-watchdog-s", type=float)
    parser.add_argument("--servo-z-check", action="store_true")
    parser.add_argument("--contact-only", action="store_true")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--reviewed-hover-mm", nargs=3, type=float, metavar=("X", "Y", "Z"))
    start.add_argument("--resume-after-scan", nargs=5, type=float,
                        metavar=("X_MM", "Y_MM", "Z_MM", "SURFACE_Z_MM", "SPIN_DEG"))
    parser.add_argument("--resume-fine-jam", action="store_true", help="Begin the next fine scan with the bounded jam recovery")
    parser.add_argument("--resume-verified-profile", action="store_true", help="Resume after the latest verified fine scan")
    parser.add_argument("--resume-view-axis", nargs=3, type=float,
                        metavar=("CENTER_X_MM", "CENTER_Y_MM", "NEXT_WAYPOINT"))
    parser.add_argument("--verify-lifted-fine-scan", action="store_true")
    parser.add_argument("--surface-x-probe", action="store_true",
                        help="From visual alignment, probe 2.4 mm along -X with continuous Y feedback")
    parser.add_argument("--hold-after-insertion", action="store_true", help="End motion at the insertion endpoint; manual withdrawal")
    parser.add_argument("--resume-contact-zero-raw", nargs=6, type=float, help="Previously verified airborne zero for a paused contact trial")
    parser.add_argument("--operator-x-correction-mm", type=float, default=0., help="One operator-reviewed near-mouth +X correction before resuming search")
    parser.add_argument("--resume-insertion", action="store_true", help="Continue a verified paused FB-TA insertion without rezeroing")
    args = parser.parse_args()
    if not 1 <= args.max_cycles <= 1500:
        parser.error("--max-cycles must be within 1 through 1500")
    if args.resume_view_axis is not None and (
            not args.resume_after_scan or not args.resume_verified_profile
            or args.resume_contact_zero_raw is None or not args.near_mouth_profile_alignment
            or not args.production_reactive or args.resume_insertion
            or not np.isfinite(args.resume_view_axis).all()
            or not 1 <= args.resume_view_axis[2] <= 21
            or not args.resume_view_axis[2].is_integer()):
        parser.error("--resume-view-axis requires a verified post-scan pose, existing airborne zero and a valid waypoint")
    if args.operator_x_correction_mm != 0. and (
            not 0. < args.operator_x_correction_mm <= 1.
            or args.resume_contact_zero_raw is None
            or not args.resume_verified_profile or args.resume_insertion):
        parser.error("Operator X correction requires a reviewed near-mouth resume, prior airborne zero, and 0 < correction <= 1 mm")
    if args.resume_insertion and args.resume_contact_zero_raw is None:
        parser.error("Insertion resume needs the original verified force zero")
    if args.resume_contact_zero_raw is not None and (not args.execute or not args.resume_after_scan or not np.isfinite(args.resume_contact_zero_raw).all()):
        parser.error("Contact resume requires execute, the reviewed surface pose, and the original force zero")
    if args.resume_verified_profile and (not args.resume_after_scan or args.resume_fine_jam):
        parser.error("--resume-verified-profile requires a non-jam post-scan resume")
    if args.surface_x_probe and (not args.execute or not args.velocity_search or not args.fast_search
            or not args.near_mouth_profile_alignment or args.resume_view_axis or args.resume_insertion):
        parser.error("--surface-x-probe requires fast velocity search and visual alignment")
    if args.resume_fine_jam and not args.resume_after_scan:
        parser.error("--resume-fine-jam requires --resume-after-scan")
    if args.contact_only and (not args.execute or not args.reviewed_hover_mm):
        parser.error("--contact-only requires --execute and --reviewed-hover-mm")
    if args.servo_z_check and (not args.execute or not args.reviewed_hover_mm):
        parser.error("--servo-z-check requires --execute and --reviewed-hover-mm")
    if args.velocity_search and (args.velocity_watchdog_s is None or not 0 < args.velocity_watchdog_s <= .15):
        parser.error("--velocity-search requires a verified robot-side timeout of at most 0.15 s")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    config["fbta_step_deg"] = args.fbta_step_deg
    config["fbta_motion_mode"] = args.fbta_motion_mode
    config["fbta_rotation_pair"] = args.fbta_rotation_pair
    config["near_mouth_spiral"] = bool(args.near_mouth_spiral)
    config["near_mouth_profile_alignment"] = bool(args.near_mouth_profile_alignment)
    config["force_aware_near"] = bool(args.force_aware_near)
    config["fast_search"] = bool(args.fast_search)
    if args.fast_search and (not args.production_reactive or not args.force_aware_near):
        parser.error("Fast search requires the reviewed reactive force-aware search")
    if args.near_mouth_profile_alignment and not args.fast_search:
        parser.error("Near-mouth profile alignment requires fast search")
    if args.force_aware_near and not args.production_reactive:
        parser.error("Force-aware near search needs production reactive velocity")
    if args.near_mouth_spiral and not args.production_reactive:
        parser.error("Spiral needs production reactive velocity mode")
    if args.hold_after_insertion:
        config["hold_after_insertion"] = True
    if not 0. < args.initial_contact_travel_mm <= 20.:
        parser.error("Initial contact travel must be between 0 and 20 mm")
    config["initial_contact_travel_mm"] = args.initial_contact_travel_mm
    config["initial_contact_position"] = args.initial_contact_position
    if args.frame_force_tracking:
        if not args.production_reactive or config["sctc_release_threshold_N"] != 5.:
            parser.error("--frame-force-tracking requires production reactive search with 5 N SCTC")
        config["frame_force_tracking"] = True
    if args.entry_benchmark:
        if not args.velocity_search or not args.reviewed_hover_mm:
            parser.error("--entry-benchmark requires velocity search and a verified hover")
        config["entry_benchmark"] = args.entry_benchmark
        if args.entry_benchmark in ("fast", "local", "reactive", "reactive_guard"):
            config["coarse_stride"] = 5
        if args.entry_benchmark in ("local", "reactive", "reactive_guard"):
            config["coarse_seed_deg"] = 5
        elif args.entry_benchmark == "warm":
            config["coarse_stride"] = 2
            config["coarse_seed_deg"] = 9
    if args.production_reactive:
        if args.entry_benchmark or not args.execute or not args.velocity_search or not (args.reviewed_hover_mm or args.resume_after_scan):
            parser.error("--production-reactive requires execution, velocity search and a verified hover")
        config.update(entry_benchmark="reactive_guard", stop_at_entry=False, coarse_stride=5,
                      recover_velocity_end=True)
        if args.coarse_seed_deg is not None:
            if not -15 <= args.coarse_seed_deg <= 15:
                parser.error("Coarse seed must be within the legacy scan range")
            config["coarse_seed_deg"] = args.coarse_seed_deg
    if args.surface_x_probe:
        config["surface_x_probe"] = True
    if args.verify_lifted_fine_scan:
        if not args.surface_x_probe or args.resume_after_scan:
            parser.error("Lifted fine-scan verification requires a fresh surface-probe run")
        config["verify_lifted_fine_scan"] = True
    if args.continuous_search or args.velocity_search:
        config["continuous_search"] = True
    if args.velocity_search:
        config["velocity_search"] = True
        config["velocity_watchdog_s"] = args.velocity_watchdog_s
    calibration = json.loads(args.calibration.read_text(encoding="utf-8-sig"))

    def read_only_pose():
        topic = "/robot_state_publisher_node_1/robot_state/O_T_EE"
        raw = subprocess.check_output(["timeout", "5", "rostopic", "echo", "-n", "1", topic], text=True)
        matrix = np.array(json.loads(raw.splitlines()[0])).reshape(4, 4, order="F")
        return SimpleNamespace(matrix=matrix)

    with socket.socket() as receiver:
        receiver.bind((os.environ["PEG_ROBOT_HOST"], 5006))
        receiver.listen(1)
        receiver.settimeout(25)
        vision = socket.create_connection((os.environ["PEG_VISION_HOST"], 5005), timeout=10)
        force, _ = receiver.accept()
    vision.settimeout(4)
    force.settimeout(4)
    inputs = TrialInputs()
    runtime = None

    def on_force_frame(stamp, sequence, sample):
        if runtime is not None:
            runtime.on_force_frame(stamp, sequence, sample)

    inputs.start(force, vision, on_force_frame=on_force_frame if args.frame_force_tracking else None)
    deadline = time.monotonic() + 6
    while True:
        try:
            inputs.raw_force()
            break
        except RuntimeError:
            if time.monotonic() > deadline:
                raise
            time.sleep(.02)

    precheck = read_only_pose().matrix
    resume = args.resume_after_scan
    hover = np.asarray(resume[:3]) / 1000. if resume else [.59085,.06952,.05645]
    if args.reviewed_hover_mm:
        hover = np.asarray(args.reviewed_hover_mm) / 1000.
        if not np.isfinite(hover).all():
            raise RuntimeError("Invalid reviewed hover position")
    if resume:
        clearance_mm = resume[2] - resume[3]
        if args.resume_insertion:
            valid_clearance = (-float(config.get("insertion_depth_mm",20.))-.2 <= clearance_mm
                               <= -SEARCH_DEPTH_MM+VELOCITY_DEPTH_TOLERANCE_MM)
        else:
            valid_clearance = (-SEARCH_DEPTH_MM-.2 <= clearance_mm <= 1.5 if args.resume_contact_zero_raw is not None
                               else 1 < clearance_mm <= 8)
        if not np.isfinite(resume).all() or not valid_clearance:
            raise RuntimeError("Invalid reviewed post-scan pose or surface reference")
    if np.linalg.norm(precheck[:3, 3] - hover) > (.001 if resume or args.reviewed_hover_mm else .002):
        raise RuntimeError(f"Start outside reviewed hover position: {precheck[:3, 3]}")
    if args.execute:
        servo = FrankaDynamicServoV2()
        record = None
        timing = None
        try:
            runtime = TrialRuntime(servo, inputs, config, calibration)
            if args.record_csv:
                from franka_trial_record import TrialRecord
                record = runtime.record = TrialRecord(args.record_csv)
                from franka_search_timing import SearchStepTiming
                timing_path=args.record_csv.with_name(args.record_csv.stem+"-search-timing.csv")
                timing=runtime.search_timing=SearchStepTiming(timing_path)
                timing.attach(runtime)
            if args.resume_contact_zero_raw is not None:
                runtime.origin = runtime.pose()
                runtime.zero = np.asarray(args.resume_contact_zero_raw, dtype=float)
                runtime.force_cursor = time.monotonic()
                runtime.loop.stage.arrived()
                runtime.loop.stage.zero_ready()
                runtime.loop.stage.on_force("axis_touch_hole_face")
                runtime.loop.stage.on_vision({"move_cmd": "DQN_True"}, True)
                event, _, base = runtime._force_state()
                if event.startswith("stop_"):
                    raise RuntimeError(f"Contact resume prohibited by {event}: {base}")
                print("Resume paused contact with previous airborne zero; no in-contact re-zero", flush=True)
            else:
                print(runtime.preflight(), flush=True)
            if args.servo_z_check:
                start_z = runtime.pose()[2, 3]
                if start_z < .075:
                    raise RuntimeError("Insufficient clearance for airborne Z check")
                try:
                    reason = runtime._servo_recontact(start_z - .001)
                finally:
                    if runtime.velocity_search is not None:
                        runtime.velocity_search.stop()
                print("Airborne Z check", reason, "measured delta mm",
                      (runtime.pose()[2, 3] - start_z) * 1000., flush=True)
                return
            if args.contact_only:
                result = runtime._descend_until_contact(runtime.origin[2, 3] - .002)
                print("Contact check", result, runtime.pose().tolist(), flush=True)
                return
            if resume:
                runtime.touch_reference = runtime.origin.copy()
                runtime.touch_reference[2, 3] = resume[3] / 1000.
                runtime.loop.coarse_done = True
                runtime.loop.stage.search_enabled = True
                runtime.execution.spin_deg = resume[4]
                runtime.profile_lift_pending = args.resume_fine_jam
                runtime.profile_verified = args.resume_verified_profile
                if args.resume_verified_profile and runtime.fast_search and runtime.near_mouth_profile_alignment:
                    runtime.local_profile_ready = True
                    runtime.fast_spin_due = True
                if args.resume_verified_profile and args.resume_contact_zero_raw is not None and not args.resume_insertion:
                    runtime.near_x_seen_minus = True  # prior reviewed near-mouth search
                if args.resume_insertion:
                    runtime.loop.stage.on_vision({"signal":"done"},True)
                    if runtime.loop.stage.phase != "inserting":
                        raise RuntimeError("Verified insertion stage could not be restored")
                    print("Resuming FB-TA insertion directly with original force zero",flush=True)
                print("Resume after coarse scan, surface Z mm", resume[3],
                      "spin deg", resume[4], flush=True)
            if args.operator_x_correction_mm:
                runtime.operator_x_correction(args.operator_x_correction_mm)
            view_axis_resume = None
            if args.resume_view_axis is not None:
                center = np.asarray(args.resume_view_axis[:2], dtype=float) / 1000.
                index = int(args.resume_view_axis[2])
                waypoints = view_axis_waypoints(calibration)
                target = center + waypoints[index - 1] / 1000.
                if np.linalg.norm(runtime.pose()[:2, 3] - target) > .0004:
                    raise RuntimeError("Measured pose is outside the reviewed view-axis resume waypoint")
                view_axis_resume = waypoints, center, index
                print(f"Resume view-axis waypoint {index}/{len(waypoints)} with original center "
                      f"{center * 1000.} mm", flush=True)
            print(runtime.run(max_cycles=args.max_cycles, view_axis_resume=view_axis_resume), flush=True)
        finally:
            if record is not None:
                record.close()
            if timing is not None:
                timing.close()
            servo.close()
    else:
        servo = SimpleNamespace(fa=SimpleNamespace(get_pose=read_only_pose))
        print(TrialRuntime(servo, inputs, config, calibration).preflight(), flush=True)


if __name__ == "__main__":
    main()
