#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import socket
import threading
import time
import traceback

import numpy as np
import rospy

from autolab_core import RigidTransform
from frankapy import FrankaArm, SensorDataMessageType
from frankapy import FrankaConstants as FC
from frankapy.proto import (
    PosePositionSensorMessage,
    ShouldTerminateSensorMessage,
)
from frankapy.proto_utils import (
    sensor_proto2ros_msg,
    make_sensor_group_msg,
)
from franka_interface_msgs.msg import SensorDataGroup


HOST = "127.0.0.1"
PORT = 5007
MAX_ROTATION_STEP_DEG = 1.5
ROTATION_TOL_DEG = 0.35

# Persistent dynamic-servo publisher.
PUBLISH_HZ = 100.0

# Feedback is deliberately decoupled from the 100-Hz publisher so a slow
# GET_POSE never starves pose streaming.
FEEDBACK_HZ = 50.0

# This is the lifetime ceiling of the WHOLE dynamic session, not per target.
SESSION_DURATION_S = 1000.0
SESSION_BUFFER_S = 10.0

# If the WSL controller process disappears, stop the long-lived skill.
TARGET_STREAM_STALE_STOP_S = 2.0

# Every model target is generated from a fresh measured pose with <=0.3 mm
# deployed policy cap, so 0.5 mm is a fail-closed server sanity envelope.
MAX_TARGET_FROM_MEASURED_M = 0.0005

# SCTC release can move up to sqrt(3)*0.1 mm when XYZ overload together.
MAX_SAFETY_OVERRIDE_FROM_MEASURED_M = 0.00025

# Completion is measured, not time-based.  The actual tolerance is adapted
# from the distance present when a target becomes active.
COMPLETE_TOL_MIN_M = 0.000020
COMPLETE_TOL_MAX_M = 0.000080  # V2.1: 25% of 0.3 mm -> 0.075 mm
COMPLETE_TOL_FRACTION = 0.25
COMPLETE_DWELL_FEEDBACK_TICKS = 2

# Legacy HOME->P70 MOVE_POSE compatibility only.
LEGACY_TRANSLATION_SPEED_MPS = 0.020
LEGACY_ROTATION_SPEED_DEGPS = 1.0
LEGACY_DURATION_MIN_S = 2.0
LEGACY_TRACKING_MAX_MM = 3.0

WORKSPACE = (
    (0.2, 0.8),
    (-0.5, 0.5),
    (0.02, 0.8),
)

FORCE_THRESHOLDS = [15, 15, 10, 10, 10, 10]


def _send_json(conn, obj):
    payload = (
        json.dumps(
            obj,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    conn.sendall(payload)


def _pose_dict(pose):
    return {
        "position_m":
            np.asarray(
                pose.translation,
                dtype=np.float64,
            ).reshape(3).tolist(),

        "rotation_matrix":
            np.asarray(
                pose.rotation,
                dtype=np.float64,
            ).reshape(3, 3).tolist(),

        "from_frame":
            str(
                getattr(
                    pose,
                    "from_frame",
                    "franka_tool",
                )
            ),

        "to_frame":
            str(
                getattr(
                    pose,
                    "to_frame",
                    "world",
                )
            ),
    }


def _validate_position(value):
    p = np.asarray(
        value,
        dtype=np.float64,
    ).reshape(3)

    if not np.all(np.isfinite(p)):
        raise ValueError(
            "position contains NaN/Inf"
        )

    for i, (lo, hi) in enumerate(WORKSPACE):
        if not (
            float(lo)
            <= float(p[i])
            <= float(hi)
        ):
            raise ValueError(
                f"axis {i} outside workspace: "
                f"{float(p[i]):.9f}"
            )

    return p


def _validate_rotation(value):
    R = np.asarray(
        value,
        dtype=np.float64,
    ).reshape(3, 3)

    if not np.all(np.isfinite(R)):
        raise ValueError(
            "rotation contains NaN/Inf"
        )

    ortho_err = float(
        np.max(
            np.abs(
                R.T @ R
                - np.eye(3)
            )
        )
    )

    det = float(
        np.linalg.det(R)
    )

    if ortho_err > 0.02:
        raise ValueError(
            "rotation is not near orthonormal: "
            f"{ortho_err}"
        )

    if abs(det - 1.0) > 0.02:
        raise ValueError(
            "rotation determinant not near +1: "
            f"{det}"
        )

    return R


def _rotation_angle_deg(R0, R1):
    rel = (
        np.asarray(R0, dtype=np.float64).T
        @ np.asarray(R1, dtype=np.float64)
    )

    c = float(
        np.clip(
            (np.trace(rel) - 1.0) * 0.5,
            -1.0,
            1.0,
        )
    )

    return float(
        math.degrees(
            math.acos(c)
        )
    )


def _angle_deg(first, second):
    relative = first.T @ second
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(cosine))


class FrankaDynamicServoV2:
    """
    One FrankaArm owner with two mutually-exclusive execution modes:

      IDLE
        ├─ legacy MOVE_POSE  (HOME -> P70 only)
        └─ persistent dynamic servo

    Dynamic model-target semantics:
      active_target  : repeated at 100 Hz until measured completion
      pending_target : capacity 1, latest wins
      model target   : NEVER preempts active target
      safety target  : CAN preempt active target

    The 5-N safety release lives in the WSL supervisor because the SRI force
    sensor is attached there.  SAFETY_OVERRIDE is therefore an explicit,
    privileged immediate-preemption path.
    """

    def __init__(self):
        self.fa = FrankaArm(
            with_gripper=False,
        )

        self.pub = rospy.Publisher(
            FC.DEFAULT_SENSOR_PUBLISHER_TOPIC,
            SensorDataGroup,
            queue_size=1000,
        )

        self.lock = threading.RLock()
        self.stop_gate = threading.Lock()
        self.mode_gate = threading.Lock()

        self.shutdown = threading.Event()

        self.mode = "IDLE"
        self.generation = 0

        self.dynamic_active = False
        self.legacy_active = False
        self.stop_requested = False

        self.t0_ros = None
        self.msg_id = 2

        self.active_target = None
        self.active_seq = None
        self.active_kind = "hold"
        self.active_done = True
        self.active_rotation = None
        self.active_start_error_m = 0.0
        self.active_complete_tol_m = COMPLETE_TOL_MIN_M
        self.complete_dwell = 0

        self.pending_target = None
        self.pending_seq = None
        self.pending_overwrites = 0
        self.pending_dropped_safety = 0

        self.safety_lock = False
        self.safety_seq = 0
        self.safety_overrides = 0

        self.last_client_seq = -1
        self.last_rx_monotonic = None

        self.measured_pos = None
        self.measured_rot = None
        self.measured_monotonic = None
        self.active_error_m = None

        self.pub_count = 0
        self.feedback_count = 0
        self.promotions = 0

        self.last_stop = None
        self.last_error = None

        self.publisher_thread = threading.Thread(
            target=self._publisher_loop,
            daemon=True,
            name="dynamic-servo-publisher",
        )

        self.feedback_thread = threading.Thread(
            target=self._feedback_loop,
            daemon=True,
            name="dynamic-servo-feedback",
        )

        self.publisher_thread.start()
        self.feedback_thread.start()

    def _elapsed(self):
        if self.t0_ros is None:
            return 0.0

        return max(
            0.0,
            rospy.Time.now().to_time()
            - float(self.t0_ros),
        )

    def _dynamic_ready_or_raise(self):
        if (
            not self.dynamic_active
            or self.mode != "DYNAMIC"
        ):
            raise RuntimeError(
                "dynamic servo is not active"
            )

    def _feedback_fresh_or_raise(
        self,
        max_age_s=0.25,
    ):
        with self.lock:
            pos = (
                None
                if self.measured_pos is None
                else self.measured_pos.copy()
            )

            stamp = self.measured_monotonic

        if pos is None or stamp is None:
            # One bounded synchronous fallback for startup only.
            pose = self.fa.get_pose()

            pos = _validate_position(
                pose.translation
            )

            with self.lock:
                self.measured_pos = pos.copy()
                self.measured_rot = np.asarray(
                    pose.rotation,
                    dtype=np.float64,
                ).reshape(3, 3).copy()
                self.measured_monotonic = (
                    time.monotonic()
                )

            return pos

        age = (
            time.monotonic()
            - float(stamp)
        )

        if age > float(max_age_s):
            raise RuntimeError(
                "servo feedback stale: "
                f"{age:.3f}s"
            )

        return pos

    def _completion_tol(
        self,
        start_error_m,
    ):
        return float(
            max(
                COMPLETE_TOL_MIN_M,
                min(
                    COMPLETE_TOL_MAX_M,
                    COMPLETE_TOL_FRACTION
                    * float(start_error_m),
                ),
            )
        )

    def _activate_target_locked(
        self,
        target,
        *,
        seq,
        kind,
        measured_pos,
        rotation=None,
    ):
        target = np.asarray(
            target,
            dtype=np.float64,
        ).reshape(3).copy()

        measured_pos = np.asarray(
            measured_pos,
            dtype=np.float64,
        ).reshape(3)

        start_error = float(
            np.linalg.norm(
                target
                - measured_pos
            )
        )

        self.active_target = target
        self.active_seq = seq
        self.active_kind = str(kind)
        if rotation is not None:
            self._hold_quat = RigidTransform(rotation=rotation).quaternion.copy()
        self.active_rotation = rotation

        self.active_done = bool(
            rotation is None and
            start_error
            <= COMPLETE_TOL_MIN_M
        )

        self.active_start_error_m = (
            start_error
        )

        self.active_complete_tol_m = (
            self._completion_tol(
                start_error
            )
        )

        self.complete_dwell = 0
        self.active_error_m = start_error

    def _promote_pending_locked(
        self,
        measured_pos,
    ):
        if self.pending_target is None:
            return False

        if self.safety_lock:
            return False

        target = (
            self.pending_target.copy()
        )

        seq = self.pending_seq

        self.pending_target = None
        self.pending_seq = None

        self._activate_target_locked(
            target,
            seq=seq,
            kind="model",
            measured_pos=measured_pos,
        )

        self.promotions += 1

        print(
            "[SERVO PROMOTE] "
            f"seq={seq} "
            f"start_error_mm="
            f"{self.active_start_error_m*1000.0:.4f} "
            f"tol_mm="
            f"{self.active_complete_tol_m*1000.0:.4f}",
            flush=True,
        )

        return True

    def status(self):
        with self.lock:
            now = time.monotonic()

            target_age = (
                None
                if self.last_rx_monotonic is None
                else max(
                    0.0,
                    now
                    - self.last_rx_monotonic,
                )
            )

            feedback_age = (
                None
                if self.measured_monotonic
                is None
                else max(
                    0.0,
                    now
                    - self.measured_monotonic,
                )
            )

            return {
                "mode":
                    self.mode,

                "active":
                    bool(
                        self.dynamic_active
                    ),

                "legacy_active":
                    bool(
                        self.legacy_active
                    ),

                "generation":
                    int(
                        self.generation
                    ),

                "publish_hz":
                    PUBLISH_HZ,

                "feedback_hz":
                    FEEDBACK_HZ,

                "pub_count":
                    int(
                        self.pub_count
                    ),

                "feedback_count":
                    int(
                        self.feedback_count
                    ),

                "active_target_m":
                    (
                        None
                        if self.active_target
                        is None
                        else
                        self.active_target.tolist()
                    ),

                "active_seq":
                    self.active_seq,

                "active_kind":
                    self.active_kind,

                "active_done":
                    bool(
                        self.active_done
                    ),

                "active_error_mm":
                    (
                        None
                        if self.active_error_m
                        is None
                        else
                        float(
                            self.active_error_m
                            * 1000.0
                        )
                    ),

                "active_complete_tol_mm":
                    float(
                        self.active_complete_tol_m
                        * 1000.0
                    ),

                "pending_target_m":
                    (
                        None
                        if self.pending_target
                        is None
                        else
                        self.pending_target.tolist()
                    ),

                "pending_seq":
                    self.pending_seq,

                "pending_overwrites":
                    int(
                        self.pending_overwrites
                    ),

                "pending_dropped_safety":
                    int(
                        self.pending_dropped_safety
                    ),

                "promotions":
                    int(
                        self.promotions
                    ),

                "safety_lock":
                    bool(
                        self.safety_lock
                    ),

                "safety_overrides":
                    int(
                        self.safety_overrides
                    ),

                "target_age_s":
                    target_age,

                "feedback_age_s":
                    feedback_age,

                "last_stop":
                    self.last_stop,

                "last_error":
                    self.last_error,
            }

    def start_servo(self):
        """
        V2.1 startup contract.

        Match the local FrankaPy dynamic-pose example exactly where it
        matters:

          1. start goto_pose(... dynamic=True) with block=True;
          2. let FrankaPy perform its DYNAMIC_SKILL_WAIT_TIME handshake;
          3. ONLY AFTER that returns, establish the sensor-message timebase;
          4. then allow the 100-Hz publisher to emit PosePosition messages.

        The old V2 used block=False and started t0 before the skill handshake.
        That can leave every streamed timestamp ahead of / misaligned with the
        trajectory-generator skill timebase, producing ACKed SET_TARGETs that
        are never physically consumed.
        """
        with self.mode_gate:
            with self.lock:
                if self.mode != "IDLE":
                    raise RuntimeError(
                        "robot executor is not IDLE: "
                        f"{self.mode}"
                    )

                self.mode = "DYNAMIC_STARTING"

            self.fa.wait_for_franka_interface(
                timeout=5.0
            )

            p0 = self.fa.get_pose()

            pos = _validate_position(
                p0.translation
            )

            rot = _validate_rotation(
                p0.rotation
            )

            quat = np.asarray(
                p0.quaternion,
                dtype=np.float64,
            ).reshape(4)

            if not np.all(np.isfinite(quat)):
                with self.lock:
                    self.mode = "IDLE"

                raise RuntimeError(
                    "start quaternion NaN/Inf"
                )

            # Prepare state, but DO NOT enable the publisher and DO NOT start
            # the dynamic sensor timebase yet.
            with self.lock:
                self.generation += 1
                generation = self.generation

                self.stop_requested = False
                self.t0_ros = None
                self.msg_id = 2

                self.pub_count = 0
                self.feedback_count = 0

                self.last_client_seq = -1
                self.last_rx_monotonic = None

                self.measured_pos = pos.copy()
                self.measured_rot = rot.copy()
                self.measured_monotonic = time.monotonic()

                self.pending_target = None
                self.pending_seq = None

                self.pending_overwrites = 0
                self.pending_dropped_safety = 0

                self.safety_lock = False
                self.safety_overrides = 0
                self.safety_seq = 0

                self.promotions = 0

                self._activate_target_locked(
                    pos,
                    seq=0,
                    kind="hold",
                    measured_pos=pos,
                )
                self.active_done = True
                self.active_rotation = None

                self._hold_quat = quat.copy()

                self.last_stop = None
                self.last_error = None

            try:
                # IMPORTANT: block=True is intentional for dynamic skills.
                # FrankaPy does NOT block for SESSION_DURATION_S here; its
                # dynamic path returns after the short startup handshake.
                self.fa.goto_pose(
                    p0,
                    duration=SESSION_DURATION_S,
                    dynamic=True,
                    buffer_time=SESSION_BUFFER_S,
                    use_impedance=True,
                    force_thresholds=FORCE_THRESHOLDS,
                    block=True,
                    ignore_errors=False,
                    skill_desc="LeWM-DynamicServo-V2.1",
                )

            except Exception:
                with self.lock:
                    self.mode = "IDLE"

                raise

            # Official example defines init_time AFTER goto_pose(dynamic=True)
            # returns. Do the same, then release the publisher.
            with self.lock:
                self.t0_ros = rospy.Time.now().to_time()
                self.last_rx_monotonic = time.monotonic()

                self.dynamic_active = True
                self.mode = "DYNAMIC"

            print(
                "[START_SERVO V2.1] "
                f"generation={generation} "
                f"dynamic_wait_s={float(FC.DYNAMIC_SKILL_WAIT_TIME):.3f} "
                f"pose_mm={np.round(pos*1000.0,6)}",
                flush=True,
            )

            return generation, p0

    def heartbeat(self):
        with self.lock:
            self._dynamic_ready_or_raise()

            self.last_rx_monotonic = (
                time.monotonic()
            )

            return self.generation

    def hold_measured(self):
        """Immediately replace an active motion with a hold at fresh feedback."""
        with self.lock:
            self._dynamic_ready_or_raise()
            measured = self._feedback_fresh_or_raise()
            self.pending_target = None
            self.pending_seq = None
            self._activate_target_locked(measured, seq=self.active_seq, kind="hold",
                                         measured_pos=measured, rotation=self.measured_rot.copy())

    def advance_descent(self, position, client_seq):
        """Replace a running translation target during a monitored descent."""
        target = _validate_position(position)
        with self.lock:
            self._dynamic_ready_or_raise()
            measured = self._feedback_fresh_or_raise()
            if self.safety_lock or self.pending_target is not None:
                raise RuntimeError("Cannot advance descent with a pending or safety target")
            if client_seq <= self.last_client_seq or np.linalg.norm(target - measured) > MAX_TARGET_FROM_MEASURED_M:
                raise RuntimeError("Continuous descent target exceeded the feedback window")
            self.last_client_seq = client_seq
            self.last_rx_monotonic = time.monotonic()
            self._activate_target_locked(target, seq=client_seq, kind="descent", measured_pos=measured)

    def set_model_target(
        self,
        position_m,
        client_seq,
        rotation=None,
    ):
        if rotation is not None:
            rotation = _validate_rotation(rotation)
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6):
                raise ValueError("rotation must be right-handed and orthonormal")
        target = _validate_position(
            position_m
        )

        if (
            isinstance(client_seq, bool)
            or
            not isinstance(client_seq, int)
        ):
            raise ValueError(
                "client_seq must be int"
            )

        measured = (
            self._feedback_fresh_or_raise()
        )

        target_from_measured = float(
            np.linalg.norm(
                target
                - measured
            )
        )

        if (
            target_from_measured
            >
            MAX_TARGET_FROM_MEASURED_M
            + 1e-12
        ):
            raise ValueError(
                "model target is too far from "
                "fresh measured pose: "
                f"{target_from_measured*1000.0:.6f} mm "
                f"> "
                f"{MAX_TARGET_FROM_MEASURED_M*1000.0:.3f} mm"
            )

        with self.lock:
            self._dynamic_ready_or_raise()

            if (
                client_seq
                <= self.last_client_seq
            ):
                raise ValueError(
                    "client_seq must strictly increase"
                )

            self.last_client_seq = (
                client_seq
            )

            self.last_rx_monotonic = (
                time.monotonic()
            )

            if self.safety_lock:
                self.pending_dropped_safety += 1

                return {
                    "generation":
                        self.generation,

                    "client_seq":
                        client_seq,

                    "queued":
                        False,

                    "dropped_due_safety":
                        True,

                    "target_from_measured_mm":
                        target_from_measured
                        * 1000.0,
                }

            if rotation is not None:
                if not self.active_done or self.pending_target is not None:
                    raise RuntimeError("Wait for the previous target before changing orientation")
                if _angle_deg(self.measured_rot, rotation) > MAX_ROTATION_STEP_DEG:
                    raise ValueError("Orientation target exceeds the per-step angle limit")

            # If the previous active target has already completed, activate
            # this target immediately.  Otherwise overwrite the one pending
            # slot.  No model command ever preempts active motion.
            if self.active_done:
                self._activate_target_locked(
                    target,
                    seq=client_seq,
                    kind="model",
                    measured_pos=measured,
                    rotation=rotation,
                )

                self.promotions += 1

                queued = False

            else:
                if self.pending_target is not None:
                    self.pending_overwrites += 1

                self.pending_target = (
                    target.copy()
                )

                self.pending_seq = (
                    client_seq
                )

                queued = True

            return {
                "generation":
                    self.generation,

                "client_seq":
                    client_seq,

                "queued":
                    queued,

                "dropped_due_safety":
                    False,

                "active_seq":
                    self.active_seq,

                "pending_seq":
                    self.pending_seq,

                "target_from_measured_mm":
                    target_from_measured
                    * 1000.0,
            }

    def safety_override(
        self,
        position_m,
        safety_seq,
    ):
        target = _validate_position(
            position_m
        )

        if (
            isinstance(safety_seq, bool)
            or
            not isinstance(safety_seq, int)
        ):
            raise ValueError(
                "safety_seq must be int"
            )

        measured = (
            self._feedback_fresh_or_raise()
        )

        distance = float(
            np.linalg.norm(
                target
                - measured
            )
        )

        if (
            distance
            >
            MAX_SAFETY_OVERRIDE_FROM_MEASURED_M
            + 1e-12
        ):
            raise ValueError(
                "safety override too far from "
                "fresh measured pose: "
                f"{distance*1000.0:.6f} mm"
            )

        with self.lock:
            self._dynamic_ready_or_raise()

            if safety_seq <= self.safety_seq:
                raise ValueError(
                    "safety_seq must strictly increase"
                )

            self.safety_seq = (
                safety_seq
            )

            self.last_rx_monotonic = (
                time.monotonic()
            )

            # Safety is allowed to PREEMPT the model target.
            self.safety_lock = True

            # A model target computed before the overload is stale.
            self.pending_target = None
            self.pending_seq = None
            self._hold_quat = RigidTransform(rotation=self.measured_rot).quaternion.copy()

            self._activate_target_locked(
                target,
                seq=f"safety:{safety_seq}",
                kind="safety",
                measured_pos=measured,
            )

            self.safety_overrides += 1

            generation = (
                self.generation
            )

        print(
            "[SAFETY OVERRIDE] "
            f"seq={safety_seq} "
            f"delta_mm="
            f"{np.round((target-measured)*1000.0,6)}",
            flush=True,
        )

        return {
            "generation":
                generation,

            "safety_seq":
                safety_seq,

            "distance_mm":
                distance * 1000.0,
        }

    def clear_safety_lock(self):
        measured = (
            self._feedback_fresh_or_raise()
        )

        with self.lock:
            self._dynamic_ready_or_raise()

            if not self.safety_lock:
                return {
                    "generation":
                        self.generation,

                    "cleared":
                        False,

                    "reason":
                        "already_clear",
                }

            if not self.active_done:
                raise RuntimeError(
                    "cannot clear safety lock before "
                    "safety target completes"
                )

            self.safety_lock = False

            promoted = (
                self._promote_pending_locked(
                    measured
                )
            )

            return {
                "generation":
                    self.generation,

                "cleared":
                    True,

                "promoted_pending":
                    promoted,
            }

    def _publish_pose(
        self,
        target,
        quat,
        msg_id,
    ):
        proto = (
            PosePositionSensorMessage(
                id=int(msg_id),
                timestamp=float(
                    self._elapsed()
                ),
                position=np.asarray(
                    target,
                    dtype=np.float64,
                ).reshape(3).tolist(),
                quaternion=np.asarray(
                    quat,
                    dtype=np.float64,
                ).reshape(4).tolist(),
            )
        )

        self.pub.publish(
            make_sensor_group_msg(
                trajectory_generator_sensor_msg=(
                    sensor_proto2ros_msg(
                        proto,
                        SensorDataMessageType
                        .POSE_POSITION,
                    )
                )
            )
        )

    def _publisher_loop(self):
        dt = 1.0 / PUBLISH_HZ
        next_t = time.monotonic()

        while not self.shutdown.is_set():
            now = time.monotonic()

            if now < next_t:
                time.sleep(
                    min(
                        0.002,
                        next_t - now,
                    )
                )
                continue

            next_t = max(
                next_t + dt,
                now,
            )

            with self.lock:
                if not self.dynamic_active:
                    continue

                target = (
                    self.active_target.copy()
                )

                msg_id = self.msg_id
                self.msg_id += 1

                # Hold orientation captured at START_SERVO.
                pose_now_rot = (
                    self.measured_rot
                )

                # Quaternion remains the START pose quaternion stored below.
                quat = getattr(
                    self,
                    "_hold_quat",
                    None,
                )

                last_rx = (
                    self.last_rx_monotonic
                )

            if quat is None:
                try:
                    pose = self.fa.get_pose()
                    quat = np.asarray(
                        pose.quaternion,
                        dtype=np.float64,
                    ).reshape(4)

                    with self.lock:
                        self._hold_quat = (
                            quat.copy()
                        )

                except Exception as exc:
                    with self.lock:
                        self.last_error = (
                            "publisher quat: "
                            + repr(exc)
                        )

                    self.stop(
                        "PUBLISHER_QUAT_FAILURE"
                    )
                    continue

            if (
                last_rx is not None
                and
                time.monotonic()
                - last_rx
                >
                TARGET_STREAM_STALE_STOP_S
            ):
                self.stop(
                    "TARGET_STREAM_STALE"
                )
                continue

            try:
                self._publish_pose(
                    target,
                    quat,
                    msg_id,
                )

                with self.lock:
                    self.pub_count += 1

                if (
                    msg_id % 10 == 0
                    and
                    self.fa.is_skill_done(
                        ignore_errors=True
                    )
                ):
                    with self.lock:
                        if self.dynamic_active:
                            self.dynamic_active = False
                            self.mode = "IDLE"
                            self.last_error = (
                                "dynamic skill ended "
                                "unexpectedly"
                            )

            except Exception as exc:
                with self.lock:
                    self.last_error = (
                        "publisher: "
                        + repr(exc)
                    )

                try:
                    self.stop(
                        "PUBLISHER_EXCEPTION"
                    )
                except Exception:
                    traceback.print_exc()

    def _feedback_loop(self):
        dt = 1.0 / FEEDBACK_HZ
        next_t = time.monotonic()

        while not self.shutdown.is_set():
            now = time.monotonic()

            if now < next_t:
                time.sleep(
                    min(
                        0.005,
                        next_t - now,
                    )
                )
                continue

            next_t = max(
                next_t + dt,
                now,
            )

            with self.lock:
                active = (
                    self.dynamic_active
                )

            if not active:
                continue

            try:
                pose = self.fa.get_pose()

                measured = _validate_position(
                    pose.translation
                )

                rot = _validate_rotation(
                    pose.rotation
                )

                now_m = time.monotonic()

                with self.lock:
                    if not self.dynamic_active:
                        continue

                    self.measured_pos = (
                        measured.copy()
                    )

                    self.measured_rot = (
                        rot.copy()
                    )

                    self.measured_monotonic = (
                        now_m
                    )

                    self.feedback_count += 1

                    error = float(
                        np.linalg.norm(
                            measured
                            - self.active_target
                        )
                    )

                    self.active_error_m = (
                        error
                    )

                    if (
                        error
                        <= self.active_complete_tol_m
                        and (self.active_rotation is None
                             or _angle_deg(rot, self.active_rotation) <= ROTATION_TOL_DEG)
                    ):
                        self.complete_dwell += 1
                    else:
                        self.complete_dwell = 0

                    if (
                        not self.active_done
                        and
                        self.complete_dwell
                        >=
                        COMPLETE_DWELL_FEEDBACK_TICKS
                    ):
                        self.active_done = True

                        print(
                            "[SERVO COMPLETE] "
                            f"seq={self.active_seq} "
                            f"kind={self.active_kind} "
                            f"error_mm="
                            f"{error*1000.0:.4f}",
                            flush=True,
                        )

                    if (
                        self.active_done
                        and
                        not self.safety_lock
                    ):
                        self._promote_pending_locked(
                            measured
                        )

            except Exception as exc:
                with self.lock:
                    self.last_error = (
                        "feedback: "
                        + repr(exc)
                    )

                try:
                    self.stop(
                        "FEEDBACK_EXCEPTION"
                    )
                except Exception:
                    traceback.print_exc()

    def legacy_move_pose(
        self,
        position_m,
        rotation_matrix,
    ):
        target_pos = _validate_position(
            position_m
        )

        target_rot = _validate_rotation(
            rotation_matrix
        )

        with self.mode_gate:
            with self.lock:
                if self.mode != "IDLE":
                    raise RuntimeError(
                        "robot executor is not IDLE: "
                        f"{self.mode}"
                    )

                self.mode = "LEGACY"
                self.legacy_active = True
                self.stop_requested = False
                self.generation += 1

                generation = (
                    self.generation
                )

            try:
                self.fa.wait_for_franka_interface(
                    timeout=5.0
                )

                before_pose = (
                    self.fa.get_pose()
                )

                before_pos = (
                    _validate_position(
                        before_pose.translation
                    )
                )

                before_rot = (
                    _validate_rotation(
                        before_pose.rotation
                    )
                )

                translation_time_s = (
                    float(
                        np.linalg.norm(
                            target_pos
                            - before_pos
                        )
                    )
                    /
                    LEGACY_TRANSLATION_SPEED_MPS
                )

                rotation_time_s = (
                    _rotation_angle_deg(
                        before_rot,
                        target_rot,
                    )
                    /
                    LEGACY_ROTATION_SPEED_DEGPS
                )

                duration_s = max(
                    LEGACY_DURATION_MIN_S,
                    translation_time_s,
                    rotation_time_s,
                )

                target_pose = RigidTransform(
                    rotation=target_rot,
                    translation=target_pos,
                    from_frame=str(
                        getattr(
                            before_pose,
                            "from_frame",
                            "franka_tool",
                        )
                    ),
                    to_frame=str(
                        getattr(
                            before_pose,
                            "to_frame",
                            "world",
                        )
                    ),
                )

                print(
                    "[LEGACY MOVE START] "
                    f"generation={generation} "
                    f"delta_mm="
                    f"{np.round((target_pos-before_pos)*1000.0,6)} "
                    f"duration_s={duration_s:.3f}",
                    flush=True,
                )

                self.fa.goto_pose(
                    target_pose,
                    duration=duration_s,
                    use_impedance=False,
                    force_thresholds=(
                        FORCE_THRESHOLDS
                    ),
                    block=False,
                    ignore_errors=False,
                    skill_desc=(
                        "LeWM-LegacyArrival-V2"
                    ),
                )

                deadline = (
                    time.monotonic()
                    + duration_s
                    + 15.0
                )

                while True:
                    with self.lock:
                        stopped = (
                            self.stop_requested
                        )

                    if stopped:
                        break

                    if self.fa.is_skill_done(
                        ignore_errors=True
                    ):
                        break

                    if (
                        time.monotonic()
                        > deadline
                    ):
                        self.fa.stop_skill()
                        raise RuntimeError(
                            "legacy MOVE_POSE timeout"
                        )

                    time.sleep(0.02)

                action_state = int(
                    self.fa._client.get_state()
                )

                after_pose = (
                    self.fa.get_pose()
                )

                after_pos = (
                    _validate_position(
                        after_pose.translation
                    )
                )

                tracking_mm = float(
                    np.linalg.norm(
                        after_pos
                        - target_pos
                    )
                    * 1000.0
                )

                with self.lock:
                    was_stopped = (
                        self.stop_requested
                    )

                if was_stopped:
                    return {
                        "ok": False,
                        "type":
                            "MOVE_POSE_FAILED",
                        "reason":
                            "STOPPED",
                        "action_state":
                            action_state,
                        "tracking_position_error_norm_mm":
                            tracking_mm,
                    }

                if action_state != 3:
                    return {
                        "ok": False,
                        "type":
                            "MOVE_POSE_FAILED",
                        "reason":
                            "ACTION_NOT_SUCCEEDED",
                        "action_state":
                            action_state,
                        "tracking_position_error_norm_mm":
                            tracking_mm,
                    }

                if (
                    tracking_mm
                    > LEGACY_TRACKING_MAX_MM
                ):
                    return {
                        "ok": False,
                        "type":
                            "MOVE_POSE_FAILED",
                        "reason":
                            "TRACKING_ERROR",
                        "action_state":
                            action_state,
                        "tracking_position_error_norm_mm":
                            tracking_mm,
                    }

                print(
                    "[LEGACY MOVE COMMIT] "
                    f"generation={generation} "
                    f"tracking_mm={tracking_mm:.4f}",
                    flush=True,
                )

                return {
                    "ok": True,
                    "type":
                        "MOVE_POSE_ACK",
                    "action_state":
                        3,
                    "tracking_position_error_norm_mm":
                        tracking_mm,
                    "requested_position_m":
                        target_pos.tolist(),
                    "pose_before":
                        _pose_dict(
                            before_pose
                        ),
                    "pose_after":
                        _pose_dict(
                            after_pose
                        ),
                }

            finally:
                with self.lock:
                    self.legacy_active = False
                    self.mode = "IDLE"

    def stop(
        self,
        reason,
    ):
        reason = str(reason)

        with self.stop_gate:
            with self.lock:
                dynamic_was_active = (
                    self.dynamic_active
                )

                legacy_was_active = (
                    self.legacy_active
                )

                generation = (
                    self.generation
                )

                self.stop_requested = True
                self.last_stop = reason

                self.dynamic_active = False

                if dynamic_was_active:
                    self.mode = "STOPPING"

                elif not legacy_was_active:
                    self.mode = "IDLE"

                elapsed = (
                    self._elapsed()
                )

            if not (
                dynamic_was_active
                or
                legacy_was_active
            ):
                return False, generation

            if dynamic_was_active:
                try:
                    terminate = (
                        ShouldTerminateSensorMessage(
                            timestamp=float(
                                elapsed
                            ),
                            should_terminate=True,
                        )
                    )

                    self.pub.publish(
                        make_sensor_group_msg(
                            termination_handler_sensor_msg=(
                                sensor_proto2ros_msg(
                                    terminate,
                                    SensorDataMessageType
                                    .SHOULD_TERMINATE,
                                )
                            )
                        )
                    )

                except Exception as exc:
                    with self.lock:
                        self.last_error = (
                            "terminate publish: "
                            + repr(exc)
                        )

            try:
                self.fa.stop_skill()

            finally:
                with self.lock:
                    if dynamic_was_active:
                        self.mode = "IDLE"

                    self.safety_lock = False
                    self.pending_target = None
                    self.pending_seq = None

            print(
                "[STOP] "
                f"generation={generation} "
                f"dynamic={dynamic_was_active} "
                f"legacy={legacy_was_active} "
                f"reason={reason}",
                flush=True,
            )

            return True, generation

    def close(self):
        self.shutdown.set()

        try:
            self.stop(
                "SERVER_SHUTDOWN"
            )
        except Exception:
            traceback.print_exc()

        self.publisher_thread.join(
            timeout=1.0
        )

        self.feedback_thread.join(
            timeout=1.0
        )


def main():
    servo = (
        FrankaDynamicServoV2()
    )

    server = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    )

    server.setsockopt(
        socket.SOL_SOCKET,
        socket.SO_REUSEADDR,
        1,
    )

    server.bind(
        (
            HOST,
            PORT,
        )
    )

    server.listen(32)

    print("=" * 118)
    print(
        "FRANKA DYNAMIC SERVO V2 — "
        "ACTIVE + PENDING-LATEST"
    )
    print(
        f"listen={HOST}:{PORT} "
        f"publisher={PUBLISH_HZ:.1f}Hz "
        f"feedback={FEEDBACK_HZ:.1f}Hz"
    )
    print(
        "model semantics: active target is NOT preempted; "
        "pending depth=1 latest-wins"
    )
    print(
        "safety semantics: SAFETY_OVERRIDE CAN preempt active target"
    )
    print(
        "no model target -> continue publishing last active target"
    )
    print(
        "legacy MOVE_POSE retained only for HOME->P70 arrival"
    )
    print(
        "commands: "
        "PING GET_POSE STATUS MOVE_POSE "
        "START_SERVO SET_TARGET HEARTBEAT "
        "SAFETY_OVERRIDE CLEAR_SAFETY_LOCK STOP"
    )
    print("=" * 118)

    def client_loop(conn):
        with conn:
            f = conn.makefile(
                "rb"
            )

            while True:
                line = f.readline()

                if not line:
                    return

                command_id = None

                try:
                    request = json.loads(
                        line.decode(
                            "utf-8"
                        )
                    )

                    command_id = (
                        request.get(
                            "command_id"
                        )
                    )

                    command_type = str(
                        request.get(
                            "type",
                            "",
                        )
                    )

                    if command_type == "PING":
                        response = {
                            "ok": True,
                            "type": "PONG",
                        }

                    elif command_type == "GET_POSE":
                        response = {
                            "ok": True,
                            "type": "POSE",
                            "pose": _pose_dict(
                                servo.fa.get_pose()
                            ),
                        }

                    elif command_type == "STATUS":
                        response = {
                            "ok": True,
                            "type":
                                "SERVO_STATUS",
                            "status":
                                servo.status(),
                        }

                    elif command_type == "MOVE_POSE":
                        result = (
                            servo.legacy_move_pose(
                                request[
                                    "position_m"
                                ],
                                request[
                                    "rotation_matrix"
                                ],
                            )
                        )

                        response = dict(
                            result
                        )

                    elif command_type == "START_SERVO":
                        generation, pose = (
                            servo.start_servo()
                        )

                        # Freeze orientation from the exact start pose.
                        with servo.lock:
                            servo._hold_quat = np.asarray(
                                pose.quaternion,
                                dtype=np.float64,
                            ).reshape(4).copy()

                        response = {
                            "ok": True,
                            "type":
                                "SERVO_STARTED",
                            "generation":
                                generation,
                            "pose":
                                _pose_dict(
                                    pose
                                ),
                        }

                    elif command_type == "SET_TARGET":
                        result = (
                            servo.set_model_target(
                                request[
                                    "position_m"
                                ],
                                request[
                                    "client_seq"
                                ],
                                rotation=request.get("rotation"),
                            )
                        )

                        response = {
                            "ok": True,
                            "type":
                                "TARGET_ACCEPTED",
                            **result,
                        }

                    elif command_type == "HEARTBEAT":
                        generation = (
                            servo.heartbeat()
                        )

                        response = {
                            "ok": True,
                            "type":
                                "HEARTBEAT_ACK",
                            "generation":
                                generation,
                        }

                    elif command_type == "SAFETY_OVERRIDE":
                        result = (
                            servo.safety_override(
                                request[
                                    "position_m"
                                ],
                                request[
                                    "safety_seq"
                                ],
                            )
                        )

                        response = {
                            "ok": True,
                            "type":
                                "SAFETY_OVERRIDE_ACK",
                            **result,
                        }

                    elif command_type == "CLEAR_SAFETY_LOCK":
                        result = (
                            servo.clear_safety_lock()
                        )

                        response = {
                            "ok": True,
                            "type":
                                "SAFETY_LOCK_CLEARED",
                            **result,
                        }

                    elif command_type == "STOP":
                        active, generation = (
                            servo.stop(
                                request.get(
                                    "reason",
                                    "REMOTE_STOP",
                                )
                            )
                        )

                        response = {
                            "ok": True,
                            "type":
                                "STOP_ACK",
                            "motion_was_active":
                                active,
                            "generation":
                                generation,
                        }

                    else:
                        raise ValueError(
                            "unknown command type: "
                            f"{command_type!r}"
                        )

                    response[
                        "command_id"
                    ] = command_id

                    response[
                        "server_time"
                    ] = time.time()

                except Exception as exc:
                    response = {
                        "ok": False,
                        "command_id":
                            command_id,
                        "type":
                            "ERROR",
                        "error":
                            repr(exc),
                        "server_time":
                            time.time(),
                    }

                try:
                    _send_json(
                        conn,
                        response,
                    )

                except Exception:
                    return

    try:
        while True:
            conn, _addr = (
                server.accept()
            )

            threading.Thread(
                target=client_loop,
                args=(conn,),
                daemon=True,
            ).start()

    except KeyboardInterrupt:
        print(
            "\nCtrl+C -> STOP",
            flush=True,
        )

    finally:
        try:
            server.close()
        except Exception:
            pass

        servo.close()

        print(
            "SERVER STOPPED",
            flush=True,
        )


if __name__ == "__main__":
    main()
