"""Frame-driven force arbitration for offline validation before drive integration."""

import math
import threading
import time

import numpy as np


class ForceSupervisor:
    """Gate motion on fresh force and require a new vision target after relief."""

    def __init__(self, *, hard_frames, clear_frames, max_frame_gap_s):
        if hard_frames < 2 or clear_frames < 2 or max_frame_gap_s <= 0:
            raise ValueError("Expected consecutive-frame limits and a positive stream timeout")
        self.hard_frames = hard_frames
        self.clear_frames = clear_frames
        self.max_frame_gap_s = max_frame_gap_s
        self.last_frame = None
        self.last_sequence = None
        self.hard_count = 0
        self.clear_count = 0
        self.interrupted = False
        self.stopped = False
        self.vision_after = None

    def on_force(self, timestamp, force_xyz, *, sequence=None):
        if self.stopped:
            return "stop"
        if (not math.isfinite(timestamp) or len(force_xyz) != 3
                or not all(math.isfinite(value) for value in force_xyz)
                or (self.last_frame is not None and timestamp < self.last_frame)
                or (sequence is not None and (not 0 <= sequence < 65536 or (
                    self.last_sequence is not None and (sequence - self.last_sequence) % 65536 != 1
                )))):
            self.stopped = True
            return "stop_invalid_force"
        if self.check_stale(timestamp) == "stop_stale_force":
            return "stop_stale_force"
        self.last_frame = timestamp
        self.last_sequence = sequence
        force = max(map(abs, force_xyz))
        if force >= 10:
            self.hard_count += 1
            self.clear_count = 0
            self.interrupted = True
            if self.hard_count >= self.hard_frames:
                self.stopped = True
                return "stop_persistent_force"
            return "hold_over_limit"

        self.hard_count = 0
        if force > 5:
            self.clear_count = 0
            self.interrupted = True
            return "sctc_release"
        if self.interrupted:
            self.clear_count += 1
            if self.clear_count == self.clear_frames:
                self.interrupted = False
                self.vision_after = timestamp
                return "await_fresh_vision"
            return "hold_until_clear"
        return "continue"

    def check_stale(self, now):
        if self.last_frame is not None and now - self.last_frame >= self.max_frame_gap_s:
            self.stopped = True
            return "stop_stale_force"
        return None

    def allows_vision_motion(self, observation_timestamp, now):
        return (self.last_frame is not None and self.check_stale(now) is None
                and not self.stopped and not self.interrupted
                and (self.vision_after is None or observation_timestamp > self.vision_after))


class TrackingForceGate:
    """Publish tracking velocity from the force receiver during a search window."""

    def __init__(self, send, map_force):
        self.send = send
        self.map_force = map_force
        self.supervisor = ForceSupervisor(hard_frames=3, clear_frames=3, max_frame_gap_s=.15)
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.enabled = True
        self.command = np.zeros(6)
        self.command_phase = None
        self.command_until = 0.
        self.status = None
        self.force = None
        self.last_frame = None
        self.transitions = []
        self.error = None

    def on_frame(self, stamp, sequence, sample):
        with self.lock:
            if not self.enabled:
                return
            try:
                self.last_frame = stamp
                self.force = self.map_force(sample)
                decision = self.supervisor.on_force(stamp, self.force, sequence=sequence)
                old_status = self.status
                if decision != "continue":
                    self.status = decision
                now = time.monotonic()
                self.send(self.command if self.status is None and now < self.command_until else np.zeros(6))
                if self.status != old_status:
                    self.transitions.append((self.status, self.force, 1000. * (time.monotonic() - stamp)))
                    self.wake.set()
            except Exception as exc:
                self.error = exc
                self.enabled = False
                self.wake.set()

    def set_command(self, command, *, phase=None):
        with self.lock:
            if self.status is None and self.error is None and self.enabled:
                if phase is not None and phase != self.command_phase:
                    # Clear the prior velocity ramp before switching between
                    # independent local XY and Z segments.
                    self.send(np.zeros(6))
                    self.command_phase=phase
                self.command = command.copy()
                self.command_until = time.monotonic() + .03

    def snapshot(self):
        with self.lock:
            if self.error is not None:
                raise self.error
            return self.status, self.force

    def close(self):
        deadline = time.monotonic() + self.supervisor.max_frame_gap_s
        while True:
            with self.lock:
                self.command_until = 0.
                if self.error is not None:
                    raise self.error
                self.send(np.zeros(6))
                remaining = deadline - time.monotonic()
                if self.status not in ("hold_over_limit", "hold_until_clear") or remaining <= 0:
                    self.enabled = False
                    return self.status, self.force, self.last_frame
                self.wake.clear()
            self.wake.wait(remaining)
