"""Concurrent input streams for the first-trial controller."""

import json
import socket
import threading
import time

import numpy as np

from franka_fbta_observe import ForceStream


class TrialInputs:
    def __init__(self):
        self.lock = threading.Lock()
        self.force = ForceStream()
        self.observation = None
        self.generation = 0
        self.errors = {}
        self.sample_window = []
        self.threads = []

    def start(self, force_connection, vision_connection, *, on_force_frame=None):
        for name, connection in (("force", force_connection), ("vision", vision_connection)):
            callback = on_force_frame if name == "force" else None
            worker = threading.Thread(target=self._read, args=(name, connection, callback), daemon=True)
            self.threads.append(worker)
            worker.start()

    def _read(self, name, connection, on_force_frame=None):
        try:
            with connection, connection.makefile("rb") as lines:
                for line in lines:
                    packet = json.loads(line)
                    now = time.monotonic()
                    with self.lock:
                        if name == "force":
                            self.force.accept(packet, now)
                            sample = self.force.sample
                            self.sample_window.append((now, sample))
                            del self.sample_window[:-600]
                        else:
                            self.generation += 1
                            self.observation = (now, self.generation, packet)
                    if on_force_frame is not None:
                        on_force_frame(now, packet["seq"], sample)
            error = "socket closed"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        with self.lock:
            self.errors[name] = error
            if name == "force":
                self.force.disconnect()

    def raw_force(self, max_age=.15):
        with self.lock:
            values = self.force.latest(max_age)
            if values is None:
                raise RuntimeError(f"SRI unavailable: {self.errors.get('force', 'sample stale')}")
            return np.asarray(values)

    def force_since(self, stamp):
        with self.lock:
            return [(t, v) for t, v in self.sample_window if t > stamp]

    def zero_since(self, started):
        with self.lock:
            values = [v for stamp, v in self.sample_window if stamp >= started]
        if len(values) < 300:
            raise RuntimeError("Fewer than 300 fresh zero samples")
        values = np.asarray(values)
        if np.max(np.ptp(values[:, :3], axis=0)) >= .05:
            raise RuntimeError("Zero sample window unstable")
        return np.median(values, axis=0)

    def latest_observation(self):
        """Read the latest packet without waiting on the camera thread."""
        with self.lock:
            return self.observation

    def observe_after(self, settled_at, timeout=.75, *, service_motion=None):
        deadline = time.monotonic() + timeout
        first_burst = None
        while time.monotonic() < deadline:
            if service_motion is not None:
                service_motion()
            self.raw_force()
            with self.lock:
                frame = self.observation
                vision_error = self.errors.get("vision")
                if frame and frame[0] > settled_at and time.monotonic() - frame[0] < .4:
                    if frame[2].get("mask_frames", 1) == 1:
                        return frame[2]
                    # The first arriving burst can include images captured during motion.
                    if first_burst is None:
                        first_burst = frame[1]
                    elif frame[1] > first_burst:
                        return frame[2]
            if vision_error:
                raise RuntimeError(f"Kinect unavailable: {vision_error}")
            time.sleep(.01)
        raise RuntimeError("No fresh post-settle Kinect frame")
