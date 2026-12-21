"""Bounded Cartesian velocity commands for the search phase."""
import time

import numpy as np


VELOCITY_TASK_DURATION_S = 600.
VELOCITY_TASK_RENEWAL_MARGIN_S = 30.


class VelocitySkillEnded(RuntimeError):
    """Drive reports that the current velocity action is no longer active."""


class VelocitySearch:
    def __init__(self, arm, *, watchdog_s):
        import rospy
        from frankapy import FrankaConstants
        from franka_interface_msgs.msg import SensorDataGroup

        self.arm = arm
        self.publisher = rospy.Publisher(FrankaConstants.DEFAULT_SENSOR_PUBLISHER_TOPIC,
                                         SensorDataGroup, queue_size=1)
        self.active = False
        self.sequence = 0
        self.watchdog_s = watchdog_s
        self.insertion_profile = False

    def start(self):
        import rospy

        if self.active:
            return
        if self.watchdog_s is None or not 0 < self.watchdog_s <= .15:
            raise RuntimeError("Continuous velocity requires a verified robot-side command timeout")
        deadline = time.monotonic() + 2.
        while not self.publisher.get_num_connections() and time.monotonic() < deadline:
            time.sleep(.02)
        if not self.publisher.get_num_connections() or not self.arm.is_skill_done():
            raise RuntimeError("Cartesian velocity skill is not ready")
        # .045 rad/s^2 is the explicit insertion-only profile requested
        # from the paired pass-through backend. Search keeps its original
        # legacy profile; linear and velocity caps are unchanged.
        angular_acceleration = .045 if self.insertion_profile else .1
        self.arm.execute_cartesian_velocities([0.] * 6, [.03] * 3 + [angular_acceleration] * 3,
                                              duration=VELOCITY_TASK_DURATION_S, dynamic=True, buffer_time=.25,
                                              force_thresholds=[10, 10, 10, 3, 3, 3],
                                              block=False, ignore_errors=False)
        self.started = rospy.get_time()
        self.started_monotonic = time.monotonic()
        self.sequence = 0
        self.last_velocity = np.zeros(6)
        self.last_sent = time.monotonic()
        self.active = True
        print("Continuous Cartesian velocity started",
              "(FB-TA response profile)" if self.insertion_profile else "(search profile)", flush=True)

    def renewal_due(self):
        return (self.active and time.monotonic() - self.started_monotonic
                >= VELOCITY_TASK_DURATION_S - VELOCITY_TASK_RENEWAL_MARGIN_S)

    def send(self, velocity):
        import rospy
        from frankapy import SensorDataMessageType
        from frankapy.proto import CartesianVelocitySensorMessage
        from frankapy.proto_utils import make_sensor_group_msg, sensor_proto2ros_msg

        if not self.active:
            raise VelocitySkillEnded("Cartesian velocity skill ended")
        if self.arm.is_skill_done():
            # The ROS action may report ABORTED before the low-level velocity
            # skill confirms completion. Explicitly request termination, never
            # another motion, before clearing the active flag.
            from frankapy.proto import ShouldTerminateSensorMessage
            try:
                for _ in range(3):
                    packet = ShouldTerminateSensorMessage(timestamp=max(0., rospy.get_time() - self.started),
                                                          should_terminate=True)
                    self.publisher.publish(make_sensor_group_msg(termination_handler_sensor_msg=
                                           sensor_proto2ros_msg(packet, SensorDataMessageType.SHOULD_TERMINATE)))
                    time.sleep(.04)
            finally:
                self.active = False
            raise VelocitySkillEnded("Cartesian velocity skill ended")
        vector = np.asarray(velocity, dtype=float)
        if (vector.shape != (6,) or not np.isfinite(vector).all()
                or np.linalg.norm(vector[:3]) > .00201 or np.linalg.norm(vector[3:]) > .036):
            raise ValueError("Cartesian velocity exceeds search bounds")
        now = time.monotonic()
        if vector.any():
            elapsed = min(.02, now - self.last_sent)
            delta = vector - self.last_velocity
            angular_acceleration = .045 if self.insertion_profile else .015
            for axes, acceleration in ((slice(0, 3), .008), (slice(3, 6), angular_acceleration)):
                change = np.linalg.norm(delta[axes])
                delta[axes] *= min(1., acceleration * elapsed / max(change, 1e-12))
            vector = self.last_velocity + delta
        self.last_velocity = vector.copy()
        self.last_sent = now
        packet = CartesianVelocitySensorMessage(id=self.sequence, timestamp=rospy.get_time() - self.started,
                                                cartesian_velocities=vector.tolist())
        self.sequence += 1
        self.publisher.publish(make_sensor_group_msg(trajectory_generator_sensor_msg=
                               sensor_proto2ros_msg(packet, SensorDataMessageType.CARTESIAN_VELOCITY)))

    def stop(self):
        if not self.active:
            return
        import rospy
        from frankapy import SensorDataMessageType
        from frankapy.proto import ShouldTerminateSensorMessage
        from frankapy.proto_utils import make_sensor_group_msg, sensor_proto2ros_msg

        self.active = False
        try:
            packet = ShouldTerminateSensorMessage(timestamp=rospy.get_time() - self.started,
                                                  should_terminate=True)
            self.publisher.publish(make_sensor_group_msg(termination_handler_sensor_msg=
                                   sensor_proto2ros_msg(packet, SensorDataMessageType.SHOULD_TERMINATE)))
            deadline = time.monotonic() + 2.
            while not self.arm.is_skill_done() and time.monotonic() < deadline:
                time.sleep(.01)
            if not self.arm.is_skill_done():
                raise RuntimeError("Velocity skill did not confirm a stopped handoff")
        except BaseException:
            self.arm.stop_skill()
            raise
        print("Continuous Cartesian velocity stopped", flush=True)
