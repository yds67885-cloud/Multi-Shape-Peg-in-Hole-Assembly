"""Motion-free helpers for validating the legacy FB-TA adapter."""

import math
import time


AXES = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
ANGLE_STEPS = (
    (-0.1, 0.0), (0.0, -0.1), (0.1, 0.0), (0.0, 0.1),
    (-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1),
)


def angle_step(suggestion, depth_mm, *, step_deg=.2):
    """Translate a legacy action number while handling its terminal sentinel."""
    if suggestion == 0:
        return None
    if not 1 <= suggestion <= len(ANGLE_STEPS):
        raise ValueError("Invalid FB-TA action")
    if step_deg not in (.2,.3):
        raise ValueError("Expected reviewed FB-TA step of 0.2 or 0.3 deg")
    factor = step_deg / .1
    a, b = ANGLE_STEPS[suggestion - 1]
    return a * factor, b * factor


def fbta_absolute_tilt_deg(rotation_base_from_ee):
    """Absolute base-frame Rx/Ry tilt from the vertical peg axis, ignoring Rz.

    For R = Ry(beta) Rx(alpha) R_vertical Rz(yaw), returns alpha, beta.
    """
    import numpy as np
    orientation = np.asarray(rotation_base_from_ee, dtype=float)
    if orientation.shape != (3, 3) or not np.isfinite(orientation).all():
        raise ValueError("Invalid measured orientation")
    ux, uy, uz = -orientation[:, 2]
    if not .99 <= math.sqrt(ux*ux + uy*uy + uz*uz) <= 1.01:
        raise ValueError("Invalid measured peg axis")
    return (math.degrees(math.atan2(-uy, math.hypot(ux, uz))),
            math.degrees(math.atan2(ux, uz)))


def fbta_axis_limit_exceeded(rotation_base_from_ee, limit_deg=6.):
    rx, ry = fbta_absolute_tilt_deg(rotation_base_from_ee)
    return max(abs(rx), abs(ry)) > limit_deg + 1e-9


def surface_contact_velocity(sensor_fz, lateral_peak_n, z_m, floor_z_m, ceiling_z_m):
    """Low-pressure face following; (world Z velocity, lateral speed scale).

    The independent 5/10 N guard runs before this shaping function.
    Positive Z relieves compressive contact. If axial contact is lost,
    stop XY and prioritize the existing depth-bounded descent.
    """
    pressure = -float(sensor_fz)
    if not all(map(math.isfinite,(pressure,lateral_peak_n,z_m,floor_z_m,ceiling_z_m))):
        raise ValueError("Invalid search contact state")
    if pressure < 1.:
        scale = 0.
        vz = -.0005
    else:
        scale = max(0.,min(1.,(4.-pressure)/1.5))
        # Small deadband reduces axial chatter around the 2 N target.
        error = pressure - 2.
        if abs(error) <= .35:
            vz = 0.
        else:
            vz = max(-.00035,min(.0004,.00035*(error-math.copysign(.35,error))))
    if vz < 0.:
        if lateral_peak_n >= 2.:
            vz = 0.
        else:
            vz = max(vz,-max(0.,z_m-floor_z_m)*4.)
    else:
        vz = min(vz,max(0.,ceiling_z_m-z_m)*4.)
    return vz,scale


def near_low_pressure_velocity(sensor_fz,lateral_peak_n,z_m,floor_z_m,ceiling_z_m):
    """Near-mouth force-aware tracking: maintain 1.4 N, pause XY above 3 N."""
    pressure=-float(sensor_fz)
    if pressure<1.:
        return surface_contact_velocity(sensor_fz,lateral_peak_n,z_m,floor_z_m,ceiling_z_m)
    scale=max(0.,min(1.,(3.-pressure)/1.3))
    err=pressure-1.4
    vz=0. if abs(err)<=.2 else max(-.0002,min(.00055,.0005*(err-math.copysign(.2,err))))
    if vz<0.:
        vz=0. if lateral_peak_n>=2. else max(vz,-max(0.,z_m-floor_z_m)*4.)
    else:
        vz=min(vz,max(0.,ceiling_z_m-z_m)*4.)
    return vz,scale


def fbta_axial_pressure_velocity(sensor_fz, base_fz, lateral_peak_n,
                                 z_m, floor_z_m, ceiling_z_m):
    """Admittance during a FB-TA angular step, target compression 4 N.

    Returns world-Z velocity and an angular speed scale. The caller must
    apply its existing force/tilt safety checks BEFORE issuing either.
    The small Z correction is along the live peg axis in the runtime.
    """
    if not all(map(math.isfinite, (sensor_fz,base_fz,lateral_peak_n,z_m,
                                   floor_z_m,ceiling_z_m))):
        raise ValueError("Invalid FB-TA contact state")
    if floor_z_m > ceiling_z_m:
        raise ValueError("Invalid FB-TA axial travel bounds")
    # Compression is negative in the compensated sensor frame; positive
    # in the aligned world Z frame. Use the more conservative reading.
    pressure = max(-float(sensor_fz), float(base_fz))
    error = pressure - 4.0
    vz = (0. if abs(error) <= .15 else
          max(-.00025,min(.0008,.0010*(error-math.copysign(.15,error)))))
    if vz < 0.:
        vz = (0. if lateral_peak_n >= 3. else
              max(vz,-max(0.,z_m-floor_z_m)*4.))
    else:
        vz = min(vz,max(0.,ceiling_z_m-z_m)*4.)
    # Leave margin before the independent 5 N SCTC release. Slow angular
    # motion as compression rises while the axial servo unloads it.
    angular_scale = max(0.,min(1.,(4.8-pressure)/.6))
    if lateral_peak_n >= 3.:
        angular_scale = 0.
    return vz, angular_scale


class ForceStream:
    """Retain the most recent contiguous force frame for offline checks."""

    def __init__(self):
        self.sequence = None
        self.sample = None
        self.received = None

    def accept(self, record, now=None):
        seq = record["seq"]
        values = tuple(float(record[axis]) for axis in AXES)
        if not isinstance(seq, int) or not 0 <= seq < 65536 or not all(map(math.isfinite, values)):
            self.disconnect()
            raise ValueError("Invalid SRI frame")
        if self.sequence is not None and (seq - self.sequence) % 65536 != 1:
            self.disconnect()
            raise ValueError("SRI sequence discontinuity")
        self.sequence = seq
        self.sample = values
        self.received = time.monotonic() if now is None else now

    def latest(self, max_age_s, now=None):
        now = time.monotonic() if now is None else now
        if self.received is None or now - self.received >= max_age_s:
            return None
        return self.sample

    def disconnect(self):
        self.sequence = self.sample = self.received = None


def trial_force_event(force_base, *, sensor_fz_n, seeking_surface, contact_fz_n, release_n):
    """Classify a compensated sample supplied in the verified base frame."""
    if force_base is None:
        return "stop_stale_force"
    fx, fy, fz = force_base[:3]
    if not all(map(math.isfinite, (fx, fy, fz, sensor_fz_n))):
        return "stop_invalid_force"
    peak = max(abs(fx), abs(fy), abs(fz))
    if peak >= 10.0:
        return "stop_hard_force"
    if peak > release_n:
        return "sctc_release"
    if seeking_surface and sensor_fz_n <= contact_fz_n:
        return "axis_touch_hole_face"
    return "continue"



def legacy_aligned_force_to_base(force_sensor):
    """Use the historical axis map at its verified, aligned tool attitude."""
    fx, fy, fz = force_sensor[:3]
    return fy, fx, -fz


def legacy_release_step_mm(force_base, release_n):
    """Return one historical SCTC step after the release event is selected."""
    return tuple(math.copysign(0.1, f) if abs(f) > release_n else 0.0
                 for f in force_base[:3])


def rotate_aligned_wrench(force_torque_sensor, rotation_base_from_ee,
                          rotation_base_from_ee_aligned):
    """Rotate the SRI wrench about the sensor origin using the aligned axis map."""
    import numpy as np

    sensor = np.asarray(force_torque_sensor, dtype=float).reshape(2, 3)
    current = np.asarray(rotation_base_from_ee, dtype=float).reshape(3, 3)
    aligned = np.asarray(rotation_base_from_ee_aligned, dtype=float).reshape(3, 3)
    axis_map = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    mapped = current @ aligned.T @ axis_map
    return tuple((sensor @ mapped.T).ravel())


def legacy_yaw_compensated_wrench(force_torque_sensor, rotation_base_from_ee,
                                 rotation_base_from_ee_aligned):
    """Piper F_refresh: compensate self-spin, not the peg's Rx/Ry tilt.

    Remove the swing from the measured orientation first. In the
    aligned Franka axis map, the direction of self-spin is conjugated
    by the proper sensor-to-base axis map. In particular, Mz and Fz
    are unchanged by this operation.
    """
    import numpy as np
    current=np.asarray(rotation_base_from_ee,dtype=float).reshape(3,3)
    aligned=np.asarray(rotation_base_from_ee_aligned,dtype=float).reshape(3,3)
    relative=current@aligned.T
    ux,uy,uz=relative[:,2]
    alpha=math.atan2(-uy,math.hypot(ux,uz))
    beta=math.atan2(ux,uz)
    ca,sa,cb,sb=math.cos(alpha),math.sin(alpha),math.cos(beta),math.sin(beta)
    rx=np.array([[1.,0.,0.],[0.,ca,-sa],[0.,sa,ca]])
    ry=np.array([[cb,0.,sb],[0.,1.,0.],[-sb,0.,cb]])
    spin=(ry@rx).T@relative
    theta=math.atan2(spin[1,0],spin[0,0])
    c,t=math.cos(theta),math.sin(theta)
    yaw=np.array([[c,-t,0.],[t,c,0.],[0.,0.,1.]])
    axis_map=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
    transform=axis_map.T@yaw@axis_map
    sensor=np.asarray(force_torque_sensor,dtype=float).reshape(2,3)
    return tuple((sensor@transform.T).ravel())


def wrench_control_frames(compensated_sensor, rotation_base_from_ee,
                          rotation_base_from_ee_aligned):
    """Full measured base wrench for safety; original yaw-only FB-TA wrench."""
    base = rotate_aligned_wrench(
        compensated_sensor, rotation_base_from_ee, rotation_base_from_ee_aligned)
    fbta = legacy_yaw_compensated_wrench(
        compensated_sensor, rotation_base_from_ee, rotation_base_from_ee_aligned)
    return base, fbta
