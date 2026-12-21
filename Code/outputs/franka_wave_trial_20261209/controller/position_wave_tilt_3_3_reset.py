"""Position each wave-peg trial using the manually verified center hover."""
import json
import math
from pathlib import Path
import os
import socket
import sys
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation
from frankapy import FrankaArm
from franka_trial_inputs import TrialInputs

if Path("pause_tilt_batch_after_current").exists():
    print("Operator pause requested: no new positioning motion",flush=True)
    raise SystemExit(2)
trial = int(sys.argv[1])
retry = False
reviewed_relocated_lift = "--reviewed-relocated-airborne-lift" in sys.argv[5:]
reviewed_clearance_lift = "--reviewed-clearance-lift" in sys.argv[5:]
repeat_auto = "--repeat-auto" in sys.argv[5:]
from_calibration = "--from-calibration" in sys.argv[5:]
expected_start = np.asarray([float(v) for v in sys.argv[2:5]], dtype=float)
cfg = json.loads(Path("center.json").read_text())
center = np.asarray(cfg["xyz_m"], dtype=float)
if not 1 <= trial <= 8:
    raise ValueError("Trial index outside 1–8")
R_vertical = np.diag([1., -1., -1.])
R_initial_tilt = Rotation.from_euler("xy", [3., 3.], degrees=True).as_matrix() @ R_vertical
R = R_initial_tilt.copy()
initial_local_rz = 0.
if "--initial-local-rz-deg" in sys.argv[5:]:
    index = sys.argv.index("--initial-local-rz-deg")
    initial_local_rz = float(sys.argv[index + 1])
    if (trial != 7 or not repeat_auto or not 1. <= abs(initial_local_rz) <= 10.
            or "--reviewed-probe-pose-mm" in sys.argv[5:]):
        raise ValueError("Initial local Rz is for the point 7 verification, within 1 to 10 degrees")
    R = R @ Rotation.from_euler("z", initial_local_rz, degrees=True).as_matrix()
    print(f"Requested initial local Rz {initial_local_rz:+.3f} deg", flush=True)
probe_xy = None
if "--reviewed-probe-pose-mm" in sys.argv[5:]:
    index = sys.argv.index("--reviewed-probe-pose-mm")
    values = np.asarray([float(value) for value in sys.argv[index + 1:index + 6]])
    if trial != 4 or not repeat_auto or values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError("The dwell diagnostic requires the verified point 4 pose")
    probe_xy = values[:2] / 1000.
    probe_rotation = Rotation.from_euler("xyz", values[2:], degrees=True).as_matrix()
    if (np.linalg.norm(probe_xy - center[:2]) > .005
            or Rotation.from_matrix(R.T @ probe_rotation).magnitude() > math.radians(1.)):
        raise ValueError("Dwell pose is outside the reviewed near-hole alignment")
    R = probe_rotation
    print("Reviewed dwell XY/rotation", values.tolist(), flush=True)
else:
    print("Requested initial base Rx, Ry offset deg: +3, +3",flush=True)
with socket.socket() as receiver:
    receiver.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    receiver.bind((os.environ["PEG_ROBOT_HOST"], 5006))
    receiver.listen(1)
    receiver.settimeout(20)
    print("Waiting for SRI", flush=True)
    connection, _ = receiver.accept()
connection.settimeout(4)  # allow sensor configuration before first frame; raw_force still enforces 150 ms freshness
inputs = TrialInputs()
threading.Thread(target=inputs._read, args=("force", connection), daemon=True).start()
arm = FrankaArm(with_gripper=False)
current = arm.get_pose()
if not 1 <= trial <= 8 or expected_start.shape != (3,):
    raise RuntimeError("Reviewed manual-withdrawal positioning requires trial 1 through 8")
if not arm.is_skill_done() or np.linalg.norm(current.translation-expected_start)>.002:
    raise RuntimeError("Reviewed start changed")
near = np.linalg.norm(current.translation[:2]-center[:2]) <= .065
high = current.translation[2] >= .30
# The new fixture's operator-confirmed airborne pose is slightly below the
# normal 20 mm gate. A single explicit reviewed-start path may only lift
# vertically to the normal clearance before changing XY or orientation.
relocated_start = np.asarray(cfg.get("reviewed_airborne_start_m", []), dtype=float)
reviewed_lift_ok = (reviewed_relocated_lift and trial == 4 and near
                    and relocated_start.shape == (3,)
                    and np.linalg.norm(current.translation-relocated_start) <= .001
                    and .048 <= current.translation[2] < .054
                    and -current.rotation[2,2] > .99)
# Operator-confirmed, measured airborne start just below the normal gate.
# This path permits ONLY the existing monitored vertical lift to 67 mm,
# never lateral movement or rotation until clearance is verified.
reviewed_lift_ok = reviewed_lift_ok or (
    reviewed_clearance_lift and near and .052 <= current.translation[2] < .054
    and np.linalg.norm(current.translation-expected_start)<=.001
    and -current.rotation[2,2]>.99)
calibration_start = (from_calibration and trial==8 and
    np.linalg.norm(current.translation[:2]-[.48922086,.03282471])<.006 and
    .052<=current.translation[2]<=.150 and
    Rotation.from_matrix(current.rotation@R_vertical.T).magnitude()<math.radians(5.))
if not high and not calibration_start and (not near or (current.translation[2] < .054 and not reviewed_lift_ok)):
    raise RuntimeError("Require manual withdrawal to at least 20 mm above the measured surface")
if high and not near and not (np.linalg.norm(current.translation[:2]-[.307,.0])<.055 or
                              np.linalg.norm(current.translation[:2]-[.462,-.042])<.055):
    raise RuntimeError("High start is outside the reviewed home/approach corridor")
if -current.rotation[2,2]<.97 or Rotation.from_matrix(R.T@current.rotation).magnitude()>math.radians(60):
    raise RuntimeError("Manual withdrawn pose outside the reviewed near-vertical orientation")
# Wait for a live SRI stream before starting the stationary zero window.
deadline=time.monotonic()+8.
while True:
    try:
        inputs.raw_force()
        break
    except RuntimeError:
        if time.monotonic()>=deadline: raise
        time.sleep(.02)
started=time.monotonic()
deadline=started+8.
while len(inputs.force_since(started))<300:
    inputs.raw_force()
    if time.monotonic()>=deadline:
        raise RuntimeError("Fewer than 300 fresh zero samples in 8 seconds")
    time.sleep(.02)
zero=inputs.zero_since(started)
print("Positioning zero",zero.tolist(),flush=True)

def check_force():
    values=10*(inputs.raw_force()-zero)
    if np.abs(values[:3]).max()>=5 or abs(values[5])>=.2:
        raise RuntimeError(f"Positioning force reached limit: {values.tolist()}")

def settle(predicate,duration):
    deadline=time.monotonic()+duration+12
    stable=None
    try:
        while time.monotonic()<deadline:
            check_force()
            if predicate() and arm.is_skill_done():
                if stable is not None and time.monotonic()-stable>=.5:
                    return
                if stable is None: stable=time.monotonic()
            else: stable=None
            time.sleep(.01)
        raise RuntimeError("Positioning waypoint not reached")
    finally:
        if not arm.is_skill_done():
            arm.stop_skill()

def move(xyz,rotation):
    goal=arm.get_pose()
    goal.translation=np.array(xyz,dtype=float)
    goal.rotation=np.array(rotation,dtype=float)
    before=arm.get_pose()
    pos=np.linalg.norm(before.translation-goal.translation)
    ang=Rotation.from_matrix(before.rotation.T@goal.rotation).magnitude()
    duration=float(max(4.,pos/.008,math.degrees(ang)/4.))
    check_force()
    arm.goto_pose(goal,duration=duration,use_impedance=False,block=False,
                  ignore_errors=False,force_thresholds=[10,10,10,3,3,3])
    def reached():
        actual=arm.get_pose()
        return (np.linalg.norm(actual.translation-goal.translation)<=.002
                and Rotation.from_matrix(goal.rotation.T@actual.rotation).magnitude()<=math.radians(1))
    settle(reached,duration)
    print("Waypoint mm",*(arm.get_pose().translation*1000),flush=True)

# Restore the vertical initial orientation only when the peg is clear.
target=center.copy()
# Same landing XY; shorter verified airborne approach above Z=34 mm.
target[2]=.0495
target[:2]+=np.asarray(cfg["offsets_mm"][trial-1])/1000.
if probe_xy is not None:
    target[:2] = probe_xy
if calibration_start:
    # Escape the calibration corridor vertically while the SRI stream is live.
    # Verify the lifted pose before traversing toward the fixture.
    from franka_velocity_search import VelocitySearch
    before=arm.get_pose()
    goal=np.r_[before.translation[:2],max(.140,before.translation[2])]
    v=VelocitySearch(arm,watchdog_s=.15)
    try:
        v.start()
        end=time.monotonic()+max(35.,np.linalg.norm(goal-before.translation)/.0015+15.)
        stable=0
        while time.monotonic()<end:
            check_force()
            actual=arm.get_pose()
            if (np.linalg.norm(actual.translation[:2]-before.translation[:2])>.0015 or
                Rotation.from_matrix(actual.rotation@before.rotation.T).magnitude()>math.radians(.5)):
                raise RuntimeError("Calibration escape deviated from vertical lift")
            e=goal-actual.translation
            if np.linalg.norm(e)<.00025:
                v.send(np.zeros(6)); stable+=1
                if stable>=8: break
            else:
                stable=0
                v.send(np.r_[e*min(3.,.0015/np.linalg.norm(e)),np.zeros(3)])
            time.sleep(.01)
        else: raise RuntimeError("Calibration escape lift did not reach clearance")
    finally:
        if v.active:
            try: v.send(np.zeros(6))
            finally: v.stop()
    clearance=float(arm.get_pose().translation[2])
    if clearance<.139: raise RuntimeError("Calibration escape clearance not verified")
    print("Calibration pose raised to safe clearance",clearance*1000,flush=True)
    move(np.r_[arm.get_pose().translation[:2],clearance],R)
elif high and not near:
    move(current.translation,R)
    move(np.array([.461703,-.041683,.420218]),R)
    clearance=.420218
else:
    clearance=max(float(current.translation[2]),.067)
    if clearance-current.translation[2]>.001:
        move(np.r_[current.translation[:2],clearance],current.rotation)
    now=arm.get_pose()
    if reviewed_lift_ok and now.translation[2] < .065:
        raise RuntimeError("Reviewed start vertical lift has not reached safe clearance")
    if Rotation.from_matrix(now.rotation.T@R).magnitude()>math.radians(.2):
        move(np.r_[now.translation[:2],clearance],R)
move(np.r_[target[:2],clearance],R)
for z in ((.189,.140) if repeat_auto or trial in (7,8) else (.189,.140,.090,.055,target[2])):
    if arm.get_pose().translation[2]>z+.001:
        move(np.r_[target[:2],z],R)
if repeat_auto or trial in (7,8):
    # Repeated pose-generator reflex at the 90->55 mm segment.
    # Use the verified airborne velocity approach, still at the same XY.
    from franka_velocity_search import VelocitySearch
    from franka_fbta_observe import wrench_control_frames
    before = arm.get_pose()
    if (not .054 <= before.translation[2] <= .145
            or np.linalg.norm(before.translation[:2]-target[:2])>.004
            or Rotation.from_matrix(before.rotation@R.T).magnitude()>math.radians(1)):
        raise RuntimeError("Final velocity approach outside reviewed airborne corridor")
    t0=time.monotonic()
    while len(inputs.force_since(t0))<300:
        inputs.raw_force()
        if time.monotonic()-t0>8:
            raise RuntimeError("No stable airborne zero before final approach")
        time.sleep(.02)
    zero=inputs.zero_since(t0)
    cursor=time.monotonic()
    v=VelocitySearch(arm,watchdog_s=.15)
    try:
        v.start()
        deadline=time.monotonic()+max(45.,np.linalg.norm(target-before.translation)/.002+12.)
        stable=None
        while time.monotonic()<deadline:
            pose=arm.get_pose()
            raw=inputs.raw_force()
            frames=inputs.force_since(cursor)
            if frames:cursor=frames[-1][0]
            for sample in [raw]+[np.asarray(val) for _,val in frames]:
                force,_=wrench_control_frames(10*(sample-zero),pose.rotation,R_vertical)
                if np.max(np.abs(force[:3]))>=5 or force[2]>=1. or abs(force[5])>=.2:
                    raise RuntimeError(f"Unexpected load during final airborne approach: {force}")
            if (pose.translation[2]<target[2]-.0003
                    or Rotation.from_matrix(pose.rotation@before.rotation.T).magnitude()>math.radians(.5)):
                raise RuntimeError("Final velocity approach pose outside corridor")
            err=target-pose.translation
            if np.linalg.norm(err)<.0002:
                v.send(np.zeros(6))
                if stable is None:stable=time.monotonic()
                elif time.monotonic()-stable>.25:break
            else:
                stable=None
                v.send(np.r_[err*min(4.,.002/np.linalg.norm(err)),np.zeros(3)])
            time.sleep(.01)
        else:
            raise RuntimeError("Final airborne velocity approach did not reach hover")
    finally:
        if v.active:v.send(np.zeros(6))
        v.stop()
actual=arm.get_pose()
if np.linalg.norm(actual.translation-target)>.0025:
    raise RuntimeError("Trial hover did not reach reviewed target")
if False:
    Path("initial_j7.json").write_text(json.dumps(float(arm.get_joints()[6])))
offset = Rotation.from_matrix(actual.rotation @ R_vertical.T).as_euler("xyz", degrees=True)
if probe_xy is not None:
    if (np.linalg.norm(actual.translation[:2] - target[:2]) > .00025
            or Rotation.from_matrix(R.T @ actual.rotation).magnitude() > math.radians(.15)):
        raise RuntimeError("Measured dwell hover does not match the reviewed pose")
elif initial_local_rz:
    if Rotation.from_matrix(R.T @ actual.rotation).magnitude() > math.radians(.35):
        raise RuntimeError(f"Initial Rz verification pose not reached: {offset.tolist()}")
    measured_rz = Rotation.from_matrix(R_initial_tilt.T @ actual.rotation).as_rotvec(degrees=True)[2]
    print(f"MEASURED_INITIAL_LOCAL_RZ_DEG {measured_rz:+.3f}", flush=True)
elif np.max(np.abs(offset-np.array([3.,3.,0.]))) > .35:
    raise RuntimeError(f"Initial tilt not reached: {offset.tolist()}")
print("INITIAL_TILT_DEG",*offset,flush=True)
print("HOVER",*(actual.translation*1000),flush=True)
