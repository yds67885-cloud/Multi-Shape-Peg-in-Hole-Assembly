import os
import numpy as np,time,json,socket,threading,sys
from pathlib import Path
from frankapy import FrankaArm
from franka_trial_inputs import TrialInputs
from franka_fbta_observe import wrench_control_frames
from franka_velocity_search import VelocitySearch,VelocitySkillEnded
zero = np.asarray([float(v) for v in sys.argv[5:11]], dtype=float)
if zero.shape != (6,) or not np.isfinite(zero).all():
    raise RuntimeError('Reviewed airborne force zero is required')
expected = np.array([float(v) for v in sys.argv[1:4]])
lift_mm = float(sys.argv[4]) if len(sys.argv) > 4 else 10.
if not 0. < lift_mm <= 25.:
    raise ValueError('Recovery lift outside approved range')
R0=np.diag([1.,-1.,-1.])
with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    listener.bind((os.environ["PEG_ROBOT_HOST"],5006));listener.listen(1);listener.settimeout(20)
    print("Waiting for SRI",flush=True)
    connection,_=listener.accept()
connection.settimeout(4)
inputs=TrialInputs()
threading.Thread(target=inputs._read,args=("force",connection),daemon=True).start()
arm=FrankaArm(with_gripper=False)
start=arm.get_pose()
if np.linalg.norm(start.translation-expected)>.002 or not arm.is_skill_done():
    raise RuntimeError("Hard-stop recovery pose changed")
if -start.rotation[2,2] < .99:
    raise RuntimeError("Tool not near vertical")
deadline=time.monotonic()+8
while True:
    try:
        inputs.raw_force()
        break
    except RuntimeError:
        if time.monotonic()>=deadline: raise
        time.sleep(.02)
cursor=time.monotonic()-.2
def check():
    global cursor
    raw=inputs.raw_force(); pose=arm.get_pose()
    frames=inputs.force_since(cursor)
    if frames: cursor=frames[-1][0]
    for t,val in frames:
        force,_=wrench_control_frames(10*(np.asarray(val)-zero),pose.rotation,R0)
        if max(map(abs,force[:3]))>=5:
            raise RuntimeError(f"5 N recovery hold: {force[:3]}")
    force,_=wrench_control_frames(10*(raw-zero),pose.rotation,R0)
    if max(map(abs,force[:3]))>=5:
        raise RuntimeError(f"5 N recovery hold: {force[:3]}")
    return np.asarray(force)
print("Initial compensated base wrench",check().tolist(),flush=True)
v=VelocitySearch(arm,watchdog_s=.15)
try:
    v.start()
    target=start.translation[2]+lift_mm/1000.
    deadline=time.monotonic()+40
    stable=None
    while time.monotonic()<deadline:
        force=check()
        p=arm.get_pose()
        error=target-p.translation[2]
        if np.linalg.norm(p.translation[:2]-start.translation[:2])>.0015:
            raise RuntimeError("Unexpected sideways drift during upward recovery")
        if error<=.00015:
            v.send(np.zeros(6))
            if stable is None: stable=time.monotonic()
            elif time.monotonic()-stable>=.35:
                print("LIFTED",*(p.translation*1000),"wrench",force.tolist(),flush=True)
                break
        else:
            stable=None
            v.send(np.array([0.,0.,min(.001, max(.0002,error*3)),0.,0.,0.]))
        time.sleep(.01)
    else: raise RuntimeError("Upward recovery did not reach target")
finally:
    if v.active:
        try:v.send(np.zeros(6))
        except VelocitySkillEnded:pass
    v.stop()
