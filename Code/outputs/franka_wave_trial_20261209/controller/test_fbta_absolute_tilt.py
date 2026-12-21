"""Offline checks for independent absolute FB-TA tilt limits."""
import ast
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).parent
sys.path.insert(0,str(here))
from franka_fbta_observe import (fbta_absolute_tilt_deg,fbta_axis_limit_exceeded,
                                trial_force_event,wrench_control_frames)
Rvertical=np.diag([1.,-1.,-1.])
def make_pose(rx,ry,rz=0.):
    pose=np.eye(4)
    pose[:3,:3]=Rotation.from_euler("xy",[rx,ry],degrees=True).as_matrix() @ Rvertical @ Rotation.from_euler("z",rz,degrees=True).as_matrix()
    return pose
for yaw in (-45,0,45,180):
    for rx,ry,should_stop in [(0,0,False),(3,3,False),(-6,6,False),
        (5.9,5.9,False),(-5.9,-5.9,False),(6.001,0,True),(-6.001,0,True),
        (0,6.001,True),(0,-6.001,True),(5.,6.1,True)]:
        R=make_pose(rx,ry,yaw)[:3,:3]
        assert np.allclose(fbta_absolute_tilt_deg(R),(rx,ry),atol=1e-9)
        assert fbta_axis_limit_exceeded(R)==should_stop
print("40 signed-axis and yaw-independent boundary checks passed")

# Test the real runtime force feedback method with no robot, force receiver,
# or ROS imports. Verify the guard emits zero promptly and gives a stop event.
s=(here/"franka_trial_runtime_frame_force.py").read_text(encoding="utf-8")
tree=ast.parse(s)
methods=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)
         and n.name in ("_force_state","_confirm_dynamic_hard_peak")]
env=dict(np=np,time=time,json=json,trial_force_event=trial_force_event,
         wrench_control_frames=wrench_control_frames,fbta_absolute_tilt_deg=fbta_absolute_tilt_deg,
         fbta_axis_limit_exceeded=fbta_axis_limit_exceeded,FBTA_MAX_AXIS_TILT_DEG=6.)
exec(compile(ast.Module(body=methods,type_ignores=[]),"runtime_force_state","exec"),env)
class Mock:
    _force_state=env["_force_state"]
    _confirm_dynamic_hard_peak=env["_confirm_dynamic_hard_peak"]
    def __init__(self):
        self.zero=np.zeros(6)
        self.force_cursor=0.
        self.inputs=SimpleNamespace(force_since=lambda _:[])
        self.loop=SimpleNamespace(stage=SimpleNamespace(phase="inserting"),
             config={"surface_contact_axial_fz_N":-1.,"sctc_release_threshold_N":5.},
             aligned=Rvertical)
        self.servo=SimpleNamespace(dynamic_active=False)
        self.sent=[]
        self.velocity_search=SimpleNamespace(active=True,send=lambda v:self.sent.append(v))
        self.current=make_pose(5.99,-5.99,40.)
    def pose(self):return self.current
    def wrench(self):return np.zeros(6)
mock=Mock()
assert mock._force_state()[0]=="continue" and len(mock.sent)==0
mock.current=make_pose(5.,-6.01,-40.)
assert mock._force_state()[0]=="stop_fbta_tilt_limit"
assert len(mock.sent)==1 and np.all(mock.sent[0]==0)
mock.loop.stage.phase="search"
assert mock._force_state()[0]=="continue"
print("Runtime integration: axis limit stops active velocity; search unaffected")

prior=Path.cwd()
with tempfile.TemporaryDirectory() as directory:
    try:
        os.chdir(directory)
        mock=Mock()
        mock.current=make_pose(0.,0.)
        mock.wrench=lambda:np.array([0.,0.,-6.,0.,0.,0.])
        assert mock._force_state(defer_sctc=True)[0]=="continue"
        assert not mock.sent and not Path("force_events.jsonl").exists()
        assert mock._force_state()[0]=="sctc_release"
        mock.loop.config["frame_force_tracking"]=True
        mock.wrench=lambda:np.array([0.,0.,-11.,0.,0.,0.])
        stamp=time.monotonic()
        frames=[(stamp+(i-3)*.005,[0.,0.,-1.1,0.,0.,0.]) for i in range(3)]
        mock.inputs.force_since=lambda since:[item for item in frames if item[0]>since]
        assert mock._force_state(defer_sctc=True)[0]=="stop_hard_force"
        assert len(mock.sent)==1 and np.all(mock.sent[0]==0.)
    finally:
        os.chdir(prior)
print("Scoped SCTC deferral leaves the real three-frame hard-stop path active: PASS")
