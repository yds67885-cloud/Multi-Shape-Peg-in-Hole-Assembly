"""Offline checks for concurrent axial pressure and FB-TA angular tracking."""
import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

here = Path(__file__).parent
sys.path.insert(0,str(here))
from franka_fbta_observe import fbta_axial_pressure_velocity as regulate

z, floor, ceiling = .028, .0274, .0286
assert regulate(-4., 4., 0., z, floor, ceiling) == (0., 1.)
assert regulate(-3.2, 3.2, 0., z, floor, ceiling)[0] < 0.
vz, scale = regulate(-4.6, 4.6, 0., z, floor, ceiling)
assert 0. < vz <= .0008 and 0. < scale < 1.
assert regulate(-4.8, 4.8, 0., z, floor, ceiling)[1] == 0.
assert regulate(-3., 3., 0., floor, floor, ceiling)[0] == 0.
assert regulate(-4.9, 4.9, 0., ceiling, floor, ceiling)[0] == 0.
assert regulate(-3., 3., 3., z, floor, ceiling) == (0., 0.)
assert regulate(-3.9, 4.6, 0., z, floor, ceiling)[0] > 0.
print("4 N reference, feedback signs, angular scaling, axial bounds: PASS")

# Use the actual runtime method without importing any hardware modules.
tree=ast.parse((here/'franka_trial_runtime_frame_force.py').read_text(encoding='utf8'))
method=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=="_move_with_velocity")
class Clock:
    def __init__(self):self.t=0.
    def monotonic(self):return self.t
    def sleep(self, dt):self.t+=dt
clock=Clock()
env={"np":np,"math":math,"time":clock,
     "FBTA_PRESSURE_FINE_TRAVEL_M":.00065,
     "INSERTION_LATERAL_FORCE_N":3.,
     "fbta_axial_pressure_velocity":regulate}
exec(compile(ast.Module(body=[method],type_ignores=[]),"velocity_motion","exec"),env)

class Mock:
    _move_with_velocity=env["_move_with_velocity"]
    def __init__(self,pressure,lateral=0.,event="continue"):
        self.fbta_motion_mode="concurrent_axial"
        self.servo=SimpleNamespace(dynamic_active=False)
        self.velocity_search=SimpleNamespace(start=lambda:None,send=lambda v:None)
        self.current=np.eye(4)
        self.current[:3,:3]=np.diag([1.,-1.,-1.])
        self.current[:3,3]=[.59,.048,z]
        self.goal=self.current.copy()
        self.goal[:3,:3]=Rotation.from_euler("x",.2,degrees=True).as_matrix()@self.current[:3,:3]
        self.touch_reference=self.current.copy()
        self.touch_reference[2,3]=.034
        self.insertion_depth_mm=13.68
        self.pressure,self.lateral,self.event=pressure,lateral,event
        self.fbta_attempt_ticks=[]
        self.fbta_pressure_samples=[]
        self.commands=[]
    def pose(self):return self.current.copy()
    def _force_state(self,pose=None,*,defer_sctc=False):
        assert not defer_sctc
        sensor=np.array([self.lateral,0.,-self.pressure,0.,0.,0.])
        base=np.array([self.lateral,0.,self.pressure,0.,0.,0.])
        return self.event,sensor,base
    def _send_tracking_velocity(self,linear,angular):
        self.commands.append((linear.copy(),angular.copy()))
        self.current[:3,:3]=self.goal[:3,:3]
        self.current[2,3]+=.0003
    def _release_search_load(self,base):
        raise RuntimeError("mock SCTC release")

for pressure,sign in [(3.2,-1),(4.6,1)]:
    clock.t=0.
    m=Mock(pressure)
    actual,_=m._move_with_velocity(m.goal,rotate=True,insertion_tilt=True,angle_tolerance_deg=.025)
    assert len(m.commands)==1
    linear,angular=m.commands[0]
    assert np.sign(linear[2])==sign and np.linalg.norm(angular)>0.
    assert abs(actual[2,3]-m.goal[2,3])>.00012  # no restoration of old XYZ
for pressure,lateral,event in [(4.,3.1,"continue"),(10.,0.,"stop_hard_force"),(5.2,0.,"sctc_release")]:
    clock.t=0.
    m=Mock(pressure,lateral,event)
    try:
        _,reason=m._move_with_velocity(m.goal,rotate=True,insertion_tilt=True,angle_tolerance_deg=.025)
        assert reason=="insertion_force_changed"
    except RuntimeError as exc:
        assert event=="stop_hard_force" and "stop_hard_force" in str(exc) or event=="sctc_release" and "SCTC" in str(exc)
    assert not m.commands
print("Simultaneous pressure/angle commands; arrival independent of XYZ; existing 3/5/10 N gates: PASS")
