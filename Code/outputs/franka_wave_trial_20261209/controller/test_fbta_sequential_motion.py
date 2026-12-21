"""Check original sequential FB-TA hardware adapter offline."""
import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).parent
sys.path.insert(0,str(here))
from franka_fbta_motion import FbtaMotion,peg_axis_error_rad
from franka_trial_targets import fbta_tilt_target

r0=np.diag([1.,-1.,-1.]);start=np.eye(4);start[:3,:3]=r0
goal=fbta_tilt_target(start,7,-6.87,step_deg=.3)
step=FbtaMotion.create(7,-6.87,0.,-.3368,start,goal,tilt_only=True)
actual=goal.copy(); actual[:3,:3]=goal[:3,:3]@Rotation.from_euler("z",.2,degrees=True).as_matrix()
assert step.angle_error_deg(actual)<1e-6
assert abs(step.full_orientation_error_deg(actual)-.2)<1e-8
assert np.linalg.norm(peg_axis_error_rad(goal[:3,:3],start[:3,:3]))>math.radians(.4)
# Reproduce the formerly rejected attempt: near-perfect Rx/Ry, small yaw drift.
measured=start.copy()
measured[:3,:3]=Rotation.from_rotvec(np.deg2rad([.29924,.30748,.03376])).as_matrix()@r0
assert step.angle_error_deg(measured)<.025 and step.full_orientation_error_deg(measured)>.025
print("Tilt-only arrival accepts valid Rx/Ry despite small twist; diagnostic full error retained: PASS")

tree=ast.parse((here/'franka_trial_runtime_frame_force.py').read_text(encoding="utf8"))
fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_move_with_velocity")
class Clock:
    def __init__(self):self.t=0.
    def monotonic(self):return self.t
    def sleep(self,d):self.t+=d
clock=Clock()
env={"np":np,"math":math,"time":clock,"peg_axis_error_rad":peg_axis_error_rad,
     "FBTA_SINGLE_ROTATION_S":1.5,
     "INSERTION_LATERAL_FORCE_N":3.}
exec(compile(ast.Module(body=[fn],type_ignores=[]),"seq_motion","exec"),env)
class Mock:
    _move_with_velocity=env["_move_with_velocity"]
    def __init__(self,event="continue",lateral=3.3):
        self.fbta_motion_mode="sequential"
        self.servo=SimpleNamespace(dynamic_active=False)
        self.trace=[]
        self.velocity_search=SimpleNamespace(start=lambda:None,send=self.send)
        self.current=start.copy();self.current[:3,3]=[.59,.046,.027]
        self.goal=goal.copy();self.goal[:3,3]=self.current[:3,3]
        self.event=event;self.lateral=lateral
        self.fbta_attempt_ticks=[];self.fbta_pressure_samples=[]
        self.commands=[]
    def pose(self):return self.current.copy()
    def send(self,v):self.trace.append(("packet",np.asarray(v).copy()))
    def _force_state(self,pose=None,*,defer_sctc=False):
        s=np.array([self.lateral,0.,-4.,0.,0.,0.])
        event="continue" if defer_sctc and self.event=="sctc_release" else self.event
        return event,s,s
    def _send_tracking_velocity(self,linear,angular):
        self.commands.append((linear.copy(),angular.copy()))
        self.current=actual.copy()
        self.current[:3,3]=self.goal[:3,3]+np.array([0.,0.,-.0003])
    def _release_search_load(self,base):
        self.trace.append(("SCTC",None))
        raise RuntimeError("mock SCTC")

# A transient 3.3 N lateral force during a supervised angular step must
# not invoke the normal lateral relief phase. No XYZ velocity or Rz.
for event in ("continue","sctc_release"):
    m=Mock(event)
    readback,reason=m._move_with_velocity(m.goal,rotate=True,insertion_tilt=True,angle_tolerance_deg=.025)
    assert reason=="single_rotation_target_reached" and len(m.commands)==1
    xyz,omega=m.commands[0]
    assert np.all(xyz==0.) and omega[2]==0. and np.linalg.norm(omega[:2])>0.
    assert np.linalg.norm(peg_axis_error_rad(goal[:3,:3],readback[:3,:3]))<1e-7
    assert not any(t[0]=="SCTC" for t in m.trace)
for event in ("stop_hard_force","stop_fbta_tilt_limit"):
    clock.t=0.
    m=Mock(event)
    try:m._move_with_velocity(m.goal,rotate=True,insertion_tilt=True,angle_tolerance_deg=.025)
    except RuntimeError:pass
    else:raise AssertionError("Safety event must preempt the angular step")
    assert not m.commands
class NoMotion(Mock):
    def _send_tracking_velocity(self, linear, angular):
        self.commands.append((linear.copy(), angular.copy()))

clock.t=0.
m=NoMotion()
_,reason=m._move_with_velocity(m.goal,rotate=True,insertion_tilt=True)
assert reason=="single_rotation_window_complete" and 1.5<=clock.t<1.52
assert m.commands and np.all(m.trace[-1][1]==0.)
print("Pure Rx/Ry rotation defers SCTC, propagates hard/tilt stops, and ends one bounded window at zero velocity: PASS")

clock.t=0.
m=Mock("sctc_release")
try:
    m._move_with_velocity(m.goal,rotate=False,contact=True)
except RuntimeError as exc:
    assert str(exc)=="mock SCTC"
else:
    raise AssertionError("Translation must still invoke SCTC")
assert m.trace[-1][0]=="SCTC"

from franka_trial_targets import insertion_axial_target
env["VELOCITY_DEPTH_TOLERANCE_MM"]=.12
class Axial(Mock):
    def __init__(self):
        super().__init__(lateral=0.)
        self.current[:3,:3]=Rotation.from_euler("xy",[3.,3.],degrees=True).as_matrix()@r0
        self.goal,self.axis=insertion_axial_target(self.current,.026)
    def _axial_contact(self,fz):return False
    def _ordinary_lateral_peak(self,sensor,base):return 0.
    def _lateral_contact_limit(self):return 3.
    def _send_tracking_velocity(self,linear,angular):
        assert np.linalg.norm(np.cross(linear,self.axis))<1e-12
        assert np.all(angular==0.)
        self.commands.append((linear.copy(),angular.copy()))
        if len(self.commands)==1:
            self.current[:3,3]+=self.axis*.0002+np.array([.00008,0.,0.])
        else:
            self.current[:3,3]+=self.axis*.0009
clock.t=0.
m=Axial()
_,reason=m._move_with_velocity(m.goal,rotate=False,contact=True,contact_axis=m.axis)
assert reason=="travel_limit" and len(m.commands)==2
print("Local axial penetration does not correct cross-track XY in the Z phase: PASS")

# A long clean skill is proactively renewed without changing pending action.
method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_prepare_insertion_velocity")
class ReplanAfterRelease(Exception):pass
env["ReplanAfterRelease"]=ReplanAfterRelease
env["FBTA_VELOCITY_RENEW_S"]=75.
exec(compile(ast.Module(body=[method],type_ignores=[]),"renew_only","exec"),env)
class Renewal:
    _prepare_insertion_velocity=env["_prepare_insertion_velocity"]
    def __init__(self,t):
        self.insertion_velocity_prepared=True
        self.stops=0
        self.fbta_pending=step
        self.velocity_search=SimpleNamespace(active=True,started_monotonic=t,
            renewal_due=lambda:False,stop=self.stop,insertion_profile=True)
    def stop(self):self.stops+=1;self.velocity_search.active=False
    def _force_state(self):return "continue",np.zeros(6),np.zeros(6)
m=Renewal(0.);clock.t=74.
m._prepare_insertion_velocity();assert m.stops==0
clock.t=76.
try:m._prepare_insertion_velocity()
except ReplanAfterRelease:pass
else:raise AssertionError("No proactive renewal")
assert m.stops==1 and m.fbta_pending is step
print("75 s action-boundary velocity renewal preserves pending FB-TA action: PASS")
