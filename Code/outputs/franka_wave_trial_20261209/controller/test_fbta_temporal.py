"""Offline equivalence and interruption lifecycle tests, no robot dependencies."""
import ast
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).parent
sys.path.insert(0,str(here))
from franka_fbta_policy import FbtaPolicy, axy
from franka_fbta_motion import FbtaMotion
from franka_local_motion import fbta_moments_in_tilt_axes
from franka_trial_targets import fbta_tilt_target

src=Path('work/originals/controller2(1).py').read_text(encoding='utf-8-sig')
tree=ast.parse(src)
fn=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=="suggest_action2")
original_env={"axy":axy,"target_depth":13.68}
exec(compile(ast.Module(body=[fn],type_ignores=[]),"original_selector","exec"),original_env)
original=original_env["suggest_action2"]
rng=random.Random(20261210)
seq_checks=0
for i in range(40):
    policy=FbtaPolicy(13.68)
    last=None; prev=None
    for j in range(100):
        mx,my=(rng.uniform(-.5,.5),rng.uniform(-.5,.5))
        depth=rng.uniform(-14,0)
        dm=tuple(abs(n)-abs(o) if n*o>0 else 0. for n,o in zip((mx,my),prev)) if prev is not None else (0.,0.)
        exp=original(.3,depth,mx,my,*dm,last,False,-.1)
        got=policy.suggest(depth,mx,my,-.1)
        assert got==exp, (got,exp)
        seq_checks+=1
        if got[0]==0: break
        policy.completed(got[0],mx,my)
        last=got[0]-1;prev=(mx,my)
print("Original selector parity:",seq_checks,"decisions passed")

paired=FbtaPolicy(13.68)
paired.completed(6,.2267,-.2555,moments_after=(.4484,-.3416))
assert np.allclose(paired.moment_changes(.2362,-.2924),(.2217,.0861))
assert paired.suggest(-6.981,.2362,-.2924,-.1)==(8,4)
assert paired.suggest(-13.68,.05,.05,-.1)==(0,0)
paired.completed(8,.2,-.3,moments_after=(-.6,-.2))
assert np.allclose(paired.moment_changes(.4,-.8),(0.,-.1))
print("Paired feedback reverses the measured worsening axes and preserves sign-change and completion rules: PASS")

# Load only the action lifecycle and logger, not hardware modules.
tree=ast.parse((here/'franka_trial_runtime_frame_force.py').read_text(encoding='utf-8'))
methods=[x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name in ("_resume_fbta_rotation","_execute_fbta_once","_record_fbta_execution")]
class ReplanAfterRelease(Exception): pass
env={"np":np,"time":time,"ReplanAfterRelease":ReplanAfterRelease,"FBTA_TILT_SETTLE_DEG":.025,"FBTA_MIN_MEASURED_TILT_DEG":.01,"FBTA_MAX_NO_PROGRESS_ATTEMPTS":10,
     "fbta_moments_in_tilt_axes":fbta_moments_in_tilt_axes}
exec(compile(ast.Module(body=methods,type_ignores=[]),"runtime_lifecycle","exec"),env)
class Mock:
    _resume_fbta_rotation=env["_resume_fbta_rotation"]
    _execute_fbta_once=env["_execute_fbta_once"]
    _record_fbta_execution=env["_record_fbta_execution"]
    def __init__(self):
        self.velocity_search = object()
        self.fbta_motion_mode="concurrent_axial"
        self.fbta_use_rotation_pair=False
        self.policy=FbtaPolicy(13.68)
        self.current=np.eye(4)
        self.mode="sctc"
        self.motion_targets=[]
        self.fbta_pending=None
        self.fbta_no_motion_steps=0
        self.advances=0
    def pose(self):return self.current.copy()
    def _move_with_velocity(self,target,**kwargs):
        self.motion_targets.append(target.copy())
        if self.mode=="preempt":
            raise ReplanAfterRelease()
        self.fbta_command_dispatched=True
        # Simulate a partial tilt and then safety interruption.
        if self.mode in ("sctc","lateral"):
            part=Rotation.from_matrix(target[:3,:3]@self.current[:3,:3].T).as_rotvec()*.35
            self.current[:3,:3]=Rotation.from_rotvec(part).as_matrix()@self.current[:3,:3]
            if self.mode=="sctc":
                self.current[0,3]+=.00005
                raise ReplanAfterRelease()
            return self.pose(),"insertion_force_changed"
        if self.mode=="blocked":
            return self.pose(),"insertion_force_changed"
        if self.mode=="hard":
            raise RuntimeError("stop_hard_force")
        self.current[:3,:3]=target[:3,:3]
        if self.mode=="sctc_at_target":
            self.current[0,3]+=.00005
            raise ReplanAfterRelease()
        if self.mode=="lateral_at_target":
            return self.pose(),"insertion_force_changed"
        if self.mode=="drift":
            self.current[:3,:3]=Rotation.from_euler("x",.04,degrees=True).as_matrix()@self.current[:3,:3]
        return self.pose(),time.monotonic()
    def _advance_if_unloaded(self):self.advances+=1
    def step(self,mx,my):
        assert self.fbta_pending is None
        pose=self.pose()
        act,_=self.policy.suggest(-8.,mx,my,-.1)
        self.fbta_pending=FbtaMotion.create(act,-8.,mx,my,pose,fbta_tilt_target(pose,act,-8.),
                                            tilt_only=self.fbta_motion_mode=="sequential")
        self._resume_fbta_rotation()
        return act
m=Mock()
a=m.step(.10,.10)
assert m.fbta_pending.action==a and m.policy.previous_action is None and m.advances==0
pending_rotation=m.fbta_pending.rotation.copy()
assert np.allclose(m.motion_targets[-1][:3,:3],pending_rotation)
m.mode="preempt"
m._resume_fbta_rotation()
assert m.policy.previous_action is None and m.advances==0
assert np.allclose(m.motion_targets[-1][:3,3],m.current[:3,3])
m.mode="lateral"
m._resume_fbta_rotation()
assert m.policy.previous_action is None and m.advances==0
m.mode="drift"
m._resume_fbta_rotation()
assert m.policy.previous_action is None and m.advances==0
m.mode="normal"
m._resume_fbta_rotation()
assert m.fbta_pending is None and m.advances==1
assert m.policy.previous_action==a-1 and m.policy.previous_moments==(.10,.10)
assert all(np.allclose(t[:3,:3],pending_rotation) for t in m.motion_targets)
m.mode="sctc_at_target"
b=m.step(.20,.10)
assert b!=a and m.advances==2
assert m.policy.previous_moments==(.20,.10)
assert m.fbta_pending is None
# If angular arrival coincides with lateral/axial overload, the executed
# action is still valid. Unload and establish next stable contact separately.
m_at_lateral=Mock()
m_at_lateral.mode="lateral_at_target"
m_at_lateral.step(.1,.1)
assert m_at_lateral.fbta_pending is None and m_at_lateral.advances==1
m.mode="blocked"
m.step(.25,.12)
for i in range(9):
    result=m._resume_fbta_rotation()
assert result=="insertion_stalled" and m.advances==2
assert m.policy.previous_moments==(.20,.10)
m.mode="hard"
try:
    m._resume_fbta_rotation()
except RuntimeError as exc:
    assert str(exc)=="stop_hard_force"
else:
    raise AssertionError("Hard stop must propagate")
assert m.policy.previous_moments==(.20,.10)
print("Same pending target until measured arrival; arrival during unload accepted; blocked/hard stop: PASS")

class SingleRotation(Mock):
    def __init__(self):
        super().__init__()
        self.fbta_motion_mode="sequential"
        self.mode="partial"
        self.events=[]

    def _move_with_velocity(self,target,**kwargs):
        self.events.append("rotate")
        if self.mode=="hard":
            raise RuntimeError("stop_hard_force")
        self.fbta_command_dispatched=True
        if self.mode=="partial":
            requested=Rotation.from_matrix(target[:3,:3]@self.current[:3,:3].T).as_rotvec()
            self.current[:3,:3]=Rotation.from_rotvec(requested*.7).as_matrix()@self.current[:3,:3]
        return self.pose(),"single_rotation_window_complete"

    def _fbta_wrench_before_unload(self):
        self.events.append("read_moment")
        return np.array([0.,0.,0.,.07,.08,0.])

    def _advance_if_unloaded(self):
        self.events.append("translate")

single=SingleRotation()
single.fbta_use_rotation_pair=True
act=single.step(.1,.1)
assert single.events==["rotate","read_moment","translate"]
assert single.fbta_pending is None and single.policy.previous_action==act-1
assert np.allclose(single.fbta_last_reached_rotation,single.current[:3,:3])
assert np.allclose(single.policy.previous_rotation_changes,(-.02,-.03))
single.events.clear()
single.mode="blocked"
single.step(.2,.2)
assert single.events==["rotate","read_moment","translate"]
assert single.fbta_pending is None and single.policy.previous_moments==(.1,.1)
assert np.allclose(single.policy.previous_rotation_changes,(-.02,-.03))
single.events.clear()
single.mode="hard"
try:
    single.step(.2,.2)
except RuntimeError as exc:
    assert str(exc)=="stop_hard_force"
else:
    raise AssertionError("Single rotation must propagate hard stop")
assert single.fbta_pending is None and single.events==["rotate"]
assert np.allclose(single.policy.previous_rotation_changes,(-.02,-.03))
print("Sequential tilt: one attempt, moment reading before translation, no history update on zero motion or hard stop: PASS")

original_mode=SingleRotation()
original_mode.step(.1,.1)
assert original_mode.policy.previous_rotation_changes is None
assert np.allclose(original_mode.policy.moment_changes(.22,.13),(.12,.03))
assert original_mode.events==["rotate","read_moment","translate"]
print("Default sequential selector uses stable-contact moments; post-rotation sample remains diagnostic: PASS")

# Exercise the separate next stuck-state precheck without a robot.
method=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=="_stable_fbta_contact")
class FakeClock:
    def __init__(self):self.t=0.
    def monotonic(self):return self.t
    def sleep(self,dt):self.t+=dt
clock=FakeClock()
env2={"np":np,"time":clock,"FBTA_STABLE_CONTACT_FRAMES":5,
      "INSERTION_LATERAL_FORCE_N":3.,
      "wrench_control_frames":lambda wrench,rotation,aligned:(wrench,wrench)}
exec(compile(ast.Module(body=[method],type_ignores=[]),"settle_only","exec"),env2)
class SettleMock:
    _stable_fbta_contact=env2["_stable_fbta_contact"]
    def __init__(self,mode):
        self.mode=mode
        self.zero=np.zeros(6)
        self.loop=SimpleNamespace(aligned=np.eye(3))
        self.velocity_search=SimpleNamespace(send=lambda value:None,active=True)
        self.inputs=SimpleNamespace(force_since=self.frames)
    def pose(self):return np.eye(4)
    def frames(self,cursor):
        if self.mode=="stale" or clock.t<=cursor:return []
        value=np.zeros(6)
        value[2]=-.35 if self.mode!="axial_unloaded" else -.1
        if self.mode=="lateral_frame":value[0]=.32
        return [(clock.t,value)]
    def _force_state(self,pose=None):
        w=np.array([0.,0.,-3.5,0.,0.,0.])
        return ("stop_hard_force" if self.mode=="hard" else "continue",w,w)
    def _axial_contact(self,fz):return fz < -3.
    def _ordinary_lateral_peak(self,sensor,base):return max(abs(sensor[:2]))
for mode,expected in [("normal",True),("stale",False),("axial_unloaded",False),("lateral_frame",False)]:
    clock.t=0.
    result=SettleMock(mode)._stable_fbta_contact()
    assert result is expected,(mode,result)
    if expected:assert clock.t>=.05
clock.t=0.
try:
    SettleMock("hard")._stable_fbta_contact()
except RuntimeError as exc:
    assert "stop_hard_force" in str(exc)
else:
    raise AssertionError("Hard force must stop settling")
print("Separate next stuck-state validation: five fresh frames, axial/lateral gate and hard stop: PASS")

sample_method=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef)
                   and x.name=="_fbta_wrench_before_unload")
exec(compile(ast.Module(body=[sample_method],type_ignores=[]),"post_rotation_only","exec"),env2)
class PostRotationSample(SettleMock):
    _fbta_wrench_before_unload=env2["_fbta_wrench_before_unload"]

    def frames(self,cursor):
        samples=[(0.,[0.,0.,-.2,.01,.01,0.])]
        if clock.t>=.005:
            samples.append((clock.t,[0.,0.,-.6,.03,.04,0.]))
        return [item for item in samples if item[0]>cursor]

    def _force_state(self,*,defer_sctc=False):
        assert defer_sctc
        return super()._force_state()

clock.t=0.
assert np.allclose(PostRotationSample("normal")._fbta_wrench_before_unload()[3:5],[.3,.4])
assert clock.t>=.005
print("Post-rotation torque recording waits for a new force frame before unloading: PASS")
