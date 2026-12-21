import ast,sys,math
from pathlib import Path
import numpy as np
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).parent))
from franka_trial_targets import near_mouth_spiral_points
from franka_fast_search import NearMouthProgress
pts=near_mouth_spiral_points()
assert np.allclose(pts[0],[0,0]) and np.max(np.linalg.norm(pts,axis=1))<=1.0000001
assert np.max(np.linalg.norm(np.diff(pts,axis=0),axis=1))<=.200001
print("Spiral",len(pts),"waypoints, max radial mm",np.max(np.linalg.norm(pts,axis=1)))
src=(Path(__file__).parent/"franka_trial_runtime_frame_force.py").read_text(encoding="utf-8")
fn=next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=="_run_near_mouth_spiral")
class ReplanAfterRelease(Exception): pass
env=dict(np=np,near_mouth_spiral_points=near_mouth_spiral_points,SEARCH_DEPTH_MM=1.5,ReplanAfterRelease=ReplanAfterRelease)
exec(compile(ast.Module(body=[fn],type_ignores=[]),"offline","exec"),env)
class Mock:
    _run_near_mouth_spiral=env["_run_near_mouth_spiral"]
    def __init__(self,entry):
        self.near_spiral_attempts=0;self.T=np.eye(4);self.T[2,3]=.034
        self.touch_reference=self.T.copy();self.servo=SimpleNamespace(dynamic_active=False)
        self.sent=[];self.moves=0;self.probes=0;self.entry=entry;self.record=None;self.profile_verified=True;self.profile_lift_pending=False
        self.velocity_search=SimpleNamespace(active=True,start=lambda:None,send=lambda x:self.sent.append(x))
    def pose(self):return self.T.copy()
    def wrench(self):return np.zeros(6)
    def _spiral_xy_step(self,target,center,floor,ceiling):
        self.moves+=1
        self.T[:2,3]=target
        return "reached"
    def _spiral_probe(self,floor):
        self.probes+=1
        return self.probes==self.entry
m=Mock(4);m._run_near_mouth_spiral()
assert m.moves==3 and m.probes==4 and np.all(m.sent[-1]==0) and m.profile_verified
print("Entry immediately ends spiral, no additional XY")
m=Mock(999);m._run_near_mouth_spiral()
assert m.moves==len(pts)-1 and not m.profile_verified and m.profile_lift_pending
print("Exhaustion requests fresh fine profile, no unbounded radius")

m = Mock(999)
x_samples = []
def sample_x(floor):
    x_samples.append(m.pose()[0,3] * 1000.)
    return False
m._spiral_probe = sample_x
m._run_near_mouth_spiral(x_only=True, hold_on_progress=True)
assert np.allclose(x_samples, [0.,.15,.30,.15,0.,-.15,-.30,-.15,0.])
assert np.allclose(m.pose()[:2,3], [0.,0.]) and np.all(m.sent[-1] == 0.)
print("No depth progress samples both X signs and returns to the origin: PASS")

fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef)
          and n.name == "_recheck_stalled_xy")
exec(compile(ast.Module(body=[fn],type_ignores=[]),"near_mouth_progress","exec"),env)
fallback_calls = []
m = SimpleNamespace(touch_reference=np.eye(4), near_mouth_progress=NearMouthProgress(),
                    near_mouth_recovery_attempts=0, fast_spin_due=False,
                    _run_near_mouth_spiral=lambda **options: fallback_calls.append(options))
recorded = {"overlap":.90,"guidance_overlap":.997,"intersection_dx_px":-.09,
            "profile_score_px":1.19,"profile_coverage":.89}
recheck = env["_recheck_stalled_xy"]
for x_only in (True, False):
    for _ in range(8):
        assert not recheck(m,np.eye(4),recorded)
    assert recheck(m,np.eye(4),recorded)
    assert fallback_calls[-1]["x_only"] == x_only
for _ in range(8):
    assert not recheck(m,np.eye(4),recorded)
try:
    recheck(m,np.eye(4),recorded)
except RuntimeError as err:
    assert "no measured depth progress" in str(err)
else:
    raise AssertionError("Exhausted local search must report its cause")
assert len(fallback_calls) == 2 and m.fast_spin_due
print("Recorded bad-angle stall reaches the X and XY fallbacks, then reports exhausted travel: PASS")

fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef)
          and n.name == "_run_view_axis_search")
class VelocitySkillEnded(Exception): pass
env["VelocitySkillEnded"] = VelocitySkillEnded
env["VIEW_AXIS_XY_TOLERANCE_M"] = .00008
exec(compile(ast.Module(body=[fn],type_ignores=[]),"view_axis_probe","exec"),env)
class ViewAxis:
    _run_view_axis_search = env["_run_view_axis_search"]
    def __init__(self):
        self.T = np.eye(4)
        self.T[2,3] = .034
        self.touch_reference = self.T.copy()
        self.servo = SimpleNamespace(dynamic_active=False)
        self.velocity_search = SimpleNamespace(active=True,send=lambda vector: None)
        self.record = None
        self.targets = []
        self.probes = []
        self.recovered = 0
        self.loop = SimpleNamespace(config={"recover_velocity_end":True})
    def pose(self):
        return self.T.copy()
    def _lift_until_fine_unloaded(self, *, min_clearance_m):
        self.T[2,3] = .034 + min_clearance_m
        return True
    def _spiral_depth_reached(self,pose,floor):
        return pose[2,3] <= floor
    def _move_with_velocity(self, goal, *, rotate, view_probe_xy):
        assert not rotate and view_probe_xy
        self.targets.append(goal[:2,3].copy())
        if len(self.targets) == 1:
            return self.pose(), "view_axis_not_settled"
        if len(self.targets) == 2:
            raise ReplanAfterRelease()  # unload during retry; hold waypoint index
        self.T = goal.copy()
        return self.pose(), .23
    def _recover_clean_velocity_end(self):
        self.recovered += 1
    def _probe_view_axis_depth(self,floor):
        self.probes.append(self.T[:2,3].copy())
        if len(self.probes)==2:
            raise VelocitySkillEnded()
        self.T[2,3] = .033475 if len(self.probes)==1 else floor
        return self.pose(), "contact" if len(self.probes)==1 else "travel_limit"
    def wrench(self):
        return np.array([0.,0.,-.5,0.,0.,0.])
sample = ViewAxis()
sample._run_view_axis_search(np.array([[.2,0.],[.4,0.],[.6,0.]]))
assert np.allclose(sample.targets,[[.0002,0.],[.0002,0.],[.0002,0.],[.0004,0.],[.0004,0.]])
assert np.allclose(sample.probes,[[.0002,0.],[.0004,0.],[.0004,0.]]) and sample.recovered==1
print("View-axis waypoints retry after unload or velocity loss, continue after shallow entry, and stop at verified entry: PASS")

resumed = ViewAxis()
original_center = np.array([.5,.05])
resumed.T[:2,3] = original_center + [.0004,0.]
resumed._run_view_axis_search(np.array([[.2,0.],[.4,0.],[.6,0.]]),
                              center=original_center, start_at=2)
assert np.allclose(resumed.targets[0], [.5004,.05])
assert np.allclose(resumed.probes[-1], [.5006,.05])
print("View-axis checkpoint keeps its original center and resumes the first unverified waypoint: PASS")
