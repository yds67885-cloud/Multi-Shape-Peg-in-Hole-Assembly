"""Verify sensor-frame translation and mutually exclusive XY/Z segments."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).parent
sys.path.insert(0,str(here))
from franka_local_motion import (sensor_axes_in_base,lateral_components,fbta_moments_in_tilt_axes,
    local_tangent_from_base_xy,local_axial_from_world_z,segmented_surface_command)
from franka_force_supervisor import TrackingForceGate

r0=np.diag([1.,-1.,-1.])
r=Rotation.from_euler("xyz",[3.,3.,25.],degrees=True).as_matrix()@r0
b=sensor_axes_in_base(r,r0)
assert np.allclose(sensor_axes_in_base(r0,r0)[:,0],[0.,1.,0.])
assert np.allclose(sensor_axes_in_base(r0,r0)[:,1],[1.,0.,0.])
assert np.allclose(fbta_moments_in_tilt_axes([0.,0.,0.,1.,0.,0.]),[0.,1.])
assert np.allclose(fbta_moments_in_tilt_axes([0.,0.,0.,0.,1.,0.]),[1.,0.])
assert np.allclose(b[:,2],r[:,2])
assert np.allclose(b.T@local_tangent_from_base_xy([.001,.0005],r),np.r_[(b.T@local_tangent_from_base_xy([.001,.0005],r))[:2],0.])
assert np.linalg.norm((b.T@local_axial_from_world_z(-.0005,r))[:2])<1e-12
for pressure,vz,kind in [(2.,-.0001,"xy"),(3.5,.0003,"z"),(.4,-.0005,"z")]:
    cmd,phase=segmented_surface_command([.0008,.0004],vz,pressure,r)
    assert phase==kind
    local=b.T@cmd
    if kind=="xy":assert abs(local[2])<1e-12
    else:assert np.linalg.norm(local[:2])<1e-12
print("Tilted and spun sensor mapping; XY tangent and Z axial never combined: PASS")

sent=[]
gate=TrackingForceGate(lambda v:sent.append(np.asarray(v).copy()),lambda s:s)
gate.set_command(np.r_[b[:,0]*.001,np.zeros(3)],phase="xy")
gate.set_command(np.r_[b[:,2]*.001,np.zeros(3)],phase="z")
assert len(sent)==2 and all(np.all(v==0) for v in sent)
print("Zero packet separates velocity phase changes: PASS")

tree=ast.parse((here/'franka_trial_runtime_frame_force.py').read_text(encoding="utf8"))
const=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and
       (t.id.startswith("INSERTION_") or t.id.startswith("WITHDRAWAL_RELIEF")) for t in n.targets)]
fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_unload_insertion_lateral")
env={"np":np,"time":SimpleNamespace(sleep=lambda _:None),"VELOCITY_DEPTH_TOLERANCE_MM":.12,
     "SEARCH_LATERAL_FORCE_N":2.,"lateral_components":lateral_components,
     "sensor_axes_in_base":sensor_axes_in_base}
exec(compile(ast.Module(body=const+[fn],type_ignores=[]),"local_relief","exec"),env)
class Relief:
    _unload_insertion_lateral=env["_unload_insertion_lateral"]
    def __init__(self):
        self.fbta_motion_mode="sequential"
        self.T=np.eye(4);self.T[:3,:3]=r
        self.force=np.array([3.2,3.3,-3.5,0.,0.,0.])
        self.loop=SimpleNamespace(aligned=r0)
        self.insertion_relief_z=None
        self.insertion_relief_steps=self.insertion_relief_attempts=0
        self.servo=SimpleNamespace(dynamic_active=False)
        self.velocity_search=SimpleNamespace(active=True,start=lambda:None,send=self.send)
        self.commands=[]
    def pose(self):return self.T.copy()
    def _force_state(self):
        return "continue",self.force,np.r_[b@self.force[:3],np.zeros(3)]
    def send(self,v):
        if np.linalg.norm(v[:3])>0:
            local=b.T@v[:3]
            assert np.all(v[3:]==0.) and abs(local[2])<1e-12
            assert local[0]>0. and local[1]>0.
            self.commands.append(local)
            self.T[:3,3]+=v[:3]/np.linalg.norm(v[:3])*.00005
            self.force[:2]=2.6
m=Relief()
assert m._unload_insertion_lateral()=="unloaded" and len(m.commands)==1
print("Actual runtime: both local XY axes unload together, no local Z or rotation: PASS")

class ReplanAfterRelease(RuntimeError):
    pass

face_move = next(node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef) and node.name == "_move_surface_xy")
face_env = dict(np=np, time=SimpleNamespace(monotonic=lambda: 0.), SEARCH_DEPTH_MM=1.5,
                VELOCITY_DEPTH_TOLERANCE_MM=.12, SEARCH_LATERAL_FORCE_N=2.,
                ReplanAfterRelease=ReplanAfterRelease)
exec(compile(ast.Module(body=[face_move], type_ignores=[]), "surface_relief", "exec"), face_env)
face_pose = np.eye(4)
face_pose[2, 3] = -.00065
sensor = np.array([2.05, 0., -1.5, 0., 0., 0.])
commands = []
relief_calls = []
face = SimpleNamespace(
    servo=SimpleNamespace(dynamic_active=False), touch_reference=np.eye(4),
    velocity_search=SimpleNamespace(start=lambda: None, send=commands.append),
    loop=SimpleNamespace(coarse_done=True), fast_search=True, near_mouth_profile_alignment=True,
    pose=lambda: face_pose, _force_state=lambda _: ("continue", sensor, sensor),
    _ordinary_lateral_peak=lambda wrench, _: np.max(np.abs(wrench[:2])),
    _unload_insertion_lateral=lambda *, trigger_n: relief_calls.append(trigger_n),
)
goal = face_pose.copy()
goal[0, 3] += .0002
try:
    face_env["_move_surface_xy"](face, goal)
except ReplanAfterRelease:
    assert relief_calls == [2.] and len(commands) == 1 and not np.any(commands[0])
else:
    raise AssertionError("Surface XY must replan after the existing lateral unload gate")
print("Near-mouth surface XY yields to the 2 N lateral unload before resuming vision: PASS")
