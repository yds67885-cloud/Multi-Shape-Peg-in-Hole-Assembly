"""No-hardware regression for lateral relief episodes and quota handoff."""
import ast,time,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
f=Path(__file__).parent/"franka_trial_runtime_frame_force.py"
sys.path.insert(0,str(f.parent))
from franka_local_motion import lateral_components,sensor_axes_in_base
tree=ast.parse(f.read_text(encoding="utf-8"))
const=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and (t.id.startswith("INSERTION_") or t.id.startswith("WITHDRAWAL_RELIEF")) for t in n.targets)]
fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_unload_insertion_lateral")
env={"np":np,"time":SimpleNamespace(sleep=lambda _:None),"VELOCITY_DEPTH_TOLERANCE_MM":.12,"SEARCH_LATERAL_FORCE_N":2.,
     "lateral_components":lateral_components,"sensor_axes_in_base":sensor_axes_in_base}
exec(compile(ast.Module(body=const+[fn],type_ignores=[]),"dry_run","exec"),env)
class Mock:
    _unload_insertion_lateral=env["_unload_insertion_lateral"]
    def __init__(self,clear_on_move=True):
        self.fbta_motion_mode="concurrent_axial"
        self.T=np.eye(4)
        self.force=3.010443
        self.clear_on_move=clear_on_move
        self.insertion_relief_z=0.
        self.insertion_relief_steps=10
        self.insertion_relief_attempts=19
        self.servo=SimpleNamespace(dynamic_active=False)
        self.velocity_search=SimpleNamespace(active=True,start=lambda:None,send=self.send)
        self.movements=0
    def pose(self):return self.T.copy()
    def _force_state(self):return "continue",None,np.array([1.1,self.force,3.5,0.,0.,0.])
    def send(self,v):
        if np.linalg.norm(v[:2])>0:
            self.T[:2,3]+=v[:2]/np.linalg.norm(v[:2])*.00005
            self.movements+=1
            if self.clear_on_move:self.force=2.6
m=Mock()
assert m._unload_insertion_lateral()=="unloaded"
assert m.movements==1 and m.insertion_relief_steps<10
print("Old 10/19 quota with 3.010 N: new episode unloads successfully")
env["INSERTION_RELIEF_RETRY_LIMIT"]=1
env["INSERTION_RELIEF_ATTEMPT_LIMIT"]=1
m=Mock(False)
assert m._unload_insertion_lateral()=="lateral_pending"
assert m.movements==1
assert m._unload_insertion_lateral()=="lateral_pending"
assert m.movements==2
print("Quota boundary: refresh/retry, no false insertion stall")
m=Mock(False); m.insertion_relief_steps=10;m.insertion_relief_attempts=20
assert m._unload_insertion_lateral(withdrawal=True)=="insertion_stalled"
assert m.movements==0
print("Withdrawal retains separate original bounded force relief")
