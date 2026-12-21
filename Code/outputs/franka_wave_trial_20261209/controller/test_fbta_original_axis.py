import sys,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).parent))
from franka_fbta_observe import wrench_control_frames,legacy_yaw_compensated_wrench,rotate_aligned_wrench
from franka_trial_targets import insertion_axial_target
R0=np.diag([1.,-1.,-1.])
raw=np.array([2.,3.,-4.,.2,-.3,.42])
A=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
for spin in [-45.,-5.,0.,5.,45.]:
    Rz=Rotation.from_euler("z",spin,degrees=True).as_matrix()
    for x,y in [(0,0),(3,3),(-3,5),(5.99,-5.99)]:
        swing=Rotation.from_euler("xy",[x,y],degrees=True).as_matrix()
        R=swing@Rz@R0
        base,fbta=wrench_control_frames(raw,R,R0)
        base_ref=rotate_aligned_wrench(raw,R,R0)
        expected=(raw.reshape(2,3)@(A.T@Rz@A).T).ravel()
        assert np.allclose(base,base_ref)
        assert np.allclose(fbta,expected)
        assert fbta[2]==raw[2] and fbta[5]==raw[5]
        t=np.eye(4);t[:3,:3]=R;t[:3,3]=[.59,.048,.034]
        goal,axis=insertion_axial_target(t,.02032)
        delta=goal[:3,3]-t[:3,3]
        assert np.allclose(delta,axis*np.dot(axis,delta))
        assert abs(goal[2,3]-.02032)<1e-9 and np.dot(delta,axis)>0
        if x==y==0:assert np.allclose(delta[:2],0)
print("20 orientations: yaw-only policy and unchanged full-base safety frame; local axis target/depth PASS")
