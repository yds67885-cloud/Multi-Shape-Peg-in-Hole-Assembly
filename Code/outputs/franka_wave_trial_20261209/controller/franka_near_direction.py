"""Near-mouth directional avoidance using the verified base-frame reaction force."""
import numpy as np

class NearDirectionGuard:
    """Temporarily exclude a motion component aimed against measured contact.

    Do not clear a blocked direction merely because an unload dropped force:
    first require real displacement along another direction or away from the wall.
    """
    def __init__(self, trigger_n=2.5, clear_n=1.5, progress_mm=.35):
        self.trigger_n=trigger_n; self.clear_n=clear_n; self.progress_m=progress_mm/1000.
        self.blocked=np.zeros(2,dtype=int)
        self.anchor=np.zeros((2,2))
        self.tangent=np.zeros(2,dtype=int)
    def refresh(self, xy, force):
        xy=np.asarray(xy); force=np.asarray(force)
        for i in range(2):
            sign=self.blocked[i]
            if not sign:continue
            delta=xy-self.anchor[i]
            if (abs(force[i])<self.clear_n and
                (abs(delta[1-i])>=self.progress_m or -sign*delta[i]>=self.progress_m)):
                self.blocked[i]=0
                self.tangent[i]=0
    def notice(self, direction, force, xy):
        direction=np.asarray(direction,dtype=float)[:2];force=np.asarray(force,dtype=float)[:2]
        xy=np.asarray(xy,dtype=float)[:2]
        self.refresh(xy,force)
        changes=[]
        n=np.linalg.norm(direction)
        if n<1e-9:return changes
        for i in range(2):
            sign=int(np.sign(direction[i]))
            if abs(direction[i])>=.15*n and abs(force[i])>=self.trigger_n and direction[i]*force[i]<0:
                if self.blocked[i]!=sign:
                    self.blocked[i]=sign;self.anchor[i]=xy;changes.append((i,sign))
                    self.tangent[i]=0
        return changes
    def steer(self, direction, force, xy, tangent_hint=None):
        d=np.asarray(direction,dtype=float)[:2].copy();f=np.asarray(force,dtype=float)[:2]
        n=np.linalg.norm(d)
        if n<1e-9:return d,[],False
        changes=self.notice(d,f,xy)
        # Remove each actively blocked component; movement away remains allowed.
        rejected=(self.blocked!=0)&(d*self.blocked>0)
        out=np.where(rejected,0.,d)
        if not np.any(rejected):return d/n,changes,False
        if np.linalg.norm(out)>=.15*n:
            return out/np.linalg.norm(out),changes,True
        main=int(np.argmax(np.abs(np.where(rejected,d,0.))))
        other=1-main
        sign=self.tangent[main]
        if not sign:
            hint=np.zeros(2) if tangent_hint is None else np.asarray(tangent_hint,dtype=float)[:2]
            sign=(int(np.sign(hint[other])) if abs(hint[other])>=.5 else
                  (int(np.sign(f[other])) if abs(f[other])>=1. else 1))
        # Latch tangent direction across frames. Only a real opposing
        # lateral load or an already blocked sign may cause reversal.
        if self.blocked[other]==sign:sign=-sign
        if abs(f[other])>=self.trigger_n and sign*f[other]<0:
            sign=int(np.sign(f[other]))
        self.tangent[main]=sign
        out=np.zeros(2);out[other]=sign
        return out,changes,True
