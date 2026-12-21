"""Additive, monotonic search-step timings; independent from force/pose CSV."""
from contextlib import contextmanager
import csv
from functools import wraps
from pathlib import Path
import time


CATEGORIES=("vision","xy","z","coarse","fine_full","fine_short","fine_local",
            "fine_restore","lift","sctc","lateral_relief","recovery","other")
FIELDS=("cycle","csv_step","start_s","end_s","total_s","intent","dominant",
        "outcome","phase_after","x_mm","y_mm","z_mm","centroid_error_px","overlap",
        "profile_score_px",*tuple(k+"_s" for k in CATEGORIES))


class SearchStepTiming:
    def __init__(self,path,*,clock=time.monotonic,report=True):
        self.clock=clock
        self.report=report
        self.stream=Path(path).open("x",encoding="utf-8",newline="")
        self.writer=csv.DictWriter(self.stream,fieldnames=FIELDS)
        self.writer.writeheader();self.stream.flush()
        self.origin=None
        self.current=None
        self.stack=[]
        self.active_since=None
        self.time_by_category={}

    def start_run(self):
        self.origin=self.clock()

    def annotate(self,**values):
        if self.current is not None:
            self.current.update(values)

    def _account(self,now):
        label=self.stack[-1]
        self.time_by_category[label]+=max(0.,now-self.active_since)
        self.active_since=now

    @contextmanager
    def step(self,cycle,phase_getter):
        if self.current is not None:
            raise RuntimeError("Search timing steps may not overlap")
        if self.origin is None:self.start_run()
        start=self.clock()
        self.current={"cycle":cycle,"start_s":start-self.origin,
                      "intent":"observation","outcome":"done"}
        self.stack=["other"]
        self.time_by_category=dict.fromkeys(CATEGORIES,0.)
        self.active_since=start
        try:
            yield
        except BaseException as exc:
            self.current["outcome"]="interrupted:"+type(exc).__name__
            raise
        finally:
            end=self.clock()
            self._account(end)
            row=self.current.copy()
            row.update(end_s=end-self.origin,total_s=end-start,phase_after=phase_getter())
            row["dominant"]=max(CATEGORIES,key=self.time_by_category.get)
            row.update({k+"_s":v for k,v in self.time_by_category.items()})
            for k in ("start_s","end_s","total_s",*(c+"_s" for c in CATEGORIES)):
                row[k]=round(row[k],6)
            self.writer.writerow(row)
            self.stream.flush()
            if self.report:
                print(f"Search step timing: csv_step={row.get('csv_step','-')} "
                      f"intent={row['intent']} total={row['total_s']:.3f}s "
                      f"dominant={row['dominant']} outcome={row['outcome']}",flush=True)
            self.current=None
            self.stack=[]

    @contextmanager
    def operation(self,label):
        if self.current is None:
            yield
            return
        if label not in CATEGORIES:
            raise ValueError("Unknown timing category")
        self._account(self.clock())
        self.stack.append(label)
        try:
            yield
        finally:
            self._account(self.clock())
            self.stack.pop()

    def attach(self,runtime):
        """Wrap only instance methods, leaving motion code/parameters unchanged."""
        for name,label in {
            "_observe_search":"vision",
            "_position_xy":"xy",
            "_track_intersection":"xy",
            "_advance_if_unloaded":"z",
            "_continue_unloaded_entry":"z",
            "_servo_recontact":"z",
            "_align_profile_spin":"fine_full",
            "_align_profile_spin_lifted":lambda kw:"fine_short" if kw.get("local") else "fine_full",
            "_fast_profile_probe":"fine_local",
            "_recover_pending_fast_profile":"fine_restore",
            "_restore_lifted_profile_rotation":"fine_restore",
            "_fine_scan_micro_lift":"lift",
            "_lift_until_fine_unloaded":"lift",
            "_release_search_load":"sctc",
            "_release_with_velocity":"sctc",
            "release_and_replan":"sctc",
            "_unload_insertion_lateral":"lateral_relief",
            "_wait_for_position_recovery":"recovery",
            "_recover_clean_velocity_end":"recovery",
        }.items():
            bound=getattr(runtime,name)
            setattr(runtime,name,self._wrap(bound,label))

    def _wrap(self,bound,label):
        @wraps(bound)
        def wrapped(*args,**kwargs):
            category=label(kwargs) if callable(label) else label
            with self.operation(category):
                return bound(*args,**kwargs)
        return wrapped

    def close(self):
        self.stream.close()
