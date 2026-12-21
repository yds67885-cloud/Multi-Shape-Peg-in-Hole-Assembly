"""No-hardware validation of monotonic timing, nesting and interrupted rows."""
import ast
import csv
import sys
import tempfile
from pathlib import Path

here=Path(__file__).parent
sys.path.insert(0,str(here))
from franka_search_timing import SearchStepTiming,CATEGORIES

class Clock:
    def __init__(self):self.t=0.
    def __call__(self):return self.t
    def add(self,seconds):self.t+=seconds

clock=Clock()
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/"search_timing.csv"
    timer=SearchStepTiming(path,clock=clock,report=False)
    timer.start_run()
    clock.add(13.0) # initial descent is outside search
    with timer.step(1,lambda:"search"):
        timer.annotate(csv_step=1,intent="search_update")
        clock.add(.1)
        with timer.operation("xy"):
            clock.add(.2)
            with timer.operation("sctc"):clock.add(.4)
            clock.add(.3)
        with timer.operation("z"):clock.add(.5)
    try:
        with timer.step(2,lambda:"search"):
            timer.annotate(csv_step=2,intent="coarse_scan")
            with timer.operation("coarse"):
                clock.add(2.)
                raise RuntimeError("test stop")
    except RuntimeError:
        pass
    for i in [3]:
        with timer.step(i,lambda:"search"):
            with timer.operation("vision"):clock.add(.75)
            timer.annotate(outcome="vision_replan")
            continue
    with timer.step(4,lambda:"inserting"):
        timer.annotate(csv_step=3,intent="entry")
        clock.add(.25)
    timer.close()
    r=list(csv.DictReader(path.open(encoding="utf8")))
    assert len(r)==4
    assert float(r[0]["start_s"])==13.
    assert float(r[0]["xy_s"])==.5
    assert float(r[0]["sctc_s"])==.4
    assert float(r[0]["z_s"])==.5
    assert float(r[0]["total_s"])==1.5
    assert r[1]["outcome"]=="interrupted:RuntimeError"
    assert r[2]["csv_step"]=="" and r[2]["outcome"]=="vision_replan"
    assert r[3]["phase_after"]=="inserting"
    assert all(abs(sum(float(row[k+"_s"]) for k in CATEGORIES)-float(row["total_s"]))<1e-5 for row in r)
print("Monotonic timestamps, exclusive nested operation times, interrupted/replan rows and original step mapping: PASS")

tree=ast.parse((here/"franka_trial_runtime_frame_force.py").read_text(encoding="utf8"))
runtime=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="TrialRuntime")
names={x.name for x in runtime.body if isinstance(x,ast.FunctionDef)}
probe_tree=ast.parse((here/"franka_search_timing.py").read_text(encoding="utf8"))
attach=next(x for x in ast.walk(probe_tree) if isinstance(x,ast.FunctionDef) and x.name=="attach")
mapping=next(x for x in ast.walk(attach) if isinstance(x,ast.Dict))
assert all(k.value in names for k in mapping.keys)
print("All timed runtime operation hooks resolve: PASS")
