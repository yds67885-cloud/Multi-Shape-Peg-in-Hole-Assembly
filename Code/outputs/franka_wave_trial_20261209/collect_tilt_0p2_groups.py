"""Collect a single successful tilted insertion; preserve every original run."""
import ast,csv,json,re,shutil,sys
from pathlib import Path

trial=int(sys.argv[1]); source=Path(sys.argv[2])
root=source.parent
out = Path("results") / "tilt02"
out.mkdir(exist_ok=True,parents=True)
log=source.with_name(source.stem+"-control.log")
video=source.with_name(source.stem+"-visualization.mp4")
text=log.read_text(encoding="utf-8",errors="replace")
ends=[ast.literal_eval(line) for line in text.splitlines() if line.startswith("{'status':")]
if len(ends)!=1: raise RuntimeError("No unique controller result")
r=ends[0]
if r["status"]!="complete" or not r.get("withdrawal_completed") or r["depth_mm"]<13.5 or r["withdrawal_mm"]<69.5:
    raise RuntimeError("Incomplete insertion/withdrawal")
with source.open(newline="",encoding="utf-8-sig") as f:
    header,*rows=list(csv.reader(f))
assert header=="step,stage,x,y,z,rx,ry,rz,fx,fy,fz,mx,my,mz".split(",")
assert rows and all(int(float(row[0]))==i for i,row in enumerate(rows,1))
assert int(rows[0][1])==1 and int(rows[-1][1])==2
if not video.is_file() or video.stat().st_size<10000:raise RuntimeError("No trial recording")
manifest=out/"manifest.json"
entries=json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
prior=[e for e in entries if e["trial"]==trial]
if prior and prior[0]["source"]!=source.name:raise RuntimeError("Duplicate completed trial; do not overwrite")
stem=f"trial_{trial:02d}"
csvname=stem+".csv"; vname=stem+"_visualization.mp4"
shutil.copy2(source,out/csvname)
shutil.copy2(log,out/(stem+"_control.log"))
shutil.copy2(video,out/vname)
ps=sorted(root.glob(f"tilt02_3_3_{trial:02d}_position_*.log"))
ps=[p for p in ps if "-force" not in p.name and p.name[-19:-4] <= source.stem[-15:]]
tilt=None
if ps:
    pos=ps[-1]; shutil.copy2(pos,out/(stem+"_position.log"))
    m=re.search(r"INITIAL_TILT_DEG ([^\r\n]+)",pos.read_text(encoding="utf-8"))
    if m: tilt=[float(x) for x in m[1].split()]
entry=dict(trial=trial,source=source.name,steps=len(rows),csv=csvname,video=vname,initial_tilt_deg=tilt,**r)
if not prior: entries.append(entry)
entries.sort(key=lambda x:x["trial"])
manifest.write_text(json.dumps(entries,indent=2,ensure_ascii=False),encoding="utf-8")
with (out/"experiment_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f);w.writerow(["trial","steps","initial_rx_deg","initial_ry_deg","depth_mm","insertion_elapsed_s","withdrawal_elapsed_s","withdrawal_mm","video"])
    for e in entries:
        xy=e["initial_tilt_deg"][:2] if e["initial_tilt_deg"] else ["",""]
        w.writerow([e["trial"],e["steps"],*xy,e["depth_mm"],e["insertion_elapsed_s"],e["withdrawal_elapsed_s"],e["withdrawal_mm"],e["video"]])
with (out/"Group Wave Rx3 Ry3 step0p2 collected.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(header)
    for e in entries:
        with (out/e["csv"]).open(newline="") as g:
            rd=csv.reader(g);next(rd);w.writerows(rd)
print("COLLECTED",json.dumps(entry,ensure_ascii=False),flush=True)
