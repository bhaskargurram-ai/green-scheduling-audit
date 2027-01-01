"""Extract (submit, duration, GPUs) for each Microsoft Philly job with at least one completed attempt.
Duration = sum of attempt run times; GPUs = GPUs of the first attempt."""
import json, pandas as pd
from datetime import datetime
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
P=lambda s: datetime.strptime(s,"%Y-%m-%d %H:%M:%S") if s and s!="None" else None
J=json.load(open(ROOT+"/data/traces/philly-traces/trace-data/cluster_job_log")); rows=[]
for j in J:
    at=[(P(a.get("start_time")),P(a.get("end_time")),a) for a in j["attempts"]]
    at=[x for x in at if x[0] and x[1]]
    if not at or not P(j["submitted_time"]): continue
    rows.append((P(j["submitted_time"]),sum((e-s).total_seconds() for s,e,_ in at)/3600,
                 sum(len(d["gpus"]) for d in at[0][2]["detail"]),j["status"]))
d=pd.DataFrame(rows,columns=["sub","dur","gpus","status"]); d=d[(d.dur>0)&(d.gpus>0)]
d.to_parquet(ROOT+"/out_v2/philly_jobs.parquet"); print(len(d))
