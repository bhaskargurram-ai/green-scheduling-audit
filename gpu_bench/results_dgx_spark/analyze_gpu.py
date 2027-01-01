"""Measured GPU power and suspend/resume cost on three DGX Spark (GB10) units.
Restore time is recomputed from logged events: from process start to the first tick at which
throughput over the preceding >=5 s (or the last two ticks if fewer) reaches 95% of the steady rate."""
import json, glob, numpy as np, pandas as pd
rows=[]; idle=[]
for d in sorted(glob.glob("unit*")):
    host=d.split("/")[-1]; ph=json.load(open(d+"/phases.json"))
    ps=pd.read_csv(d+"/power_samples.csv.gz"); ps=ps[(ps.src=="smi")&(ps.key=="power_w")]
    ps["v"]=pd.to_numeric(ps.value,errors="coerce"); ps=ps.dropna(subset=["v"]); T=ps.t.values; V=ps.v.values
    def E(t0,t1):
        m=(T>=t0)&(T<=t1)
        if m.sum()<2: return np.nan,np.nan
        e=np.trapezoid(V[m],T[m]); return e, e/(T[m][-1]-T[m][0])
    P={ }
    for p in ph["phases"]:
        if p["phase"] in ("idle","gap","gap2"): idle.append(dict(host=host,w=E(p["t0"]+2,p["t1"])[1]))
    steady={(p["wl"],p["rep"]):p for p in ph["phases"] if p["phase"]=="steady"}
    ck={(p["wl"],p["rep"]):p for p in ph["phases"] if p["phase"]=="ckpt"}
    rest=[pr for pr in ph["procs"] if "restore" in pr["cmd"]]
    for pr in rest:
        wl=pr["cmd"][pr["cmd"].index("--wl")+1]; tr=float(pr["cmd"][pr["cmd"].index("--target_rate")+1])
        ev=pr["events"]; g={e["e"]:e for e in ev}; ticks=[(e["t"],e["n"]) for e in ev if e["e"]=="tick"]
        t0=g["proc_start"]["t"]; tr0=g["run_start"]["t"]; tend=None
        for i,(t,n) in enumerate(ticks):
            w=[x for x in ticks[:i+1] if x[0]>=t-5.0]
            if len(w)<2: w=ticks[max(0,i-1):i+1]
            if len(w)>1 and t-tr0>5.0 and (w[-1][1]-w[0][1])/(w[-1][0]-w[0][0])>=0.95*tr: tend=t; break
        # rep index: match by order within workload
        rows.append(dict(host=host,wl=wl,t_launch=t0,t_loaded=g["loaded"]["t"]-t0,t_restore=(tend-t0) if tend else np.nan,
                         e_restore=E(t0,tend)[0] if tend else np.nan))
    R=pd.DataFrame([r for r in rows if r["host"]==host])
    for wl in R.wl.unique():
        reps=sorted([k for k in steady if k[0]==wl],key=lambda k:k[1]); rr=R[R.wl==wl].sort_values("t_launch")
        for (k,(_,x)) in zip(reps,rr.iterrows()):
            s=steady[k]; c=ck[k]; es,ps_=E(s["t0"],s["t1"]); ec,pc=E(c["t0"],c["t1"])
            i=[j for j,r in enumerate(rows) if r["host"]==host and r["wl"]==wl and r["t_launch"]==x.t_launch][0]
            rows[i].update(rep=k[1],p_steady=ps_,steps_per_s=s["steps_per_s"],t_ckpt=c["t1"]-c["t0"],e_ckpt=ec,ckpt_gb=c["bytes"]/1e9)
D=pd.DataFrame(rows); I=pd.DataFrame(idle)
D["ovh_s_equiv"]=(D.e_ckpt+D.e_restore)/D.p_steady       # steady-power-seconds of energy per interruption
D["ovh_s_wall"]=D.t_ckpt+D.t_restore
D.to_csv("gpu_measurements.csv",index=False); I.to_csv("gpu_idle.csv",index=False)
idle_host=I.groupby("host").w.median()
print("idle W by host", idle_host.round(1).to_dict())
S=D.groupby(["wl","host"]).agg(p=("p_steady","mean"),sps=("steps_per_s","mean"),ck=("t_ckpt","mean"),rs=("t_restore","mean"),
    ld=("t_loaded","mean"),ovh=("ovh_s_wall","mean"),ovhE=("ovh_s_equiv","mean"),gb=("ckpt_gb","mean"),n=("rep","count")).round(2)
print(S.to_string())
W=D.groupby("wl").agg(p=("p_steady","mean"),p_sd=("p_steady","std"),ck=("t_ckpt","mean"),ck_max=("t_ckpt","max"),rs=("t_restore","mean"),rs_max=("t_restore","max"),
    ovh=("ovh_s_wall","mean"),ovh_max=("ovh_s_wall","max"),ovhE=("ovh_s_equiv","mean"),gb=("ckpt_gb","mean"),n=("rep","count"))
W["idle_ratio"]=idle_host.mean()/W.p
print(W.round(3).to_string()); W.to_csv("gpu_summary_by_workload.csv")
print("idle/busy ratio range", (I.w.median()/D.p_steady).describe().round(3).to_dict())
# ---- lost time on resume and full pause cost
lost=[]
for d in sorted(glob.glob("unit*")):
    host=d.split("/")[-1]; ph=json.load(open(d+"/phases.json"))
    runs=[pr for pr in ph["procs"] if "run" in pr["cmd"] and "restore" not in pr["cmd"]]
    rests=[pr for pr in ph["procs"] if "restore" in pr["cmd"]]
    for a,b in zip(runs,rests):
        wl=b["cmd"][b["cmd"].index("--wl")+1]; tr=float(b["cmd"][b["cmd"].index("--target_rate")+1])
        ga={e["e"]:e for e in a["events"]}; ev=b["events"]; t0=ev[0]["t"]
        ticks=[(e["t"],e["n"]) for e in ev if e["e"]=="tick"]
        # lost time = elapsed - steps/steady_rate, evaluated at the last tick (steady reached or timeout)
        t,n=ticks[-1]; lt=(t-t0)-n/tr
        lost.append(dict(host=host,wl=wl,pause_s=a["t_exit"]-ga["ckpt_start"]["t"],lost_resume_s=lt,launch_to_run_s=[e for e in ev if e["e"]=="run_start"][0]["t"]-t0))
L=pd.DataFrame(lost); L.to_csv("gpu_lost.csv",index=False)
L["total_s"]=L.pause_s+L.lost_resume_s
print(L.groupby("wl")[["pause_s","lost_resume_s","total_s","launch_to_run_s"]].agg(["min","max","mean"]).round(1).to_string())
