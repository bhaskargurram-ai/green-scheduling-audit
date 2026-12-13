import os; ROOT=os.environ.get("GSA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import pandas as pd, numpy as np
O=ROOT+"/out/"; TR=ROOT+"/data/traces/"
T0S={2021:"2021-04-07",2022:"2022-04-06",2023:"2023-04-05",2024:"2024-04-03"}  # Wednesdays aligned with 2020-04-01 (Wednesday)
T0=pd.Timestamp(T0S[2023])
H=24*215
def signals(year=2023):
    T0=pd.Timestamp(T0S[year])
    s=pd.read_parquet(os.environ.get("SIGNALS_FILE",O+"signals.parquet"))
    s["ltn"]=s["lt"].dt.tz_localize(None)
    out={}
    idx=pd.date_range(T0-pd.Timedelta(days=2),periods=H+48,freq="h")
    for ba,g in s.groupby("ba"):
        g0=g
        g=g.groupby("ltn")[["aef","mef_D","mef_SE"]].mean().reindex(idx).interpolate(limit=3).ffill().bfill()
        out[ba]={k:np.clip(g[k].values[48:],0,None) for k in ["aef","mef_D","mef_SE"]}
        out[ba]["aef_fc"]=g["aef"].values[24:-24]   # day-ahead persistence forecast
        out[ba]["_idx"]=idx[48:]
    return out
def helios(c):
    h=pd.read_csv(f"{TR}helios/data/{c}/cluster_log.csv",parse_dates=["submit_time"])
    h=h[(h.gpu_num>0)&(h.submit_time>="2020-04-01")&(h.duration>0)]
    cap=int(pd.read_csv(f"{TR}helios/data/{c}/cluster_gpu_number.csv").total.median())
    sub=(h.submit_time-pd.Timestamp("2020-04-01")).dt.total_seconds().values/3600
    o=np.argsort(sub,kind="stable")
    return dict(sub=sub[o],dur=h.duration.values[o]/3600,gpus=h.gpu_num.values[o].astype(float),cap=cap,
                end=(pd.Timestamp("2020-09-28")-pd.Timestamp("2020-04-01")).total_seconds()/3600,hp=np.zeros(len(o),bool))
def alibaba():
    j=pd.read_csv(TR+"clusterdata/cluster-trace-v2026-spot-gpu/job_info_df.csv")
    n=pd.read_csv(TR+"clusterdata/cluster-trace-v2026-spot-gpu/node_info_df.csv")
    j=j[j.duration>0]
    sub=j.submit_time.values/3600; o=np.argsort(sub,kind="stable")
    return dict(sub=sub[o],dur=j.duration.values[o]/3600,gpus=(j.gpu_request*j.worker_num).values[o].astype(float),
                cap=int(n.gpu_capacity_num.sum()),end=184*24.0,hp=(j.job_type.values[o]=="HP"))
def supercloud():
    """MIT SuperCloud TX-GAIA (Lincoln Lab, Massachusetts) Slurm log, GPU jobs, 2021.
    Times converted to US/Eastern local time; window starts Wed 2021-04-07 (= T0S[2021])."""
    import re
    d=pd.read_csv(TR+"supercloud/slurm-log.csv",usecols=["tres_alloc","time_submit","time_start","time_end"])
    d["gpus"]=d.tres_alloc.map(lambda s: sum(map(int,re.findall(r"100[12]=(\d+)",str(s)))))
    d=d[(d.gpus>0)&(d.time_end>d.time_start)]
    ts=pd.to_datetime(d.time_submit,unit="s",utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    t0=pd.Timestamp("2021-04-07"); t1=pd.Timestamp("2021-10-01")
    keep=(ts>=t0)&(ts<t1); d=d[keep]; ts=ts[keep]
    sub=(ts-t0).dt.total_seconds().values/3600; dur=(d.time_end-d.time_start).values/3600
    o=np.argsort(sub,kind="stable")
    return dict(sub=sub[o],dur=dur[o].astype(float),gpus=d.gpus.values[o].astype(float),cap=448,
                end=(t1-t0).total_seconds()/3600,hp=np.zeros(len(o),bool))
