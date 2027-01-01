"""v2 inputs: signals for 35 BAs x 2019-2025 and seven GPU traces (adds Microsoft Philly)."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import os, sys, pandas as pd, numpy as np
sys.path.insert(0,ROOT+"/code")
import prep as P1
O=ROOT+"/out_v2/"
T0S={2019:"2019-04-03",2020:"2020-04-01",2021:"2021-04-07",2022:"2022-04-06",2023:"2023-04-05",2024:"2024-04-03",2025:"2025-04-02"}  # Wednesdays
H=24*215
_S=None
def _load():
    global _S
    if _S is None:
        s=pd.read_parquet(O+"signals.parquet",columns=["ba","lt","aef","mef_D","mef_SE"])
        fc=O+"forecast_ml.parquet"
        if os.path.exists(fc):
            f=pd.read_parquet(fc); s=s.merge(f,on=["ba","lt"],how="left")
        else: s["aef_ml"]=np.nan
        lg=O+"signals_lag.parquet"
        if os.path.exists(lg): s=s.merge(pd.read_parquet(lg),on=["ba","lt"],how="left")
        _S=s
    return _S
def signals(year):
    T0=pd.Timestamp(T0S[year]); s=_load()
    idx=pd.date_range(T0-pd.Timedelta(days=8),periods=H+24*8,freq="h")
    s=s[(s["lt"]>=idx[0])&(s["lt"]<=idx[-1])]
    out={}
    for ba,g in s.groupby("ba"):
        LC=[c for c in ["mef_SE_lag","mef_D_lag","mef_SE_lag3","mef_D_lag3"] if c in g]
        g=g.groupby("lt")[["aef","mef_D","mef_SE","aef_ml"]+LC].mean().reindex(idx)
        g[["aef","mef_D","mef_SE"]]=g[["aef","mef_D","mef_SE"]].interpolate(limit=3).ffill().bfill()
        k=24*8
        out[ba]={c:np.clip(g[c].values[k:],0,None) for c in ["aef","mef_D","mef_SE"]}
        out[ba]["aef_fc"]=g["aef"].values[k-24:-24]          # day-ahead persistence
        out[ba]["aef_wk"]=g["aef"].values[k-168:-168]        # weekly seasonal naive
        ml=g["aef_ml"].values[k:]
        out[ba]["aef_ml"]=np.where(np.isnan(ml),out[ba]["aef_fc"],ml)  # learned day-ahead forecast
        for c in LC: out[ba][c]=np.clip(g[c].interpolate(limit=3).ffill().bfill().values[k:],0,None)
        out[ba]["_idx"]=idx[k:]
    return out
def philly():
    """Microsoft Philly (ATC'19) DNN-training trace, 2,490 GPUs. Window starts Wed 2017-09-27
    (jobs submitted earlier are dropped), ends 2017-12-22. Duration = sum of attempt run times."""
    d=pd.read_parquet(O+"philly_jobs.parquet")
    t0=pd.Timestamp("2017-09-27"); t1=pd.Timestamp("2017-12-22")
    d=d[(d["sub"]>=t0)&(d["sub"]<t1)]
    sub=(d["sub"]-t0).dt.total_seconds().values/3600; o=np.argsort(sub,kind="stable")
    return dict(sub=sub[o],dur=d.dur.values[o].astype(float),gpus=d.gpus.values[o].astype(float),cap=2490,
                end=(t1-t0).total_seconds()/3600,hp=np.zeros(len(o),bool))
helios=P1.helios; alibaba=P1.alibaba; supercloud=P1.supercloud
