"""Summaries for the v2 audit."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import pandas as pd, numpy as np, json, glob, sys
O=ROOT+"/out_v2/"
r=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else O+"res_main.csv")
key=["trace","ba","year"]
# data-quality exclusion (documented): PACW reports zero fossil generation from Aug 2022 (EIA-930 reporting break)
EXCL={("PACW",y) for y in (2022,2023,2024,2025)}
r=r[~r.apply(lambda x:(x.ba,x.year) in EXCL,axis=1)].copy()
b=r[r.policy=="fcfs"].set_index(key)
for acc in ["aef","mef_SE","mef_D"]:
    r[f"red_{acc}"]=100*(1-r[f"dyn_{acc}"].values/b.loc[pd.MultiIndex.from_frame(r[key]),f"dyn_{acc}"].values)
mi=pd.MultiIndex.from_frame(r[key])
r["dwait"]=r.wait_mean.values-b.loc[mi,"wait_mean"].values
r["dwait_inflex_p95"]=r.wait_inflex_p95.values-b.loc[mi,"wait_inflex_p95"].values
r=r[r.policy!="fcfs"].copy(); r["pol"]=r.policy+":"+r.dec
r["min_mef"]=r[["red_mef_SE","red_mef_D"]].min(axis=1)
r["min_any"]=r[["red_aef","red_mef_SE","red_mef_D"]].min(axis=1)
r["backfire"]=r.min_mef<0
r["backfire_any"]=r.min_any<0
r.to_csv(O+"red_main.csv",index=False)
order=["defer:aef_or","defer:aef_fc","defer:aef_wk","defer:aef_ml","interrupt:aef_fc","interrupt:aef_ml","defer:mef_SE","defer:mef_D",
       "gated:margin_0.1","gated:margin_0.1_ml","gated:consensus","gated:consensus_ml","gated:consensus_0.1"]
g=r.groupby("pol").agg(n=("ba","size"),aef=("red_aef","mean"),se=("red_mef_SE","mean"),d=("red_mef_D","mean"),
    aef_med=("red_aef","median"),se_med=("red_mef_SE","median"),
    backfire=("backfire","mean"),backfire_any=("backfire_any","mean"),worst=("min_any","min"),p05=("min_any",lambda s:s.quantile(0.05)),
    wait=("wait_mean","mean"),wait_inflex_p95=("wait_inflex_p95","mean")).reindex(order)
g["backfire"]*=100; g["backfire_any"]*=100
print(g.round(2).to_string()); g.to_csv(O+"S2_policy.csv")
# by year (trend)
y=r[r.pol.isin(["defer:aef_fc","interrupt:aef_fc","gated:consensus"])].groupby(["pol","year"]).backfire_any.mean().unstack()*100
print(y.round(0).to_string()); y.to_csv(O+"S2_year.csv")
# by trace
t=r[r.pol.isin(["defer:aef_fc","interrupt:aef_fc","gated:consensus"])].groupby(["pol","trace"]).agg(bf=("backfire_any","mean"),w=("min_any","min"),se=("red_mef_SE","mean"),aef=("red_aef","mean")).unstack(0)
print(t.round(2).to_string()); t.to_csv(O+"S2_trace.csv")
