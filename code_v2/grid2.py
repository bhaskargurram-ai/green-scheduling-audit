"""v2 grid build: all qualifying BAs, 2019-2025 (EIA-930 via PUDL). Memory-lean."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import pandas as pd, numpy as np, pyarrow.dataset as ds, json
from bas import TZ, V1
D=ROOT+"/data/grid/"; O=ROOT+"/out_v2/"
import os; os.makedirs(O,exist_ok=True)
EF={"coal":0.995,"gas":0.440,"oil":0.840}
t0,t1=pd.Timestamp("2018-12-31"),pd.Timestamp("2026-01-02")
f=(ds.field("datetime_utc")>=t0)&(ds.field("datetime_utc")<t1)
g=ds.dataset(D+"core_eia930__hourly_net_generation_by_energy_source.parquet").to_table(
    columns=["balancing_authority_code_eia","datetime_utc","generation_energy_source","net_generation_adjusted_mwh"],filter=f).to_pandas()
g["ba"]=g.balancing_authority_code_eia.astype(str); g["src"]=g.generation_energy_source.astype(str)
g=g.drop(columns=["balancing_authority_code_eia","generation_energy_source"])
m={"solar_w_integrated_battery_storage":"solar","solar_wo_integrated_battery_storage":"solar","wind_w_integrated_battery_storage":"wind","wind_wo_integrated_battery_storage":"wind","hydro_excluding_pumped_storage":"hydro"}
g["src"]=g.src.replace(m)
g=g[~g.src.isin(["battery_storage","pumped_storage","other_energy_storage","unknown_energy_storage"])]
pv=g.pivot_table(index=["ba","datetime_utc"],columns="src",values="net_generation_adjusted_mwh",aggfunc="sum").fillna(0).clip(lower=0)
del g
for k in ["coal","gas","oil","wind","solar","nuclear","hydro"]:
    if k not in pv: pv[k]=0.0
pv["co2_t"]=sum(pv[k]*v for k,v in EF.items())
pv["gen"]=pv.drop(columns=["co2_t"]).sum(axis=1)
o=ds.dataset(D+"core_eia930__hourly_operations.parquet").to_table(
    columns=["balancing_authority_code_eia","datetime_utc","demand_adjusted_mwh","demand_forecast_mwh","net_generation_adjusted_mwh","interchange_adjusted_mwh"],filter=f).to_pandas()
o["ba"]=o.balancing_authority_code_eia.astype(str); o=o.drop(columns=["balancing_authority_code_eia","net_generation_adjusted_mwh"])
df=pv.join(o.set_index(["ba","datetime_utc"]),how="inner").reset_index().rename(columns={"datetime_utc":"t"})
df["aef"]=df.co2_t/df.gen.replace(0,np.nan)
# qualification (2019-2025 only)
w=df[(df.t>="2019-01-01")&(df.t<"2026-01-01")]
nh=len(pd.date_range("2019-01-01","2025-12-31 23:00",freq="h"))
q=w.groupby("ba").agg(n=("t","nunique"),gen=("gen","mean"),co2=("co2_t","sum"),g=("gen","sum"),
    dem=("demand_adjusted_mwh",lambda s:(s>0).mean()),
    fos=("coal",lambda s:0.0))
fos=w.groupby("ba")[["coal","gas","oil"]].sum().sum(axis=1)/w.groupby("ba").gen.sum()
q["fos"]=fos; q["cover"]=q.n/nh
q["qual"]=(q.gen>=1000)&(q.fos>=0.15)&(q.dem>=0.95)&(q.cover>=0.95)
keep=sorted(set(q.index[q.qual])|set(V1))
q.loc[q.index.isin(keep)|(q.gen>=500)].sort_values("gen",ascending=False).round(3).to_csv(O+"ba_qualification.csv")
print(q.loc[keep].sort_values("gen",ascending=False).round(3).to_string())
missing=[b for b in keep if b not in TZ]; print("no TZ:",missing)
json.dump(keep,open(O+"bas.json","w"))
df[df.ba.isin(keep)].to_parquet(O+"grid_hourly.parquet")
print(len(keep),"BAs")
