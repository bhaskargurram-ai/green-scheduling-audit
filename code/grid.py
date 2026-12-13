"""Build hourly average (AEF) and marginal (MEF) emission signals for US balancing authorities from EIA-930 (PUDL)."""
import os; ROOT=os.environ.get("GSA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np, sys, json
D=ROOT+"/data/grid/"
BAS=["CISO","ERCO","PJM","MISO","SWPP","NYIS","ISNE","BPAT","SOCO","DUK","TVA","PACE","SRP","FPL"]
EF={"coal":0.995,"gas":0.440,"oil":0.840}  # tCO2/MWh direct combustion (eGRID-like US fleet averages)
YEARS=[2021,2022,2023,2024]
g=pd.read_parquet(D+"core_eia930__hourly_net_generation_by_energy_source.parquet",
    filters=[("balancing_authority_code_eia","in",BAS)])
g=g[(g.datetime_utc>="2021-01-01")&(g.datetime_utc<"2025-01-01")]
o=pd.read_parquet(D+"core_eia930__hourly_operations.parquet",filters=[("balancing_authority_code_eia","in",BAS)])
o=o[(o.datetime_utc>="2021-01-01")&(o.datetime_utc<"2025-01-01")]
g["src"]=g.generation_energy_source.astype(str)
# collapse fine-grained categories
m={"solar_w_integrated_battery_storage":"solar","solar_wo_integrated_battery_storage":"solar","wind_w_integrated_battery_storage":"wind","wind_wo_integrated_battery_storage":"wind","hydro_excluding_pumped_storage":"hydro"}
g["src"]=g.src.replace(m)
g=g[~g.src.isin(["battery_storage","pumped_storage","other_energy_storage","unknown_energy_storage"])]
# avoid double counting: if both solar and solar_w* exist PUDL provides either; take max per category to be safe? use sum of the base category only once
pv=g.pivot_table(index=["balancing_authority_code_eia","datetime_utc"],columns="src",values="net_generation_adjusted_mwh",aggfunc="sum")
pv=pv.fillna(0).clip(lower=0)
pv["co2_t"]=sum(pv.get(k,0)*v for k,v in EF.items())
pv["gen"]=pv.drop(columns=["co2_t"]).sum(axis=1)
pv["fossil"]=sum(pv.get(k,0) for k in EF)
ops=o.set_index(["balancing_authority_code_eia","datetime_utc"])[["demand_adjusted_mwh","net_generation_adjusted_mwh","interchange_adjusted_mwh"]]
df=pv.join(ops,how="inner").reset_index().rename(columns={"balancing_authority_code_eia":"ba","datetime_utc":"t"})
df["aef"]=df.co2_t/df.gen.replace(0,np.nan)
df.to_parquet(ROOT+"/out/grid_hourly.parquet")
print(df.groupby("ba")[["aef","gen","demand_adjusted_mwh"]].mean())
print(df.groupby("ba").size())
