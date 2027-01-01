"""Learned day-ahead AEF forecast (realistic operator forecast).
For each BA and audit year: gradient-boosted trees trained on the 365 days before the
window start (strictly out of sample), features known by the end of the previous day:
AEF at the same hour yesterday and a week ago, yesterday's mean and last-hour AEF,
yesterday's wind and solar share at that hour, EIA-930 day-ahead demand forecast for the
target hour (absolute and relative to yesterday's mean demand), hour, weekday, season."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import pandas as pd, numpy as np, json, pyarrow.dataset as ds
from sklearn.ensemble import HistGradientBoostingRegressor
from multiprocessing import Pool
from bas import TZ
import prep2
D=ROOT+"/data/grid/"; O=ROOT+"/out_v2/"
EF={"coal":0.995,"gas":0.440,"oil":0.840}
def raw(ba):
    f=(ds.field("balancing_authority_code_eia")==ba)&(ds.field("datetime_utc")>=pd.Timestamp("2017-12-25"))&(ds.field("datetime_utc")<pd.Timestamp("2026-01-02"))
    g=ds.dataset(D+"core_eia930__hourly_net_generation_by_energy_source.parquet").to_table(
        columns=["datetime_utc","generation_energy_source","net_generation_adjusted_mwh"],filter=f).to_pandas()
    g["src"]=g.generation_energy_source.astype(str).replace({"solar_w_integrated_battery_storage":"solar","solar_wo_integrated_battery_storage":"solar","wind_w_integrated_battery_storage":"wind","wind_wo_integrated_battery_storage":"wind","hydro_excluding_pumped_storage":"hydro"})
    g=g[~g.src.isin(["battery_storage","pumped_storage","other_energy_storage","unknown_energy_storage"])]
    pv=g.pivot_table(index="datetime_utc",columns="src",values="net_generation_adjusted_mwh",aggfunc="sum").fillna(0).clip(lower=0)
    for k in ["coal","gas","oil","wind","solar"]:
        if k not in pv: pv[k]=0.0
    co2=sum(pv[k]*v for k,v in EF.items()); gen=pv.sum(axis=1)
    o=ds.dataset(D+"core_eia930__hourly_operations.parquet").to_table(
        columns=["datetime_utc","demand_adjusted_mwh","demand_forecast_mwh"],filter=f).to_pandas().set_index("datetime_utc")
    d=pd.DataFrame(dict(aef=co2/gen.replace(0,np.nan),ws=(pv.wind+pv.solar)/gen.replace(0,np.nan))).join(o,how="left")
    d.index=d.index.tz_localize("UTC").tz_convert(TZ[ba]).tz_localize(None)
    d=d[~d.index.duplicated()]
    idx=pd.date_range(d.index.min().ceil("D"),d.index.max().floor("D"),freq="h")
    return d.reindex(idx).interpolate(limit=3)
def feats(d):
    day=d.index.normalize(); hr=d.index.hour
    A=d.aef.values.reshape(-1,24) if len(d)%24==0 else None
    X=pd.DataFrame(index=d.index)
    X["aef_d1"]=d.aef.shift(24); X["aef_d7"]=d.aef.shift(168); X["ws_d1"]=d.ws.shift(24)
    dm=d.aef.groupby(day).transform("mean"); X["aef_mean_d1"]=dm.shift(24)
    last=d.aef[d.index.hour==23]; last.index=last.index.normalize()+pd.Timedelta(days=1)
    X["aef_last"]=pd.Series(day,index=d.index).map(last).values
    X["df"]=d.demand_forecast_mwh
    dem=d.demand_adjusted_mwh.groupby(day).transform("mean").shift(24); X["df_rel"]=d.demand_forecast_mwh/dem
    X["hour"]=hr; X["dow"]=d.index.dayofweek; X["doy_s"]=np.sin(2*np.pi*d.index.dayofyear/365.25); X["doy_c"]=np.cos(2*np.pi*d.index.dayofyear/365.25)
    return X
def one(ba):
    d=raw(ba); X=feats(d); y=d.aef; out=[]; ev=[]
    for yr,t0 in prep2.T0S.items():
        T0=pd.Timestamp(t0); T1=T0+pd.Timedelta(days=222)
        tr=(X.index>=T0-pd.Timedelta(days=365))&(X.index<T0)&y.notna().values
        te=(X.index>=T0-pd.Timedelta(days=8))&(X.index<T1)
        m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,random_state=0).fit(X[tr],y[tr])
        p=np.clip(m.predict(X[te]),0,None)
        out.append(pd.DataFrame(dict(ba=ba,lt=X.index[te],aef_ml=p)))
        w=(X.index[te]>=T0)&y[te].notna().values; yt=y[te][w].values
        for nm,pr in [("ml",p[w]),("persist",X.aef_d1[te][w].values),("weekly",X.aef_d7[te][w].values)]:
            ok=~np.isnan(pr)
            ev.append(dict(ba=ba,year=yr,model=nm,mape=np.mean(np.abs(pr[ok]-yt[ok])/yt[ok].clip(0.01)),
                           mae=np.mean(np.abs(pr[ok]-yt[ok])),
                           rank_corr=pd.Series(pr[ok]).corr(pd.Series(yt[ok]),method="spearman")))
    return pd.concat(out),pd.DataFrame(ev)
if __name__=="__main__":
    bas=json.load(open(O+"bas.json"))
    res=[one(b) for b in bas]
    f=pd.concat([r[0] for r in res]).drop_duplicates(["ba","lt"],keep="last")
    f.to_parquet(O+"forecast_ml.parquet"); e=pd.concat([r[1] for r in res]); e.to_csv(O+"forecast_eval.csv",index=False)
    print(e.groupby("model")[["mape","mae","rank_corr"]].median().round(3))
