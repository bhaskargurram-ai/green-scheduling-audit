"""v2 audit runner: 7 traces x 35 BAs x 2019-2025, forecast variants, measured-power sensitivity."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
import os,sys,time,json,numpy as np,pandas as pd
sys.path.insert(0,ROOT+"/code"); sys.path.insert(0,ROOT+"/code_v2")
import prep2 as P
from sim import simulate, simulate_gated, account
from multiprocessing import Pool
P_BUSY=float(os.environ.get("P_BUSY",0.40)); P_IDLE=float(os.environ.get("P_IDLE",0.10)); PUE=1.2
OVH=float(os.environ.get("OVH",0.1))
BAS=json.load(open(ROOT+"/out_v2/bas.json"))
TRN=["Venus","Earth","Saturn","Uranus","Alibaba","SuperCloud","Philly"]
TRS=None; SC={}
def traces():
    global TRS
    if TRS is None:
        TRS={c:P.helios(c) for c in ["Venus","Earth","Saturn","Uranus"]}
        TRS["Alibaba"]=P.alibaba(); TRS["SuperCloud"]=P.supercloud(); TRS["Philly"]=P.philly()
    return TRS
def getS(y):
    if y not in SC: SC.clear(); SC[y]=P.signals(y)
    return SC[y]
def flexmask(name,tr):
    return (~tr["hp"]) if name=="Alibaba" else (tr["dur"]>=1.0)
def job(a):
    name,ba,pol,dec,W,year,ovh=a
    S=getS(year); tr=traces()[name]; C=float(tr["cap"]); flex=flexmask(name,tr); T=P.H
    if pol=="fcfs":
        out=simulate(tr["sub"],tr["dur"],tr["gpus"],flex,C,S[ba]["aef"],0,0.0,ovh,T)
    elif pol=="gated":
        fc=S[ba]["aef_ml"] if dec.endswith("_ml") else S[ba]["aef_fc"]; d0=dec.replace("_ml","")
        sfx="_lag3" if "_lag3" in d0 else ("_lag" if "_lag" in d0 else ""); d0=d0.replace("_lag3","").replace("_lag","")
        if d0.startswith("margin_"): sig=np.stack([fc]); delta=float(d0.split("_")[1])
        elif d0.startswith("pair_"): sig=np.stack([fc,S[ba]["mef_SE"]]); delta=float(d0.split("_")[1])
        else:
            sig=np.stack([fc,S[ba]["mef_SE"+sfx],S[ba]["mef_D"+sfx]]); delta=float(d0.split("_")[1]) if "_" in d0 else 0.0
        out=simulate_gated(tr["sub"],tr["dur"],tr["gpus"],flex,C,sig,delta,float(W),T)
    else:
        sigd={"aef_or":S[ba]["aef"],"aef_fc":S[ba]["aef_fc"],"aef_wk":S[ba]["aef_wk"],"aef_ml":S[ba]["aef_ml"],
              "mef_SE":S[ba]["mef_SE"],"mef_D":S[ba]["mef_D"],
              "mef_SE_lag":S[ba].get("mef_SE_lag"),"mef_D_lag":S[ba].get("mef_D_lag")}[dec]
        out=simulate(tr["sub"],tr["dur"],tr["gpus"],flex,C,sigd,{"defer":1,"interrupt":2}[pol],float(W),ovh,T)
    occ,st,fi,ns=out; t1=int(tr["end"])+24*7; ok=st>=0
    wait=(st-tr["sub"])[ok]; inflex=(~flex)[ok]
    r=dict(trace=name,ba=ba,policy=pol,dec=dec,W=W,year=year,ovh=ovh,placed=ok.mean(),wait_mean=wait.mean(),
           wait_p95=np.percentile(wait,95),wait_inflex_p95=np.percentile(wait[inflex],95) if inflex.any() else np.nan,
           segs_mean=ns[ok&flex].mean() if (ok&flex).any() else 1.0,gpuh=occ[:t1].sum())
    for acc in ["aef","mef_SE","mef_D"]:
        dyn,idl,ej,ei=account(occ,C,S[ba][acc],P_BUSY,P_IDLE,PUE,0,t1)
        r[f"dyn_{acc}"]=dyn; r[f"idle_{acc}"]=idl
    r["e_job"]=ej; r["e_idle"]=ei
    return r
POL=[("fcfs","none"),("defer","aef_or"),("defer","aef_fc"),("defer","aef_wk"),("defer","aef_ml"),
     ("interrupt","aef_fc"),("interrupt","aef_ml"),("defer","mef_SE"),("defer","mef_D"),
     ("gated","consensus"),("gated","consensus_ml"),("gated","consensus_0.1"),("gated","margin_0.1"),("gated","margin_0.1_ml")]
if __name__=="__main__":
    exp=sys.argv[1]; years=[int(y) for y in sys.argv[2].split(",")] if len(sys.argv)>2 else P.T0S.keys()
    cfg=[]
    if exp=="main":
        for y in years:
            for name in TRN:
                for ba in BAS:
                    for pol,dec in POL: cfg.append((name,ba,pol,dec,24,y,OVH))
    elif exp=="lag":   # decision MEFs fitted on the previous year only (no look-ahead)
        LAGPOL=[("fcfs","none"),("gated","consensus_lag"),("gated","consensus_lag_ml"),("gated","consensus_lag_0.1"),
                ("defer","mef_SE_lag"),("defer","mef_D_lag")]
        if os.environ.get("LAG3"): LAGPOL=[("fcfs","none"),("gated","consensus_lag3"),("gated","consensus_lag3_ml")]
        for y in years:
            for name in TRN:
                for ba in BAS:
                    for pol,dec in LAGPOL: cfg.append((name,ba,pol,dec,24,y,OVH))
    elif exp=="ovh":   # measured-overhead sensitivity (suspend-resume)
        for y in years:
            for name in TRN:
                for ba in BAS:
                    cfg.append((name,ba,"fcfs","none",0,y,OVH))
                    for o in json.loads(os.environ.get("OVHS","[0.0,0.01,0.1]")):
                        cfg.append((name,ba,"interrupt","aef_fc",24,y,o))
    t=time.time(); res=[]
    # group by year so each worker loads one year's signals at a time
    with Pool(int(os.environ.get("NP",4))) as p:
        for r in p.imap(job,cfg,chunksize=8): res.append(r)
    tag=os.environ.get("OUTTAG","")
    pd.DataFrame(res).to_csv(f"{ROOT}/out_v2/res_{exp}_{'_'.join(map(str,years))}{tag}.csv",index=False)
    print(exp,len(cfg),"runs",round(time.time()-t),"s")
