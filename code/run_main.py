import os; ROOT=os.environ.get("GSA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os,sys,time,itertools,numpy as np,pandas as pd
sys.path.insert(0,ROOT+"/code")
from prep import *; from sim import simulate, simulate_gated, account
from multiprocessing import Pool
P_BUSY,P_IDLE,PUE,OVH=0.40,0.10,1.2,0.1
BAS=["CISO","ERCO","PJM","MISO","SWPP","NYIS","ISNE","BPAT","SOCO","DUK","TVA","PACE","SRP","FPL"]
SC={}
def getS(y):
    if y not in SC: SC[y]=signals(y)
    return SC[y]
S=getS(2023)
TRS={c:helios(c) for c in ["Venus","Earth","Saturn","Uranus"]}; TRS["Alibaba"]=alibaba(); TRS["SuperCloud"]=supercloud()
def flexmask(name,tr,frac=1.0,seed=0):
    f=(~tr["hp"]) if name=="Alibaba" else (tr["dur"]>=1.0)
    if frac<1.0:
        r=np.random.default_rng(seed).random(len(f)); f=f&(r<frac)
    return f
def metrics(name,tr,occ,st,fi,ns,ba,flex,extra):
    t1=int(tr["end"])+24*7; rows=[]
    ok=st>=0; wait=(st-tr["sub"])[ok]; inflex=(~flex)[ok]
    jct=(fi-tr["sub"])[ok]
    base=dict(trace=name,ba=ba,placed=ok.mean(),wait_mean=wait.mean(),wait_p95=np.percentile(wait,95),
              wait_inflex_mean=wait[inflex].mean() if inflex.any() else np.nan,
              wait_inflex_p95=np.percentile(wait[inflex],95) if inflex.any() else np.nan,
              jct_flex_mean=jct[~inflex].mean(), segs_mean=ns[ok&flex].mean() if (ok&flex).any() else 1.0,
              gpuh=occ[:t1].sum(),**extra)
    for acc in ["aef","mef_SE","mef_D"]:
        dyn,idl,ej,ei=account(occ,tr["cap"],S[ba][acc],P_BUSY,P_IDLE,PUE,0,t1)
        base[f"dyn_{acc}"]=dyn; base[f"idle_{acc}"]=idl
    base["e_job"]=ej; base["e_idle"]=ei
    return base
def job(args):
    global S
    name,ba,pol,dec,W,frac,capf,ovh=args[:8]
    year=args[8] if len(args)>8 else 2023
    S=getS(year)
    tr=TRS[name]; C=float(tr["cap"]*capf); flex=flexmask(name,tr,frac); T=H
    extra=dict(policy=pol,dec=dec,W=W,frac=frac,capf=capf,ovh=ovh,year=year)
    if pol=="fcfs":
        out=simulate(tr["sub"],tr["dur"],tr["gpus"],flex,C,S[ba]["aef"],0,0.0,ovh,T)
    elif pol=="gated":
        if dec.startswith("margin_"):      # single-signal AEF-forecast deferral with a margin
            sig=np.stack([S[ba]["aef_fc"]]); delta=float(dec.split("_")[1])
        elif dec.startswith("pair_"):      # AEF forecast + MEF-SE agreement only
            sig=np.stack([S[ba]["aef_fc"],S[ba]["mef_SE"]]); delta=float(dec.split("_")[1])
        else:
            sig=np.stack([S[ba]["aef_fc"],S[ba]["mef_SE"],S[ba]["mef_D"]])
            delta=float(dec.split("_")[1]) if dec.startswith("consensus_") else 0.0
        out=simulate_gated(tr["sub"],tr["dur"],tr["gpus"],flex,C,sig,delta,float(W),T)
    else:
        sigd={"aef_or":S[ba]["aef"],"aef_fc":S[ba]["aef_fc"],"mef_SE":S[ba]["mef_SE"],"mef_D":S[ba]["mef_D"]}[dec]
        out=simulate(tr["sub"],tr["dur"],tr["gpus"],flex,C,sigd,{"defer":1,"interrupt":2}[pol],float(W),ovh,T)
    trc=dict(tr); trc["cap"]=C
    return metrics(name,trc,*out,ba,flex,extra)
if __name__=="__main__":
    exp=sys.argv[1]; cfg=[]
    if exp=="main":
        for name in TRS:
            for ba in BAS:
                cfg.append((name,ba,"fcfs","none",0,1.0,1.0,OVH))
                for pol in ["defer","interrupt"]:
                    for dec in ["aef_or","aef_fc","mef_SE","mef_D"]:
                        cfg.append((name,ba,pol,dec,24,1.0,1.0,OVH))
                cfg.append((name,ba,"gated","consensus",24,1.0,1.0,OVH))
    elif exp=="capacity":
        for name in ["Venus","Saturn","Alibaba"]:
            for ba in ["CISO","ERCO","PJM","MISO"]:
                for capf in [0.9,1.0,1.1,1.25,1.5,2.0]:
                    cfg.append((name,ba,"fcfs","none",0,1.0,capf,OVH))
                    for pol,dec in [("defer","aef_fc"),("interrupt","aef_fc"),("defer","mef_SE"),("gated","consensus")]:
                        cfg.append((name,ba,pol,dec,24,1.0,capf,OVH))
    elif exp=="window":
        for name in ["Venus","Saturn"]:
            for ba in ["CISO","ERCO","PJM","MISO"]:
                for W in [2,6,12,24,48,72]:
                    for pol,dec in [("defer","aef_fc"),("interrupt","aef_fc"),("defer","mef_SE"),("gated","consensus")]:
                        cfg.append((name,ba,pol,dec,W,1.0,1.0,OVH))
                cfg.append((name,ba,"fcfs","none",0,1.0,1.0,OVH))
    elif exp=="overhead":
        for name in ["Venus","Saturn"]:
            for ba in ["CISO","ERCO","PJM","MISO"]:
                cfg.append((name,ba,"fcfs","none",0,1.0,1.0,OVH))
                for ovh in [0.0,0.05,0.1,0.25,0.5,1.0]:
                    cfg.append((name,ba,"interrupt","aef_fc",24,1.0,1.0,ovh))
    elif exp=="years":
        for year in [2021,2022,2023,2024]:
            for name in TRS:
                for ba in BAS:
                    cfg.append((name,ba,"fcfs","none",0,1.0,1.0,OVH,year))
                    for pol,dec in [("defer","aef_or"),("defer","aef_fc"),("interrupt","aef_fc"),("defer","mef_SE"),("defer","mef_D"),("gated","consensus")]:
                        cfg.append((name,ba,pol,dec,24,1.0,1.0,OVH,year))
    elif exp=="gate":
        for year in [2021,2022,2023,2024]:
            for name in ["Venus","Earth","Saturn","Uranus","Alibaba"]:
                for ba in BAS:
                    cfg.append((name,ba,"fcfs","none",0,1.0,1.0,OVH,year))
                    for dl in [0.0,0.02,0.05,0.1,0.2]:
                        cfg.append((name,ba,"gated",f"consensus_{dl}",24,1.0,1.0,OVH,year))
    elif exp=="ideal":
        for name in ["Venus","Earth","Saturn","Uranus"]:
            for ba in BAS:
                for capf in [2.0,10.0]:
                    cfg.append((name,ba,"fcfs","none",0,1.0,capf,OVH))
                    for pol in ["defer","interrupt"]:
                        cfg.append((name,ba,pol,"aef_or",24,1.0,capf,OVH))
    elif exp=="baselines":
        for name in ["Venus","Earth","Saturn","Uranus"]:
            for ba in BAS:
                cfg.append((name,ba,"fcfs","none",0,1.0,1.0,OVH))
                for dl in [0.0,0.05,0.1,0.2]:
                    cfg.append((name,ba,"gated",f"margin_{dl}",24,1.0,1.0,OVH))
                for dl in [0.0,0.1]:
                    cfg.append((name,ba,"gated",f"pair_{dl}",24,1.0,1.0,OVH))
                    cfg.append((name,ba,"gated",f"consensus_{dl}",24,1.0,1.0,OVH))
    elif exp=="sens":
        for name in ["Venus","Earth","Saturn","Uranus"]:
            for ba in BAS:
                cfg.append((name,ba,"fcfs","none",0,1.0,1.0,OVH))
                for pol,dec in [("defer","aef_fc"),("interrupt","aef_fc"),("defer","mef_SE"),("defer","mef_D"),("gated","consensus")]:
                    cfg.append((name,ba,pol,dec,24,1.0,1.0,OVH))
    elif exp=="sc":
        for year in [2021,2022,2023,2024]:
            for ba in BAS:
                cfg.append(("SuperCloud",ba,"fcfs","none",0,1.0,1.0,OVH,year))
                for pol,dec in [("defer","aef_or"),("defer","aef_fc"),("interrupt","aef_fc"),("defer","mef_SE"),("defer","mef_D"),("gated","consensus"),("gated","consensus_0.1"),("gated","margin_0.1")]:
                    cfg.append(("SuperCloud",ba,pol,dec,24,1.0,1.0,OVH,year))
    elif exp=="flexfrac":
        for name in ["Venus","Saturn"]:
            for ba in ["CISO","ERCO","PJM","MISO"]:
                cfg.append((name,ba,"fcfs","none",0,1.0,1.0,OVH))
                for frac in [0.1,0.25,0.5,0.75,1.0]:
                    for pol,dec in [("defer","aef_fc"),("interrupt","aef_fc")]:
                        cfg.append((name,ba,pol,dec,24,frac,1.0,OVH))
    t=time.time()
    with Pool(4) as p: res=p.map(job,cfg,chunksize=1)
    pd.DataFrame(res).to_csv(ROOT+f"/out/res_{exp}{os.environ.get('OUTTAG','')}.csv",index=False)
    print(exp,len(cfg),"runs",round(time.time()-t),"s")
