import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import pandas as pd, numpy as np
O=ROOT+"/out_v2/"; P=ROOT+"/paper/"
r=pd.read_csv(O+"red_main.csv")
f=lambda v:f"{v:+.2f}"
rows=[("defer:aef_or","Defer, AEF oracle"),("defer:aef_fc","Defer, AEF persistence"),("defer:aef_wk","Defer, AEF weekly naive"),
      ("defer:aef_ml","Defer, AEF learned forecast"),("interrupt:aef_fc","Suspend--resume, AEF persistence"),("interrupt:aef_ml","Suspend--resume, AEF learned"),
      ("gated:margin_0.1","Margin-only AEF deferral ($\\delta$=0.1)"),("gated:margin_0.1_ml","Margin-only, learned AEF ($\\delta$=0.1)"),
      ("defer:mef_SE","Defer, MEF-SE"),("defer:mef_D","Defer, MEF-D"),
      ("gated:consensus","Agreement gate (this work)"),("gated:consensus_ml","Agreement gate, learned AEF"),("gated:consensus_0.1","Agreement gate, $\\delta$=0.1")]
n=r[r.pol=="defer:aef_fc"].shape[0]
L=[r"\begin{table*}[t]\centering\small",
 r"\caption{Main audit: mean job-energy emission reduction relative to FCFS over "+f"{n:,}"+r" cases (7 traces $\times$ 35 BAs $\times$ 7 grid years 2019--2025, less 28 excluded PACW cases; $W=24$\,h). ``Backfire'' is the share of cases with a negative reduction under MEF-SE or MEF-D, and under at least one of the three signals. ``Worst'' is the lowest reduction under any signal. Waits are hours added relative to FCFS (mean over all jobs; 95th percentile for inflexible jobs), averaged over cases.}\label{tab:main}",
 r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrrrr}\toprule",
 r" & \multicolumn{3}{c}{Reduction (\%)} & \multicolumn{2}{c}{Backfire share} & Worst & \multicolumn{2}{c}{Added wait (h)}\\\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){8-9}",
 r"Policy (decision signal) & AEF & MEF-SE & MEF-D & MEF & any & (\%) & mean & p95 infl.\\\midrule"]
for p,lab in rows:
    d=r[r.pol==p]
    L.append(f"{lab} & {f(d.red_aef.mean())} & {f(d.red_mef_SE.mean())} & {f(d.red_mef_D.mean())} & {100*d.backfire.mean():.1f}\\% & {100*d.backfire_any.mean():.1f}\\% & {d.min_any.min():.1f} & {d.dwait.mean():.1f} & {d.dwait_inflex_p95.mean():.1f}\\\\")
    if p in ("interrupt:aef_ml","gated:margin_0.1_ml","defer:mef_D"): L.append(r"\addlinespace")
L.append(r"\bottomrule\end{tabular}\end{adjustbox}\end{table*}")
open(P+"tab_main.tex","w").write("\n".join(L))
# by trace
tr=["Venus","Earth","Saturn","Uranus","Alibaba","SuperCloud","Philly"]
L=[r"\begin{table}[t]\centering\small",r"\caption{Results by trace (35 BAs $\times$ 7 years each; mean reduction under MEF-SE and share of cases that backfire under any signal).}\label{tab:trace}",
   r"\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lrrrrrr}\toprule",
   r" & \multicolumn{2}{c}{Defer, AEF pers.} & \multicolumn{2}{c}{Suspend--resume} & \multicolumn{2}{c}{Agreement gate}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
   r"Trace & MEF-SE & backfire & MEF-SE & backfire & MEF-SE & backfire\\\midrule"]
for t in tr:
    c=[]
    for p in ["defer:aef_fc","interrupt:aef_fc","gated:consensus"]:
        d=r[(r.trace==t)&(r.pol==p)]; c+= [f(d.red_mef_SE.mean()), f"{100*d.backfire_any.mean():.0f}\\%"]
    L.append(t+" & "+" & ".join(c)+r"\\")
L.append(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
open(P+"tab_trace.tex","w").write("\n".join(L))
# by year
yrs=list(range(2019,2026))
L=[r"\begin{table*}[t]\centering\scriptsize",r"\caption{Mean reduction (\%) under MEF-SE accounting and share of cases that backfire under any signal, by grid year (7 traces $\times$ 35 BAs).}\label{tab:years}",
   r"\setlength{\tabcolsep}{3pt}\begin{tabular}{l*{7}{r}*{7}{r}}\toprule",
   r" & \multicolumn{7}{c}{MEF-SE reduction (\%)} & \multicolumn{7}{c}{Backfire, any signal (\%)}\\\cmidrule(lr){2-8}\cmidrule(lr){9-15}",
   "Policy & "+" & ".join(map(str,yrs))+" & "+" & ".join(map(str,yrs))+r"\\\midrule"]
for p,lab in [rows[0],rows[1],rows[3],rows[4],rows[8],rows[10],rows[11]]:
    d=r[r.pol==p]; a=[f(d[d.year==y].red_mef_SE.mean()) for y in yrs]; b=[f"{100*d[d.year==y].backfire_any.mean():.0f}" for y in yrs]
    L.append(lab+" & "+" & ".join(a+b)+r"\\")
L.append(r"\bottomrule\end{tabular}\end{table*}")
open(P+"tab_years.tex","w").write("\n".join(L))
# forecasts + validation
e=pd.read_csv(O+"forecast_eval.csv"); e=e[~((e.ba=="PACW")&(e.year>=2022))]
h=pd.read_csv(O+"val_holdout.csv"); h=h[~((h.ba=="PACW")&(h.year>=2022))].replace([np.inf,-np.inf],np.nan).dropna()
a=pd.read_csv(O+"val_avert.csv").dropna(subset=["avert"])
L=[r"\begin{table}[t]\centering\small",r"\caption{Checks of the decision and accounting signals. Top: day-ahead AEF forecast accuracy over the audit windows (241 BA-years; medians). Middle: out-of-sample $R^2$ of hourly emission changes in year $y$ predicted from the MEF fitted on year $y-1$ versus $\Delta E_t=\AEF_t\,\Delta X_t$ (412 BA-year-estimator cases, 2020--2025). Bottom: ratio of our signals to EPA AVERT avoided-CO$_2$ rates, weighted by each BA's wind or solar output (14 BA-region pairs, 2019--2023, 118 cases; median and interquartile range).}\label{tab:checks}",
   r"\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{lrrr}\toprule",r"AEF forecast & MAPE & MAE (t/MWh) & Rank corr.\\\midrule"]
for m,lab in [("persist","Persistence (24 h)"),("weekly","Weekly naive (168 h)"),("ml","Learned (gradient boosting)")]:
    d=e[e.model==m]; L.append(f"{lab} & {100*d.mape.median():.1f}\\% & {d.mae.median():.3f} & {d.rank_corr.median():.2f}\\\\")
L+= [r"\midrule Hold-out prediction of $\Delta E_t$ & MEF $R^2$ & AEF $R^2$ & MEF better\\\midrule"]
for x,lab in [("SE","Dispatchable generation ($X$ for MEF-SE)"),("D","Demand ($X$ for MEF-D)")]:
    d=h[h.x==x]; L.append(f"{lab} & {d.r2_mef.median():.2f} & {d.r2_aef.median():.2f} & {100*(d.r2_mef>d.r2_aef).mean():.0f}\\%\\\\")
L+= [r"\midrule Ratio to EPA AVERT rate & median & IQR & \\\midrule"]
for c,lab in [("aef","AEF"),("mef_SE","MEF-SE"),("mef_D","MEF-D")]:
    q=(a[c]/a.avert); L.append(f"{lab} & {q.median():.2f} & {q.quantile(.25):.2f}--{q.quantile(.75):.2f} & \\\\")
L.append(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
open(P+"tab_checks.tex","w").write("\n".join(L))
print("ok")
# bootstrap
d=pd.read_csv(O+"res_boot.csv"); d["sig_neg"]=d.hi<0; d["sig_pos"]=d.lo>0
L=[r"\begin{table}[t]\centering\small",r"\caption{Re-accounting fixed schedules under 200 day-block bootstrap MEF draws (Saturn, SuperCloud and Philly $\times$ 35 BAs $\times$ 2019--2025; 723 cases per row). ``Sig.\ $<0$'': share of cases whose 95\% interval lies entirely below zero; ``Sig.\ $>0$'': entirely above.}\label{tab:boot}",
   r"\begin{adjustbox}{max width=\columnwidth}\begin{tabular}{llrrr}\toprule",r"Policy & MEF & Mean (\%) & Sig.\ $<0$ & Sig.\ $>0$\\\midrule"]
for (p,dc),lab in [(("defer","aef_fc"),"Defer, AEF pers."),(("interrupt","aef_fc"),"Suspend--resume, AEF"),(("defer","mef_SE"),"Defer, MEF-SE"),(("gated","consensus"),"Agreement gate")]:
    for est in ["SE","D"]:
        q=d[(d.policy==p)&(d.dec==dc)&(d.est==est)]
        L.append(f"{lab if est=='SE' else ''} & MEF-{est} & {f(q['mean'].mean())} & {100*q.sig_neg.mean():.0f}\\% & {100*q.sig_pos.mean():.0f}\\%\\\\")
L.append(r"\bottomrule\end{tabular}\end{adjustbox}\end{table}")
open(P+"tab_boot.tex","w").write("\n".join(L)); print("boot ok")
# SuperCloud
s=r[r.trace=="SuperCloud"]; nat=s[(s.ba=="ISNE")&(s.year==2021)].set_index("pol")
rows_sc=[("defer:aef_or","Defer, AEF oracle"),("defer:aef_fc","Defer, AEF persistence"),("defer:aef_ml","Defer, AEF learned"),("interrupt:aef_fc","Suspend--resume, AEF pers."),
 ("defer:mef_SE","Defer, MEF-SE"),("defer:mef_D","Defer, MEF-D"),("gated:margin_0.1","Margin-only AEF, $\\delta=0.1$"),("gated:consensus","Agreement gate"),("gated:consensus_ml","Agreement gate, learned AEF"),("gated:consensus_0.1","Agreement gate, $\\delta=0.1$")]
nsc=s[s.pol=="defer:aef_fc"].shape[0]
L=[r"\begin{table*}[t]\centering\small",r"\caption{US check with the MIT SuperCloud GPU trace (448 GPUs, 2021). Left: mean reduction relative to FCFS (\%) over "+str(nsc)+r" cases (35 BAs $\times$ 7 grid years, less PACW 2022--2025), backfire shares, worst case and added mean wait (h). Right: the native replay, in which the real 2021 jobs run on their own grid (ISO New England) in their own hours.}\label{tab:sc}",
 r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrrrrrr}\toprule",
 r" & \multicolumn{7}{c}{All BAs and years} & \multicolumn{3}{c}{Native: ISNE 2021}\\\cmidrule(lr){2-8}\cmidrule(lr){9-11}",
 r"Policy & AEF & MEF-SE & MEF-D & Neg.\ MEF & Neg.\ any & Worst & Wait & AEF & MEF-SE & MEF-D\\\midrule"]
for p,lab in rows_sc:
    d=s[s.pol==p]; q=nat.loc[p]
    L.append(f"{lab} & {f(d.red_aef.mean())} & {f(d.red_mef_SE.mean())} & {f(d.red_mef_D.mean())} & {100*d.backfire.mean():.0f}\\% & {100*d.backfire_any.mean():.0f}\\% & {d.min_any.min():.2f} & {d.dwait.mean():.1f} & {f(q.red_aef)} & {f(q.red_mef_SE)} & {f(q.red_mef_D)}\\\\")
L.append(r"\bottomrule\end{tabular}\end{adjustbox}\end{table*}")
open(P+"tab_sc.tex","w").write("\n".join(L)); print("sc ok")
