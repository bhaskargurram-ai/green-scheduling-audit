import os; ROOT=os.environ.get("GSA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np
d=pd.read_csv(ROOT+'/out/S_years.csv')
d['grp']=np.where(d.trace=='Alibaba','Alibaba spot','Helios (4 clusters)')
lab={('defer','aef_or'):'Defer, AEF oracle',('defer','aef_fc'):'Defer, AEF fc.',('interrupt','aef_fc'):'Suspend--resume, AEF fc.',('defer','mef_SE'):'Defer, MEF-SE',('defer','mef_D'):'Defer, MEF-D',('gated','consensus'):'Agreement-gated'}
rows=[]
for g in ['Helios (4 clusters)','Alibaba spot']:
  rows.append(r'\multicolumn{13}{l}{\emph{%s}}\\'%g)
  for (p,dc),L in lab.items():
    s=d[(d.grp==g)&(d.policy==p)&(d.dec==dc)]
    cells=[]
    for est in ['aef','mef_SE','mef_D']:
      for y in [2021,2022,2023,2024]:
        cells.append('%+.2f'%s[s.year==y][est].mean())
    rows.append(L+' & '+' & '.join(cells)+r'\\')
t=r'''\begin{table*}[t]\centering\scriptsize
\caption{Mean emission reduction (\%%, job energy) relative to FCFS by grid year and accounting signal, averaged over 14 BAs (Helios: and over 4 clusters). Negative values are backfire.}\label{tab:years}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l*{12}{r}}\toprule
 & \multicolumn{4}{c}{AEF accounting} & \multicolumn{4}{c}{MEF-SE accounting} & \multicolumn{4}{c}{MEF-D accounting}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}
Policy & 2021 & 2022 & 2023 & 2024 & 2021 & 2022 & 2023 & 2024 & 2021 & 2022 & 2023 & 2024\\\midrule
%s
\bottomrule\end{tabular}\end{table*}
'''%'\n'.join(rows)
open(ROOT+'/paper/tab_years.tex','w').write(t)
b=pd.read_csv(ROOT+'/out/res_boot.csv')
b['sig_neg']=b.hi<0; b['sig_pos']=b.lo>0; b['w']=b.hi-b.lo
lab2={('defer','aef_fc'):'Defer, AEF fc.',('interrupt','aef_fc'):'Suspend--resume, AEF fc.',('defer','mef_SE'):'Defer, MEF-SE',('defer','mef_D'):'Defer, MEF-D',('gated','consensus'):'Agreement-gated',('defer','aef_or'):'Defer, AEF oracle'}
print(b.groupby(['policy','dec','est']).size())
rows=[]
for (p,dc),L in lab2.items():
  for est in ['SE','D']:
    s=b[(b.policy==p)&(b.dec==dc)&(b.est==est)]
    if len(s)==0: continue
    rows.append('%s & MEF-%s & %+.2f & %.2f & %.0f\\%% & %.0f\\%% & %+.2f\\\\'%(L,est,s['mean'].mean(),s.w.median(),100*s.sig_neg.mean(),100*s.sig_pos.mean(),s['mean'].min()))
t=r'''\begin{table}[t]\centering\small
\caption{Bootstrap robustness (2023, 4 Helios clusters $\times$ 14 BAs = 56 cells, 200 day-block draws of the MEF curves). ``Sig.'' = share of cells whose 95\%% interval excludes zero.}\label{tab:boot}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llrrrrr}\toprule
Policy & Acct. & Mean (\%%) & Med. CI width & Sig. $<0$ & Sig. $>0$ & Min (\%%)\\\midrule
%s
\bottomrule\end{tabular}\end{table}
'''%'\n'.join(rows)
open(ROOT+'/paper/tab_boot.tex','w').write(t)
