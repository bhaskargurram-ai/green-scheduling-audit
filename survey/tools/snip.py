import re,sys
kws={"SIG":r"marginal (carbon|emission)|average carbon|carbon intensity (data|signal|from)|WattTime|Electricity ?Maps",
     "IDLE":r"idle (power|energy|server|state)|static power|power.proportional",
     "EMB":r"embodied",
     "CAP":r"(limited|finite|fixed|unlimited|infinite) (capacity|resources|servers|number of servers)|capacity constraint|over-?provision",
     "FC":r"forecast error|forecasting error|prediction error|perfect (forecast|knowledge|information)|oracle",
     "TR":r"(workload|job|cluster) trace|Google cluster|Alibaba|Azure|Philly|Helios"}
for f in sys.argv[1:]:
    t=re.sub(r"\s+"," ",open(f,errors="ignore").read())
    print("=====",f)
    for k,p in kws.items():
        ms=list(re.finditer(p,t,re.I))[:3]
        for m in ms: print(f" [{k}] ..."+t[max(0,m.start()-110):m.end()+110]+"...")
