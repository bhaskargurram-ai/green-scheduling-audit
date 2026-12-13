import json,sys,time,urllib.request,urllib.parse
qs=[l.strip() for l in open(sys.argv[1]) if l.strip()]
out={}
for q in qs:
    url="https://api.semanticscholar.org/graph/v1/paper/search?"+urllib.parse.urlencode({"query":q,"limit":15,"fields":"title,year,venue,citationCount,externalIds,authors"})
    for a in range(7):
        try:
            d=json.load(urllib.request.urlopen(url,timeout=30));break
        except Exception as e:
            time.sleep(8+a*8); d={"data":[]}
    out[q]=d.get("data",[])
    print("\n##",q)
    for p in out[q]:
        print(f"  {p.get('year')} | {p.get('citationCount')} | {p['title'][:110]} | {(p.get('venue') or '')[:40]} | {p.get('externalIds',{}).get('DOI')}")
    time.sleep(4)
json.dump(out,open(sys.argv[2],"w"))
