import json,sys,urllib.request,urllib.parse,time
def get(url):
    for a in range(5):
        try: return json.load(urllib.request.urlopen(url,timeout=40))
        except Exception as e: time.sleep(3)
    return {}
def search(q,n=25,flt=""):
    p={"search":q,"per-page":n,"select":"id,doi,title,publication_year,cited_by_count,primary_location,type","mailto":""}
    p.pop("mailto")
    if flt: p["filter"]=flt
    return get("https://api.openalex.org/works?"+urllib.parse.urlencode(p)).get("results",[])
if __name__=="__main__":
    flt=sys.argv[2] if len(sys.argv)>2 else ""
    allr={}
    for q in [l.strip() for l in open(sys.argv[1]) if l.strip()]:
        rs=search(q,25,flt); print("\n##",q)
        for r in rs:
            v=((r.get("primary_location") or {}).get("source") or {}).get("display_name","")
            print(f"  {r['publication_year']} | {r['cited_by_count']:5d} | {(r['title'] or '')[:105]} | {v[:38]} | {r.get('doi')}")
            allr[r['id']]=r
    json.dump(allr,open(sys.argv[1]+".oa.json","w"))
