import json,sys,urllib.request,urllib.parse
def ab(inv):
    if not inv: return ""
    pos=[(p,w) for w,ps in inv.items() for p in ps]; return " ".join(w for p,w in sorted(pos))
for doi in sys.argv[1:]:
    try:
        r=json.load(urllib.request.urlopen("https://api.openalex.org/works/https://doi.org/"+doi,timeout=40))
        au=", ".join(a['author']['display_name'] for a in r['authorships'][:6])
        v=((r.get("primary_location") or {}).get("source") or {}).get("display_name","")
        print(f"\n### {r['title']} ({r['publication_year']}) [{v}] doi:{doi}\nAuthors: {au}\nOA: {r.get('open_access',{}).get('oa_url')}\n{ab(r.get('abstract_inverted_index'))[:1800]}")
    except Exception as e: print("ERR",doi,e)
