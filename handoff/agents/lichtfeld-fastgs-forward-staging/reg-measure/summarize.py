import json,glob,os,sys
E="/Users/ben/work/lichtfeld-fastgs-forward-staging/reg-measure"
rows=[]
for name in ["control","consistency","flatten","both"]:
    rp=os.path.join(E,name,"report.json")
    if not os.path.exists(rp): rows.append((name,"MISSING")); continue
    d=json.load(open(rp))
    aft=d["heldoutAfter"][0]
    rows.append((name, round(aft.get("psnr_db") or 0,4), round(aft.get("ssim") or 0,4),
                 round(d["peakBufferBytes"]/1048576,1), round(d["seconds"],2), d["gaussians"]))
print(json.dumps(rows,indent=2))
open(os.path.join(E,"summary.json"),"w").write(json.dumps(rows,indent=2)+"\n")
