import json,glob,sys
for f in sorted(glob.glob(sys.argv[1]+"/set_*.json")):
    s=json.load(open(f)); t=s["totals"]; w=max(t.items(),key=lambda v:v[1][0]); e=min(t.items(),key=lambda v:v[1][1])
    print(f[-7:-5],s["truth"]["kind"],"| shared",round(s["rhat"],3),s["worst"],round(s["ess"]),"| all",round(s["rhat_all"],3),s["worst_all"],s["n_above"],round(s["ess_all"]),"| totals",w[0],round(w[1][0],3),e[0],round(e[1][1]),"| div",s["divergences"],"steps",s["steps"],round(s["seconds"]))
    if len(sys.argv)>2:
        for r in s["rows"]:
            if r["name"].startswith(("m_sd","kappa","severe","record","season","mean_")): print("   ",r["name"],*(round(r[k],3) for k in("true","median","lo","hi")),r["inside"])
