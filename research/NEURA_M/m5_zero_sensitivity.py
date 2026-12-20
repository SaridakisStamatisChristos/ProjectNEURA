"""Post-hoc sensitivity: EGG excludes vocabulary index zero. Do not overwrite primary."""
import json, pathlib, sys
import torch
from egg.zoo.compo_vs_generalization import intervention as upstream
from m5_published_fixture import gap
def main():
    report=json.loads(pathlib.Path(sys.argv[1]).read_text())["report"]
    rows=[]
    for row in report["rows"]:
        x=row["inputs"]; lang=row["messages"]
        t=torch.tensor(lang);meanings=torch.tensor(x)
        actual=float(upstream.information_gap_representation(meanings,upstream.histogram(t,8)[:,1:]))
        ref=gap(x,[[m.count(v) for v in range(1,8)] for m in lang])
        expected=row["published"][2]
        rows.append({"language":row["language"],"upstream_bosdis_excluding_zero":actual,"reference_excluding_zero":ref,"published":expected,"match":abs(actual-expected)<=.0051 and abs(actual-ref)<=1e-6})
    result={"scope":"exploratory post-hoc convention sensitivity only","rows":rows,"result":"PASS" if all(r["match"] for r in rows) else "MISMATCH","primary_mismatch_preserved":True}
    pathlib.Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+"\n")
    print("M5_ZERO_SENSITIVITY "+json.dumps(result,separators=(",",":")),flush=True)
    if result["result"]!="PASS":sys.exit(2)
if __name__=="__main__":main()
