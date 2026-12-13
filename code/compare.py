import csv, json, sys
sys.path.insert(0, "code")
from campaign_agent import data_layer as dl
from campaign_agent.policy import policy_errors

reqs = {r["case_id"]: r for r in dl.load_requests(sample=True)}
off = {r["case_id"]: r for r in csv.DictReader(open("dataset/sample_output.csv", encoding="utf-8"))}
path = sys.argv[1]
n = same = bad = 0
for r in csv.DictReader(open(path, encoding="utf-8")):
    cid = r["case_id"]
    ev = dl.build_evidence(reqs[cid])
    al = json.loads(r["allocations_json"])
    plan = {"allocations": al, "unallocated_budget_usd": float(r["unallocated_budget_usd"])}
    errs = policy_errors(plan, ev)
    mine = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in al}
    o = off[cid]
    theirs = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in json.loads(o["allocations_json"])}
    n += 1
    bad += bool(errs)
    ok = mine == theirs
    same += ok
    if errs or not ok:
        print(cid, "| violations:", errs or "none", "| exact match:", ok)
        print("   mine:", mine)
        print("   official:", theirs)
print(f"\n{n} cases | violations: {bad} | exact allocation match: {same}/{n}")
