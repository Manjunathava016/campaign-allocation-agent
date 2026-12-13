"""Rule-based evaluator: one verdict per case on evidence, reasoning and decision. Writes code/evaluation/evaluation.md."""
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_agent import data_layer as dl
from campaign_agent.agent import evidence_ids
from campaign_agent.allocator import greedy_allocation
from campaign_agent.policy import policy_errors, fundable_pairs

BAD_PHRASES = ("the brief", "the list", "the prompt", "fundable list", "rejected list")


def load(cell, default):
    try:
        return json.loads(cell)
    except Exception:
        return default


def evaluate_row(row, req):
    ev = dl.build_evidence(req)
    valid = evidence_ids(ev)
    al = load(row["allocations_json"], None)
    notes = {"evidence": [], "reasoning": [], "decision": []}
    if al is None:
        notes["decision"].append("allocations_json is not valid JSON")
        al = []
    try:
        unalloc = float(row["unallocated_budget_usd"])
    except Exception:
        unalloc = None
    errs = policy_errors({"allocations": al, "unallocated_budget_usd": unalloc}, ev)
    notes["decision"] += errs
    expected = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in greedy_allocation(ev)}
    got = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in al}
    if got != expected:
        notes["decision"].append("allocation differs from the cost-ranked, cap-filled allocation")
    dm = load(row["decision_metrics_json"], [])
    have = {(m["ad_variant_id"], m["scope"]["scope_id"]) for m in dm}
    want = {(m["ad_variant_id"], m["scope_id"]) for m in ev["metrics"]}
    if have != want:
        notes["decision"].append("decision metrics do not cover every delivered ad/scope pair")
    refs = [e.get("source_id") for e in load(row["evidence_refs_json"], [])]
    for s in refs:
        if s not in valid:
            notes["evidence"].append(f"cited id {s} is not visible at as_of")
    if not refs:
        notes["evidence"].append("no evidence cited")
    for c in load(row["creative_recommendations_json"], []):
        if c.get("source_id") and c["source_id"] not in valid:
            notes["evidence"].append(f"creative cites unknown id {c['source_id']}")
        if c.get("source_id", "").startswith("video-segment") and not c.get("reference"):
            notes["evidence"].append("video recommendation has no timestamp reference")
    abid = {t["comparison_id"] for t in ev["ab_tests"]}
    for c in load(row["comparisons_json"], []):
        if c.get("status") == "analyzed" and c.get("comparison_id") not in abid:
            notes["evidence"].append(f"analyzed comparison {c.get('comparison_id')} not visible at as_of")
    r = row["rationale"]
    if len(r) < 80:
        notes["reasoning"].append("rationale is very short")
    if not any(ch.isdigit() for ch in r):
        notes["reasoning"].append("rationale quotes no numbers")
    if any(p in r.lower() for p in BAD_PHRASES):
        notes["reasoning"].append("rationale refers to the prompt instead of stating facts")
    if any(m["outcome_status"] == "pending" or m["sec_status"] == "pending" for m in ev["metrics"]) and not any(w in r.lower() for w in ("pending", "settle")):
        notes["reasoning"].append("pending results exist but the rationale does not mention them")
    if any(m["meets_limit"] is False for m in ev["metrics"]) and "limit" not in r.lower():
        notes["reasoning"].append("a pair fails the secondary limit but the rationale does not mention the limit")
    if ev["ab_tests"] and not any(c.get("status") == "analyzed" for c in load(row["comparisons_json"], [])):
        notes["reasoning"].append("completed A/B comparison exists but is not analyzed")
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "evaluation" / "evaluation.md"))
    a = ap.parse_args()
    reqs = {r["case_id"]: r for r in dl.load_requests(sample=a.sample)}
    rows = list(csv.DictReader(open(a.csv_path, encoding="utf-8")))
    lines, tot = [], {"evidence": 0, "reasoning": 0, "decision": 0}
    for row in rows:
        n = evaluate_row(row, reqs[row["case_id"]])
        v = {k: ("PASS" if not n[k] else "REVIEW") for k in n}
        for k in tot:
            tot[k] += v[k] == "PASS"
        detail = "; ".join(f"{k}: {x}" for k in n for x in n[k]) or "no issues found"
        lines.append(f"| {row['case_id']} | {v['evidence']} | {v['reasoning']} | {v['decision']} | {detail} |")
    out = Path(a.out)
    out.parent.mkdir(exist_ok=True, parents=True)
    n = len(rows)
    out.write_text(
        "# Evaluation\n\nAutomated, rule-based checks run by `code/evaluate.py` on the generated output. "
        "They verify constraints, evidence visibility at `as_of`, and basic reasoning quality; they do not judge creative quality.\n\n"
        f"Cases: {n} | evidence PASS {tot['evidence']}/{n} | reasoning PASS {tot['reasoning']}/{n} | decision PASS {tot['decision']}/{n}\n\n"
        "| case | evidence | reasoning | decision | notes |\n|---|---|---|---|---|\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"evidence {tot['evidence']}/{n} | reasoning {tot['reasoning']}/{n} | decision {tot['decision']}/{n} -> {out}")


if __name__ == "__main__":
    main()
