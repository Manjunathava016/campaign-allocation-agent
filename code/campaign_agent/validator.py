"""Hard-constraint validator. Returns a list of human-readable violations (empty = valid)."""
from __future__ import annotations
import json
from collections import defaultdict

EPS = 0.011


def _load(cell):
    try:
        return json.loads(cell) if isinstance(cell, str) else cell
    except Exception:
        return None


def validate_plan(plan: dict, ev: dict) -> list[str]:
    """plan: dict with parsed lists/values for each output column."""
    errs: list[str] = []
    req = ev["request"]
    budget = float(req["budget_usd"])
    scopes = {s["scope_id"]: s for s in ev["scopes"]}
    limits = {(l["scope_id"], l["ad_id"]): l for l in ev["limits"]}
    ads = ev["ads"]
    known_delivered = {(m["ad_variant_id"], m["scope_id"]) for m in ev["metrics"]}

    allocs = plan.get("allocations") or []
    per_scope = defaultdict(float)
    per_pair = defaultdict(float)
    total = 0.0
    for a in allocs:
        ad = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        amt = a.get("allocation_usd")
        if not isinstance(amt, (int, float)) or amt < 0:
            errs.append(f"bad amount for {ad}/{sid}: {amt!r}")
            continue
        total += amt
        per_scope[sid] += amt
        per_pair[(sid, ad)] += amt
        if sid not in scopes:
            errs.append(f"scope {sid} is not a scope of {req['case_id']}")
            continue
        if not scopes[sid]["eligible"]:
            errs.append(f"scope {sid} is not eligible")
        if ad not in ads:
            errs.append(f"ad {ad} does not belong to campaign {req['campaign_id']}")
        lim = limits.get((sid, ad))
        if lim is not None and lim["max_spend_usd"] is not None and per_pair[(sid, ad)] > lim["max_spend_usd"] + EPS:
            errs.append(f"{ad}@{sid} exceeds ad limit {lim['max_spend_usd']}")
    for sid, amt in per_scope.items():
        cap = scopes.get(sid, {}).get("max_spend_usd")
        if cap is not None and amt > cap + EPS:
            errs.append(f"scope {sid} total {amt} exceeds cap {cap}")
    if total > budget + EPS:
        errs.append(f"allocations {total} exceed budget {budget}")
    un = plan.get("unallocated_budget_usd")
    if not isinstance(un, (int, float)) or abs((budget - total) - un) > EPS:
        errs.append(f"unallocated {un!r} != budget - allocations ({budget - total:.2f})")
    return errs


def plan_from_row(row: dict) -> dict:
    return {
        "allocations": _load(row["allocations_json"]),
        "unallocated_budget_usd": float(row["unallocated_budget_usd"]) if row["unallocated_budget_usd"] != "" else None,
    }
