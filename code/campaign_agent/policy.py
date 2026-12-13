"""Deterministic guardrails applied to every model plan: policy checks + repair.

Calibrated on the 37 official sample plans: none funds an ad/scope without delivery
history, none funds a pair whose secondary limit is failed or unproven, and many
leave budget unallocated.
"""
from __future__ import annotations
from collections import defaultdict

from .validator import validate_plan


def fundable_pairs(ev: dict) -> dict[tuple, dict]:
    """(ad, scope) -> metrics for pairs that may receive money."""
    scopes = {s["scope_id"]: s for s in ev["scopes"]}
    out = {}
    for m in ev["metrics"]:
        s = scopes.get(m["scope_id"])
        if s and s["eligible"] and m["meets_limit"] is True and m["outcome_status"] == "confirmed" and m["outcomes"] > 0:
            out[(m["ad_variant_id"], m["scope_id"])] = m
    return out


def policy_errors(plan: dict, ev: dict) -> list[str]:
    errs = validate_plan(plan, ev)
    ok = fundable_pairs(ev)
    for a in plan.get("allocations") or []:
        k = (a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"))
        if a.get("allocation_usd", 0) > 0 and k not in ok:
            errs.append(f"{k[0]}@{k[1]} may not be funded: no confirmed outcomes, no delivery history, "
                        f"or secondary limit failed/unproven")
    return errs


def repair(plan: dict, ev: dict) -> tuple[dict, list[str]]:
    """Force a plan to satisfy every hard rule by dropping/clipping. Returns (plan, notes)."""
    req = ev["request"]
    budget = float(req["budget_usd"])
    scopes = {s["scope_id"]: s for s in ev["scopes"]}
    limits = {(l["scope_id"], l["ad_id"]): l for l in ev["limits"]}
    ok = fundable_pairs(ev)
    notes, pair_amt = [], defaultdict(float)
    order = []
    for a in plan.get("allocations") or []:
        k = (a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"))
        amt = a.get("allocation_usd")
        if not isinstance(amt, (int, float)) or amt <= 0:
            continue
        if k not in ok:
            notes.append(f"dropped {k[0]}@{k[1]} (not fundable)")
            continue
        if k not in pair_amt:
            order.append(k)
        pair_amt[k] += float(amt)
    scope_used, total, final = defaultdict(float), 0.0, []
    for k in order:
        amt = pair_amt[k]
        lim = limits.get((k[1], k[0]))
        if lim and lim["max_spend_usd"] is not None:
            amt = min(amt, lim["max_spend_usd"])
        cap = scopes[k[1]]["max_spend_usd"]
        if cap is not None:
            amt = min(amt, cap - scope_used[k[1]])
        amt = min(amt, budget - total)
        amt = round(max(amt, 0.0) - 1e-9, 2) if amt > 0 else 0.0
        amt = max(amt, 0.0)
        if amt < pair_amt[k] - 0.005:
            notes.append(f"clipped {k[0]}@{k[1]} from {pair_amt[k]:.2f} to {amt:.2f}")
        if amt > 0:
            scope_used[k[1]] += amt
            total += amt
            final.append({"ad_variant_id": k[0], "scope": {"scope_id": k[1]}, "allocation_usd": amt})
    out = dict(plan)
    out["allocations"] = final
    out["unallocated_budget_usd"] = round(budget - sum(a["allocation_usd"] for a in final), 2)
    return out, notes
