"""Deterministic allocation for request families that greedy-by-cost cannot handle.

A  'full-budget alternatives' (net_value): pick at most one reservation by projected net value, or leave it unallocated.
B  'book at most one complete block' (mostly max_confirmed_outcomes): pick the signed block with most projected outcomes.
C  per-ad signed contribution stated in the request text (net_value): rank by net contribution per dollar.
Everything follows the formulas written in the request text. Returns None for ordinary requests.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

from .policy import fundable_pairs


def family(req: dict) -> str | None:
    q = req["question"].lower()
    if "full-budget alternatives" in q:
        return "A"
    if "at most one complete block" in q:
        return "B"
    if "signed contribution" in q and req["objective"] == "net_value" and not req.get("outcome_value_usd"):
        return "C"
    return None


def _limits(ev: dict) -> dict:
    return {(l["scope_id"], l["ad_id"]): l for l in ev["limits"]}


def _floor_cents(x: float) -> float:
    return math.floor(x * 100 + 1e-9) / 100


def _contribution(reason: str) -> float | None:
    m = re.search(r"[Cc]ontribution is \$(\d+(?:\.\d+)?) per qualifying", reason or "")
    return float(m.group(1)) if m else None


def _projected(price: float, m: dict) -> int:
    return math.floor(price * m["outcomes"] / m["spend_usd"] + 1e-9)


def decide(ev: dict) -> dict | None:
    req = ev["request"]
    fam = family(req)
    if fam is None:
        return None
    budget = float(req["budget_usd"])
    fp, lim = fundable_pairs(ev), _limits(ev)
    rows = []
    if fam in ("A", "B"):
        inc = float(req["incentive_cost_usd"] or 0)
        for (ad, sc), m in fp.items():
            l = lim.get((sc, ad))
            if not l or l["max_spend_usd"] in (None, 0) or l["max_spend_usd"] > budget:
                continue
            price = float(l["max_spend_usd"])
            proj = _projected(price, m)
            row = {"ad": ad, "scope": sc, "price": price, "projected": proj, "limit_id": l["limit_id"], "cpo": m["cost_per_outcome"]}
            if fam == "A":
                c = _contribution(l["reason"])
                if c is None:
                    continue
                row.update(contribution=c, incentive=inc, net=round(proj * (c - inc) - price, 2))
            rows.append(row)
        if fam == "A":
            best = max((r for r in rows if r["net"] > 0), key=lambda r: (r["net"], -r["price"]), default=None)
        else:
            best = max((r for r in rows if r["projected"] > 0), key=lambda r: (r["projected"], -r["price"], -(r["cpo"] or 0)), default=None)
        alloc = [{"ad_variant_id": best["ad"], "scope": {"scope_id": best["scope"]}, "allocation_usd": best["price"]}] if best else []
        return {"family": fam, "rows": rows, "alloc": alloc, "best": best}
    # family C: per-ad unit values written in the request text
    vals = {a: float(v) for v, a in re.findall(r"\$(\d+(?:\.\d+)?)[^$]*?for (ad_\d+)", req["question"])}
    if not vals:
        return None
    scopes = {s["scope_id"]: s for s in ev["scopes"]}
    for (ad, sc), m in fp.items():
        if ad in vals:
            net = vals[ad] * m["outcomes"] - m["spend_usd"]
            rows.append({"ad": ad, "scope": sc, "unit_value": vals[ad], "net": round(net, 2), "net_per_dollar": round(net / m["spend_usd"], 4), "cpo": m["cost_per_outcome"]})
    used, remaining, alloc = defaultdict(float), budget, []
    for r in sorted((r for r in rows if r["net"] > 0), key=lambda r: (-r["net_per_dollar"], r["ad"], r["scope"])):
        room = remaining
        cap = scopes[r["scope"]]["max_spend_usd"]
        if cap is not None:
            room = min(room, cap - used[r["scope"]])
        l = lim.get((r["scope"], r["ad"]))
        if l and l["max_spend_usd"] is not None:
            room = min(room, l["max_spend_usd"])
        room = _floor_cents(room)
        if room <= 0:
            continue
        used[r["scope"]] += room
        remaining -= room
        alloc.append({"ad_variant_id": r["ad"], "scope": {"scope_id": r["scope"]}, "allocation_usd": room})
    return {"family": "C", "rows": rows, "alloc": alloc, "best": None}


def notes(ev: dict) -> str:
    """Prompt section that shows the model the computed decision so its explanation matches the allocation."""
    d = decide(ev)
    if d is None:
        return ""
    fam, L = d["family"], []
    if fam == "A":
        L.append("## RESERVATION DECISION (computed by code; explain it, do not change it)")
        L.append("Rule: reservations are full-budget alternatives; pick at most one. projected outcomes = floor(price x historical outcomes / historical spend); "
                 "net = projected x (contribution - incentive) - price. Leave the budget unallocated if no option has positive net.")
        for r in d["rows"]:
            L.append(f"{r['ad']}@{r['scope']}: price={r['price']} projected={r['projected']} contribution={r['contribution']} incentive={r['incentive']} "
                     f"net={r['net']} (terms {r['limit_id']})")
        L.append("CHOSEN: " + (f"{d['best']['ad']}@{d['best']['scope']} at ${d['best']['price']:g}" if d["best"] else "NONE - no option has positive net value; leave everything unallocated"))
    elif fam == "B":
        L.append("## BLOCK DECISION (computed by code; explain it, do not change it)")
        L.append("Rule: book at most one complete block at its signed price. projected outcomes = floor(quoted price / historical spend x historical outcomes). More projected outcomes wins.")
        for r in d["rows"]:
            L.append(f"{r['ad']}@{r['scope']}: signed price={r['price']} projected_outcomes={r['projected']} (quote {r['limit_id']})")
        L.append("CHOSEN: " + (f"{d['best']['ad']}@{d['best']['scope']} at ${d['best']['price']:g}" if d["best"] else "NONE"))
    else:
        L.append("## NET VALUE BY AD (computed by code; explain it, do not change it)")
        L.append("Rule: signed contribution per qualifying unit differs by ad (stated in the request). net = unit value x observed outcomes - observed spend; rank by net per dollar of observed spend.")
        for r in sorted(d["rows"], key=lambda r: -r["net_per_dollar"]):
            L.append(f"{r['ad']}@{r['scope']}: unit_value={r['unit_value']} net={r['net']} net_per_dollar={r['net_per_dollar']}")
    return "\n".join(L)
