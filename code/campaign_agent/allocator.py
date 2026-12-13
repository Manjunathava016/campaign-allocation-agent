"""Deterministic allocation: cheapest cost per outcome first, funded to scope cap, ad limit and remaining budget."""
from __future__ import annotations
import math
from collections import defaultdict

from .policy import fundable_pairs


def _floor_cents(x: float) -> float:
    return math.floor(x * 100 + 1e-9) / 100


def _greedy_allocation(ev: dict) -> list[dict]:
    budget = float(ev["request"]["budget_usd"])
    scopes = {s["scope_id"]: s for s in ev["scopes"]}
    limits = {(l["scope_id"], l["ad_id"]): l["max_spend_usd"] for l in ev["limits"]}
    pairs = sorted(fundable_pairs(ev).items(), key=lambda kv: (kv[1]["cost_per_outcome"], kv[0]))
    used, remaining, out = defaultdict(float), budget, []
    for (ad, sid), m in pairs:
        room = remaining
        cap = scopes[sid]["max_spend_usd"]
        if cap is not None:
            room = min(room, cap - used[sid])
        lim = limits.get((sid, ad))
        if lim is not None:
            room = min(room, lim)
        room = _floor_cents(room)
        if room <= 0:
            continue
        used[sid] += room
        remaining -= room
        out.append({"ad_variant_id": ad, "scope": {"scope_id": sid}, "allocation_usd": room})
    return out


def greedy_allocation(ev: dict) -> list[dict]:
    """Special request families (reservations, signed blocks, per-ad unit values) first; otherwise greedy by cost."""
    from . import special
    d = special.decide(ev)
    return d["alloc"] if d is not None else _greedy_allocation(ev)
