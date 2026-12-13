"""Deterministic evidence layer: every number the agent reports is computed here.

All reads are filtered by the request's `as_of` cutoff so the agent can never
use information that was not published at decision time.
"""
from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DATASET = Path(__file__).resolve().parents[2] / "dataset"


def _rows(db: str, sql: str, params: tuple = ()) -> list[dict]:
    con = sqlite3.connect(DATASET / db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, params)]
    finally:
        con.close()


def load_requests(sample: bool = False) -> list[dict]:
    name = "sample_marketing_requests.csv" if sample else "marketing_requests.csv"
    with open(DATASET / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(v):
    return None if v in (None, "") else float(v)


@dataclass
class Metric:
    value: float | None
    status: str  # confirmed | pending | unavailable | partial_window
    detail: dict


def brief_for(campaign_id: str) -> str:
    """Return the campaign brief markdown (found by its Campaign ID line)."""
    for p in sorted((DATASET / "campaign_briefs").glob("*.md")):
        text = p.read_text(encoding="utf-8")
        if re.search(rf"`{re.escape(campaign_id)}`", text):
            return text
    return ""


def scopes_for_case(case_id: str) -> list[dict]:
    return _rows("case_scopes.sqlite", "SELECT * FROM case_scopes WHERE case_id=?", (case_id,))


def ads_for_campaign(campaign_id: str) -> list[dict]:
    return _rows("ads.sqlite", "SELECT * FROM ads WHERE campaign_id=?", (campaign_id,))


def _latest_visible(rows: list[dict], key_fields: tuple, as_of: str) -> list[dict]:
    """Keep rows reported on/before as_of; for each key keep the most recent report."""
    best: dict[tuple, dict] = {}
    for r in rows:
        if r["reported_on"] > as_of:
            continue
        k = tuple(r[f] for f in key_fields)
        if k not in best or r["reported_on"] > best[k]["reported_on"]:
            best[k] = r
    return list(best.values())


def deliveries(scope_ids: list[str], ad_ids: list[str] | None = None) -> list[dict]:
    if not scope_ids:
        return []
    q = ",".join("?" * len(scope_ids))
    rows = _rows("delivery_report.sqlite", f"SELECT * FROM delivery_report WHERE scope_id IN ({q})", tuple(scope_ids))
    if ad_ids is not None:
        rows = [r for r in rows if r["ad_id"] in set(ad_ids)]
    return rows


def outcomes_for(delivery_ids: list[str], event: str, as_of: str) -> dict[str, dict]:
    """delivery_id -> latest visible outcome record (count may be None if pending)."""
    if not delivery_ids:
        return {}
    q = ",".join("?" * len(delivery_ids))
    rows = _rows("outcome_reports.sqlite",
                 f"SELECT * FROM outcome_reports WHERE event=? AND delivery_id IN ({q})", (event, *delivery_ids))
    vis = _latest_visible(rows, ("delivery_id", "event"), as_of)
    return {r["delivery_id"]: r for r in vis}


def funnel_for(delivery_ids: list[str], as_of: str) -> dict[str, list[dict]]:
    if not delivery_ids:
        return {}
    q = ",".join("?" * len(delivery_ids))
    rows = _rows("outcome_reports.sqlite",
                 f"SELECT * FROM outcome_reports WHERE stage='funnel' AND delivery_id IN ({q})", tuple(delivery_ids))
    out: dict[str, list[dict]] = defaultdict(list)
    for r in _latest_visible(rows, ("delivery_id", "event"), as_of):
        out[r["delivery_id"]].append(r)
    return out


def secondary_for(delivery_ids: list[str], metric: str, as_of: str) -> dict[str, dict]:
    if not delivery_ids:
        return {}
    q = ",".join("?" * len(delivery_ids))
    rows = _rows("secondary_reports.sqlite",
                 f"SELECT * FROM secondary_reports WHERE metric=? AND delivery_id IN ({q})", (metric, *delivery_ids))
    return {r["delivery_id"]: r for r in _latest_visible(rows, ("delivery_id", "metric"), as_of)}


def ad_limits(scope_ids: list[str], as_of: str) -> list[dict]:
    if not scope_ids:
        return []
    q = ",".join("?" * len(scope_ids))
    rows = _rows("ad_limits.sqlite", f"SELECT * FROM ad_limits WHERE scope_id IN ({q})", tuple(scope_ids))
    vis = [r for r in rows if r["reported_on"] <= as_of and r["effective_on"] <= as_of]
    return _latest_visible(vis, ("scope_id", "ad_id"), as_of)


def ab_tests(delivery_ids: list[str], as_of: str) -> list[dict]:
    if not delivery_ids:
        return []
    q = ",".join("?" * len(delivery_ids))
    rows = _rows("ab_tests.sqlite", f"SELECT * FROM ab_tests WHERE delivery_id IN ({q})", tuple(delivery_ids))
    return [r for r in rows if r["reported_on"] <= as_of]


def video_segments(delivery_ids: list[str], as_of: str) -> list[dict]:
    if not delivery_ids:
        return []
    q = ",".join("?" * len(delivery_ids))
    rows = _rows("video_segment_metrics.sqlite",
                 f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({q}) ORDER BY delivery_id, segment_start_ms",
                 tuple(delivery_ids))
    return [r for r in rows if r["reported_on"] <= as_of]


def build_evidence(req: dict) -> dict:
    """Assemble all as_of-filtered evidence for one request, with exact per-(ad, scope) metrics."""
    as_of = req["as_of"]
    scopes = scopes_for_case(req["case_id"])
    scope_ids = [s["scope_id"] for s in scopes]
    ads = {a["ad_id"]: a for a in ads_for_campaign(req["campaign_id"])}
    dels = deliveries(scope_ids)
    dids = [d["delivery_id"] for d in dels]
    outs = outcomes_for(dids, req["success_event"], as_of)
    secs = secondary_for(dids, req["secondary_metric"], as_of)
    funnels = funnel_for(dids, as_of)

    # Only count deliveries that happened on/before as_of.
    dels = [d for d in dels if d["delivery_date"] <= as_of]

    groups: dict[tuple, dict] = {}
    for d in dels:
        g = groups.setdefault((d["ad_id"], d["scope_id"]), {
            "ad_variant_id": d["ad_id"], "scope_id": d["scope_id"], "delivery_ids": [],
            "spend_usd": 0.0, "impressions": 0, "clicks": 0,
            "outcomes": 0, "outcome_status": "confirmed", "outcome_report_ids": [],
            "sec_num": 0, "sec_den": 0, "sec_status": "confirmed", "sec_report_ids": [],
            "pending_settles_on": [],
        })
        g["delivery_ids"].append(d["delivery_id"])
        g["spend_usd"] += d["spend_usd"]
        g["impressions"] += d["impressions"]
        g["clicks"] += d["clicks"]
        o = outs.get(d["delivery_id"])
        if o is None:
            g["outcome_status"] = "unavailable"
        else:
            g["outcome_report_ids"].append(o["report_id"])
            if o["count"] is None:
                g["outcome_status"] = "pending"
                if o["settles_on"]:
                    g["pending_settles_on"].append(o["settles_on"])
            else:
                g["outcomes"] += o["count"]
        s = secs.get(d["delivery_id"])
        if s is None:
            g["sec_status"] = "unavailable"
        else:
            g["sec_report_ids"].append(s["report_id"])
            if s["numerator"] is None:
                g["sec_status"] = "pending"
                if s["settles_on"]:
                    g["pending_settles_on"].append(s["settles_on"])
            else:
                g["sec_num"] += s["numerator"]
                g["sec_den"] += s["denominator"]

    metrics = []
    for g in groups.values():
        o_ok = g["outcome_status"] == "confirmed" and g["outcomes"] > 0
        g["cost_per_outcome"] = round(g["spend_usd"] / g["outcomes"], 2) if o_ok else None
        s_ok = g["sec_status"] == "confirmed" and g["sec_den"] > 0
        g["secondary_pct"] = round(100.0 * g["sec_num"] / g["sec_den"], 2) if s_ok else None
        lim = _num(req["secondary_limit_pct"])
        op = req["secondary_operator"]
        if g["secondary_pct"] is None or lim is None:
            g["meets_limit"] = None
        else:
            g["meets_limit"] = g["secondary_pct"] <= lim if op == "<=" else g["secondary_pct"] >= lim
        g["spend_usd"] = round(g["spend_usd"], 2)
        metrics.append(g)

    return {
        "request": req, "scopes": scopes, "ads": ads,
        "limits": ad_limits(scope_ids, as_of),
        "metrics": metrics,
        "funnels": funnels,
        "ab_tests": ab_tests(dids, as_of),
        "video_segments": video_segments(dids, as_of),
    }
