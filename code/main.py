"""Run the campaign agent over the marketing requests and write output.csv (repo root).

Usage (from repo root):
    python3 code/main.py --sample --limit 3        # cheap smoke test
    python3 code/main.py                           # full 500-case run
Resumable: finished cases are cached in code/.cache/ (delete it for a fresh, billable rerun).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_agent import agent, data_layer as dl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CODE = Path(__file__).resolve().parent
COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def run(requests: list[dict], llm, out_path: Path, workers: int = 4, cache_dir: Path | None = None) -> list[dict]:
    cache_dir = cache_dir or (CODE / ".cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    def work(req: dict) -> dict:
        cf = cache_dir / f"{req['case_id']}.json"
        if cf.exists():
            return json.loads(cf.read_text(encoding="utf-8"))
        res = agent.plan_case(dl.build_evidence(req), llm)
        res["case_id"] = req["case_id"]
        if not res["trace"].get("fallback"):
            cf.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        return res

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, r): r["case_id"] for r in requests}
        done = 0
        for f in as_completed(futs):
            cid = futs[f]
            try:
                results[cid] = f.result()
            except Exception as e:  # keep going; failed cases are retried on the next run
                print(f"[FAILED] {cid}: {type(e).__name__}: {e}", file=sys.stderr)
            done += 1
            if done % 10 == 0 or done == len(futs):
                print(f"{done}/{len(futs)} cases done", flush=True)

    missing = [r["case_id"] for r in requests if r["case_id"] not in results]
    if missing:
        raise SystemExit(f"{len(missing)} cases failed ({missing[:5]}...). Re-run to retry only those.")
    ordered = [results[r["case_id"]] for r in requests]
    for res, req in zip(ordered, requests):  # net_value in USD; spend and outcomes on each metric item
        res["row"] = agent.finalize_metrics(dl.build_evidence(req), res["row"])
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for res in ordered:
            w.writerow(res["row"])
    ev_dir = CODE / "evaluation"
    ev_dir.mkdir(exist_ok=True)
    with open(ev_dir / "run_traces.jsonl", "w", encoding="utf-8") as f:
        for res in ordered:
            f.write(json.dumps({"case_id": res["case_id"], "usage": res["usage"], "trace": res["trace"]}, ensure_ascii=False) + "\n")
    return ordered


def make_llm():
    import os
    prov = os.environ.get("LLM_PROVIDER") or ("groq" if os.environ.get("GROQ_API_KEY") else "anthropic")
    if prov == "gemini":
        os.environ.setdefault("MAX_IMAGES", "4")
        os.environ.setdefault("MAX_FRAMES", "3")
        return agent.GeminiLLM()
    if prov == "groq":
        os.environ.setdefault("MAX_IMAGES", "3")
        return agent.GroqLLM()
    return agent.AnthropicLLM()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="use the 37 sample requests")
    ap.add_argument("--limit", type=int, default=None, help="only the first N requests")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    reqs = dl.load_requests(sample=a.sample)[: a.limit]
    out = Path(a.out) if a.out else (ROOT / ("sample_run_output.csv" if a.sample else "output.csv"))
    run(reqs, make_llm(), out, a.workers, CODE / (".cache_sample" if a.sample else ".cache"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
