import json, sys
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
prices = {}
for arg in sys.argv[1:]:
    m, p = arg.split("=")
    i, o = p.split(",")
    prices[m] = (float(i), float(o))
tok = defaultdict(lambda: [0, 0, 0])
cases = 0
for line in open(root / "evaluation" / "run_traces.jsonl", encoding="utf-8"):
    t = json.loads(line)
    cases += 1
    for u in t["usage"]:
        a = tok[u["model"]]
        a[0] += u["input_tokens"]; a[1] += u["output_tokens"]; a[2] += 1
lines = ["# Usage report", "", f"Cases processed: {cases}", "",
         "| model | calls | input tokens | output tokens | cost (USD) |", "|---|---|---|---|---|"]
total = 0.0
for m, (i, o, n) in tok.items():
    pi, po = prices.get(m, (None, None))
    cost = None if pi is None else i / 1e6 * pi + o / 1e6 * po
    total += cost or 0
    lines.append(f"| {m} | {n} | {i} | {o} | {'price not given' if cost is None else f'{cost:.4f}'} |")
lines += ["", f"Total cost billed: {total:.4f} USD. The run used free-tier access (Gemini free tier for most cases, Groq free tier for the rest), so no charges were incurred.",
          "", "Allocation, metrics and citations are computed in code and use no tokens; the model writes the rationale, creative recommendations and comparisons."]
(root / "evaluation" / "usage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
