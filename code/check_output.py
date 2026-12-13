import csv, json, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "output.csv"
raw = out.read_bytes()
problems = []
if b"\r\n" in raw:
    problems.append("CRLF line endings found")
text = raw.decode("utf-8")
rows = list(csv.DictReader(text.splitlines(True)))
template = next(csv.reader(open(root / "dataset" / "output.csv", encoding="utf-8")))
header = next(csv.reader(text.splitlines(True)))
if header != template:
    problems.append(f"header differs: {header} vs {template}")
want = [r["case_id"] for r in csv.DictReader(open(root / "dataset" / "marketing_requests.csv", encoding="utf-8"))]
got = [r["case_id"] for r in rows]
if got != want:
    problems.append(f"case ids differ: {len(got)} rows vs {len(want)} requests; missing {sorted(set(want) - set(got))[:5]}; extra {sorted(set(got) - set(want))[:5]}")
for r in rows:
    for k, v in r.items():
        if k.endswith("_json"):
            try:
                x = json.loads(v)
                if not isinstance(x, list):
                    problems.append(f"{r['case_id']}.{k} is not an array")
            except Exception as e:
                problems.append(f"{r['case_id']}.{k} is not valid JSON ({e})")
    if not r["rationale"].strip():
        problems.append(f"{r['case_id']} has an empty rationale")
print("records:", len(rows))
print("PROBLEMS:" if problems else "no problems found")
for p in problems[:30]:
    print(" -", p)
