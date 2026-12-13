# Campaign budget agent

Plans a budget decision for each request in `dataset/marketing_requests.csv` and writes `output.csv` at the repository root.

## Design

Numbers and rules are computed in code; the model writes the explanation.

- `campaign_agent/data_layer.py` loads briefs, scopes, deliveries, outcomes, secondary reports, ad limits, A/B tests and video segments, filtered to `reported_on <= as_of`. It computes cost per outcome and secondary rates from numerators and denominators, and marks results confirmed, pending or unavailable.
- `campaign_agent/policy.py` decides which ad/scope pairs may be funded (eligible scope, confirmed outcomes, secondary limit met).
- `campaign_agent/allocator.py` allocates the budget: lowest cost per outcome first, filled up to the scope cap, the ad limit and the remaining budget. Anything unsupported stays unallocated. It reproduces all 37 official sample allocations.
- `campaign_agent/validator.py` checks budget, caps, eligibility and ad limits on every plan.
- `campaign_agent/agent.py` builds the prompt (exact metrics, rejected pairs with reasons, funnel shares, secondary-limit cushions, completed A/B arms, video segment tables, a few images and video frames cut with ffmpeg at segment midpoints) and asks the model for the rationale, creative recommendations and comparisons. Code then fixes the details that must be exact: video references become the segment timestamps, analyzed comparisons use the real arm ids, evidence ids are checked against what is visible at `as_of`, and decision metrics are computed in code. If the model fails, the case gets a code-written rationale and is retried on the next run.

## How comparisons are used

Completed A/B tests visible at `as_of` are shown with per-arm results. The model may credit a creative element only when the test isolated it. Requests that ask for a next test get a proposed comparison with arms, the varied element, what is held fixed and a decision rule built from the request's own metric and limit. Pending results are reported with their settle date and never change today's plan.

## Setup

    python3 -m pip install google-genai groq anthropic
    export GEMINI_API_KEY="..."      # never commit keys
    ffmpeg must be on PATH (video frames)

## Reproduce

From the repository root:

    LLM_PROVIDER=gemini GEMINI_MODEL=gemini-3.1-flash-lite python3 code/main.py --workers 3
    python3 code/evaluate.py output.csv
    python3 code/usage_report.py "gemini-3.1-flash-lite=IN,OUT"

`LLM_PROVIDER=groq` (with `GROQ_API_KEY`, `GROQ_MODEL`) and Anthropic are also supported. Sample run: add `--sample`. Finished cases are cached in `code/.cache`; delete it for a fresh run.

## Evaluator

`code/evaluate.py` reviews each case on three axes and writes `code/evaluation/evaluation.md`: evidence (cited ids exist and are visible at `as_of`, video claims carry timestamps, analyzed comparisons exist), reasoning (numbers quoted, pending results and failed limits mentioned, no references to the prompt) and decision (budget, caps, eligibility, ad limits, metrics coverage, allocation equal to the cost-ranked fill). Checks are rule-based and do not judge creative quality. `code/compare.py` compares a sample run with the official sample allocations.

## Nondeterminism

Allocation, metrics, citations and validation are deterministic. Model wording, creative suggestions and test designs vary between runs even at temperature 0, and the model provider can change between runs; `evaluation/run_traces.jsonl` records which model answered each case. Cases whose model call failed carry a code-written rationale.

## Layout

The code expects the supplied `dataset/` folder next to `code/` (`code/../dataset`). Run commands from the folder that contains both `code/` and `dataset/`. Install dependencies with `python3 -m pip install -r code/requirements.txt`.

## Special request families (allocation)

Most requests are allocated by a greedy rule (lowest cost per outcome first, up to each scope cap, ad limit and the remaining budget).
Three request types state their own formulas in the request text, so `campaign_agent/special.py` follows those formulas instead:

- Full-budget reservations: pick at most one by projected net value (floor(price x outcomes / spend) x (contribution - incentive) - price), or leave the budget unallocated if none is positive.
- Signed blocks: book one complete block at its signed price, choosing the most projected outcomes.
- Per-ad unit values in the text: rank by net value per dollar using each ad's stated value.

These families are detected from phrases in the request text, never from case ids. For net_value requests `decision_metrics_json` reports USD (outcomes x unit value - spend), as in the official samples.

Known gap: cases 642 and 643 have unresolved cohort records and use the generic rule.

## Layout

`code.zip` holds the contents of the repo's `code/` directory at the archive root. To reproduce, extract it into `code/` of the starter repo checkout (next to `dataset/`) and run the commands above from the repo root.
