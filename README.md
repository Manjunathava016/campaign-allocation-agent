# Campaign budget agent

An agent that decides how to split a client's remaining ad budget across ads and audience scopes. It was built for HackerRank Orchestrate (December 2026 edition, "Are the Campaigns Working?"). The dataset is synthetic and comes from the challenge's starter repository, so it is not included here.

**Core idea: code decides the numbers and the money; the model writes the explanation.** For each request, deterministic code computes every metric, applies the reporting cutoff, enforces the hard limits and allocates the budget. A language model then writes the rationale, creative recommendations and A/B test proposals, and code fixes the details that must be exact (timestamps, comparison ids, evidence ids). A model failure can therefore never put money in the wrong place.

## Design

- `code/campaign_agent/data_layer.py` loads briefs, scopes, deliveries, outcomes, secondary reports, ad limits, A/B tests and video segments, filtered to `reported_on <= as_of`. It computes cost per outcome and secondary rates from numerators and denominators, and marks results confirmed, pending or unavailable.
- `code/campaign_agent/policy.py` decides which ad/scope pairs may be funded (eligible scope, confirmed outcomes, secondary limit met).
- `code/campaign_agent/allocator.py` allocates the budget: lowest cost per outcome first, filled up to the scope cap, the ad limit and the remaining budget. Anything unsupported stays unallocated.
- `code/campaign_agent/special.py` handles three request types whose text states its own formulas (see below).
- `code/campaign_agent/validator.py` checks budget, caps, eligibility and ad limits on every plan.
- `code/campaign_agent/agent.py` builds the prompt (exact metrics, rejected pairs with reasons, funnel shares, secondary-limit cushions, completed A/B arms, video segment tables, a few images and video frames cut with ffmpeg at segment midpoints) and asks the model for the rationale, creative recommendations and comparisons. Code then makes the exact details correct: video references become the segment timestamps, analyzed comparisons use the real arm ids, evidence ids are checked against what is visible at `as_of`, and decision metrics are computed in code. If the model fails, the case gets a code-written rationale and is retried on the next run.

## Special request families

Most requests use the greedy rule above. Three request types state their own formulas in the request text, so `special.py` follows those formulas instead:

- **Full-budget reservations:** pick at most one option by projected net value, `floor(price x outcomes / spend) x (contribution - incentive) - price`, or leave the budget unallocated if none is positive.
- **Signed blocks:** book one complete block at its signed price, choosing the one with the most projected outcomes.
- **Per-ad unit values in the text:** rank by net value per dollar using each ad's stated value.

These families are detected from phrases in the request text, never from case ids. For `net_value` requests, `decision_metrics_json` reports USD (outcomes x unit value - spend), as in the official samples.

## How comparisons are used

Completed A/B tests visible at `as_of` are shown to the model with per-arm results. It may credit a creative element only when the test isolated it. Requests that ask for a next test get a proposed comparison with arms, the varied element, what is held fixed and a decision rule built from the request's own metric and limit. Pending results are reported with their settle date and never change today's plan.

## Verification

- The allocator reproduces all 37 official sample allocations.
- The net_value metric matches the official examples exactly (for example 436, 343, 727 and 345 USD in the sample cases).
- A rule-based evaluator (below) scores every case. It checks consistency with the rules, not creative quality. It also did not catch an early net_value reporting error, so treat its 500/500 as a consistency check, not proof of correctness.
- The final run used free-tier models: 478 calls on Gemini (`gemini-3.1-flash-lite`) and 22 on Groq (`qwen/qwen3.8-27b`). See `code/evaluation/usage_report.md`.

## Setup

You need the supplied `dataset/` folder next to `code/`. The simplest way is to start from the challenge's starter repository and drop this code in:

    git clone https://github.com/interviewstreet/hackerrank-orchestrate-december26.git
    cd hackerrank-orchestrate-december26
    git clone https://github.com/Manjunathava016/campaign-allocation-agent.git /tmp/campaign-agent
    cp -R /tmp/campaign-agent/code/. code/
    python3 -m pip install -r code/requirements.txt
    export GEMINI_API_KEY="..."      # never commit keys

`ffmpeg` must be on your PATH for video frames.

## Reproduce

From the repository root (the folder that contains both `code/` and `dataset/`):

    LLM_PROVIDER=gemini GEMINI_MODEL=gemini-3.1-flash-lite python3 code/main.py --workers 3
    python3 code/evaluate.py output.csv
    python3 code/usage_report.py "gemini-3.1-flash-lite=0,0" "qwen/qwen3.8-27b=0,0"

The two numbers per model are input and output price per million tokens. Free tiers cost 0. `LLM_PROVIDER=groq` (with `GROQ_API_KEY`, `GROQ_MODEL`) and Anthropic are also supported. For a sample run, add `--sample`. Finished cases are cached in `code/.cache`; delete it for a fresh run.

## Evaluator

`code/evaluate.py` reviews each case on three axes and writes `code/evaluation/evaluation.md`: evidence (cited ids exist and are visible at `as_of`, video claims carry timestamps, analyzed comparisons exist), reasoning (numbers quoted, pending results and failed limits mentioned, no references to the prompt) and decision (budget, caps, eligibility, ad limits, metrics coverage, allocation equal to the computed plan). Checks are rule-based and do not judge creative quality. `code/compare.py` compares a sample run with the official sample allocations.

## Nondeterminism

Allocation, metrics, citations and validation are deterministic. Model wording, creative suggestions and test designs vary between runs even at temperature 0, and the model provider can change between runs; `code/evaluation/run_traces.jsonl` records which model answered each case. Cases whose model call failed carry a code-written rationale.

## Known limitations

- Only 3 of the 37 official samples use a non-cost objective, so the evidence for `net_value` and `max_confirmed_outcomes` handling is thin compared with the roughly 82 such requests in the full set.
- Cases 642 and 643 have unresolved cohort records and use the generic rule.
- The special request families are recognised by phrases in the request text, so a differently worded request of the same kind would fall back to the generic rule.
- The creative and A/B text came mostly from small free-tier models and was only spot-checked by hand.
- The evaluator is self-built and rule-based, not an independent judge.
- The run mixed two model providers because of free-tier rate limits.
