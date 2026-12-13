# AI-Powered Campaign Budget Allocation Agent

An AI-assisted campaign budget allocation system built for the **HackerRank Orchestrate – December 2026** challenge, *Are the Campaigns Working?*

The system analyzes campaign performance and allocates a client's remaining advertising budget across eligible ads and audience scopes.

## Project Overview

**Core principle: Deterministic code handles decisions and financial calculations; AI generates explanations and recommendations.**

The system uses deterministic Python logic to calculate campaign metrics, enforce budget constraints, validate allocations, and select eligible advertising opportunities.

An LLM generates decision explanations, creative recommendations, and A/B testing proposals. Critical values such as allocation amounts, evidence IDs, comparison IDs, and timestamps are verified or calculated by code.

This separation keeps financial decisions independent of generated model text.

## Key Features

- Campaign performance analysis using historical delivery and outcome data.
- Budget allocation based on cost per outcome and eligibility constraints.
- Reporting-date filtering to prevent the use of future information.
- Special handling for request-specific allocation formulas.
- Budget, scope-cap, eligibility, and advertising-limit validation.
- AI-generated explanations and creative recommendations.
- A/B testing analysis and experiment proposals.
- Fallback explanations when model calls fail.
- Evaluation and comparison utilities.

## Architecture

| Module | Responsibility |
|---|---|
| `data_layer.py` | Loads and processes campaign data, metrics, and reporting cutoffs. |
| `policy.py` | Determines eligible ad and audience-scope combinations. |
| `allocator.py` | Performs deterministic budget allocation. |
| `special.py` | Handles three request-specific allocation families. |
| `validator.py` | Validates budget constraints and allocation rules. |
| `agent.py` | Coordinates LLM interactions, explanations, and recommendations. |

### Allocation Strategy

Most requests use a greedy allocation strategy:

1. Identify eligible ad and audience-scope combinations.
2. Calculate confirmed campaign performance metrics.
3. Rank eligible opportunities by cost per outcome.
4. Allocate budget while respecting scope caps, ad limits, and remaining budget.
5. Validate the resulting allocation.

Unsupported opportunities remain unallocated.

### Special Request Handling

Three request families use formulas specified in the request text:

- **Full-budget reservations:** Select at most one option using projected net value.
- **Signed blocks:** Select one complete block at its signed price.
- **Per-ad unit values:** Rank advertising options by net value per dollar.

These request families are identified through request-text patterns rather than case IDs.

## Technology Stack

- Python
- Google GenAI
- Groq
- Anthropic
- Large Language Models
- JSON / JSONL
- ffmpeg

## Evaluation Results

The project includes evaluation and comparison utilities.

Reported results:

- Reproduced all **37 official sample allocations**.
- Matched the official net-value examples.
- Processed **500 evaluation cases**.
- Received 500/500 checks from the project's rule-based evaluator.

**Evaluation caveat:** The evaluator checks rule consistency, not creative quality, and is not an independent judge. Its score should not be interpreted as proof of complete correctness.

The final recorded model usage included:

- Gemini: `gemini-3.1-flash-lite` — 478 calls.
- Groq: `qwen/qwen3.8-27b` — 22 calls.

Detailed reports are available in `code/evaluation/`.

## Project Structure

```text
campaign-allocation-agent/
│
├── README.md
├── .gitignore
│
└── code/
    ├── campaign_agent/
    │   ├── agent.py
    │   ├── allocator.py
    │   ├── data_layer.py
    │   ├── policy.py
    │   ├── special.py
    │   └── validator.py
    │
    ├── evaluation/
    │   ├── evaluation.md
    │   ├── run_traces.jsonl
    │   └── usage_report.md
    │
    ├── main.py
    ├── evaluate.py
    ├── compare.py
    ├── check_output.py
    ├── usage_report.py
    └── requirements.txt
```

## Setup and Execution

The campaign dataset is not included in this repository. You must obtain the supplied dataset from the HackerRank challenge starter repository.

The expected working directory contains both `code/` and `dataset/`.

Install dependencies:

```bash
python3 -m pip install -r code/requirements.txt
```

Install ffmpeg and ensure it is available in your system PATH.

Configure your API credentials using environment variables. For example:

```bash
export GEMINI_API_KEY="your-api-key"
```

Never commit API keys or other credentials.

Run the agent:

```bash
LLM_PROVIDER=gemini \
GEMINI_MODEL=gemini-3.1-flash-lite \
python3 code/main.py --workers 3
```

Evaluate the output:

```bash
python3 code/evaluate.py output.csv
```

Generate the model usage report:

```bash
python3 code/usage_report.py \
  "gemini-3.1-flash-lite=0,0" \
  "qwen/qwen3.8-27b=0,0"
```

The usage-report arguments represent input and output prices per million tokens. Provider configuration and model names can be adjusted through environment variables.

## Known Limitations

- Only three of the 37 official samples use a non-cost objective, limiting the sample evidence for alternative objective handling.
- Cases 642 and 643 contain unresolved cohort records and use the generic allocation rule.
- Special request detection relies on phrases in request text, so differently worded requests may fall back to generic allocation.
- Creative recommendations and A/B testing text were primarily generated using smaller free-tier models and were spot-checked manually.
- The evaluator is self-built and rule-based, not an independent judge.
- Multiple model providers were used because of free-tier rate limits.

## Future Improvements

- Improve request classification to handle paraphrased instructions.
- Introduce independent reference-based allocation tests.
- Use decimal arithmetic for financial calculations.
- Improve handling of unresolved cohort records.
- Strengthen evaluation of generated explanations and recommendations.

---

**Author:** Manjunathava016
**Project:** HackerRank Orchestrate – December 2026
