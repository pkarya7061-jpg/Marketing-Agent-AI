# Are the Campaigns Working? — Solution Documentation

This directory (`code/`) contains the complete agent, multimodal creative inspector, deterministic metrics/allocation engine, and evaluator for the **HackerRank Orchestrate December 2026 ("Are the Campaigns Working?")** challenge.

## Architecture

- **`config.py`**: Resolves repository/dataset/output paths and loads `GEMINI_API_KEY` and `GEMINI_MODEL` from environment variables or local `.env` / `Key.env` / `.env.local` files (never hardcoded or packaged).
- **`data_loader.py`**: Loads all 8 SQLite tables (`case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`, `ads`) and the 30 campaign briefs (`dataset/campaign_briefs/`). Enforces strict `reported_on <= as_of` cutoff filtering and resolves latest reports per `(delivery_id, event/metric)` and `(scope_id, ad_id)`.
- **`media_inspector.py`**: Uses Gemini multimodal inspection on `.jpg` images and `.mp4` videos (with thread-safe caching in `code/.cache/media_descriptions.json`) to extract visible copy, visual elements, and video timestamps, and verifies placement trafficking compliance rules directly against played video segments and images.
- **`calculator.py`**: Deterministically pools multi-delivery cohorts, computes primary (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) and secondary metrics, evaluates secondary limits, handles unresolved cohort worst-case bounds, minimum confirmed outcome thresholds, signed per-unit contributions, indivisible block reservations, and test pricing/capacity/deadline feasibility, and solves optimal budget allocations within scope and ad limits.
- **`agent.py`**: Combines the retrieved evidence, multimodal inspections, and deterministic calculations into batched Gemini structured-reasoning calls (`batch_size=5` by default) to generate `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, and `rationale`, then deterministically validates and reconciles all outputs.
- **`gemini_client.py`**: Python stdlib REST client (`urllib.request`) for Google Gemini with sliding-window RPM rate limiting, exponential backoff + `retryDelay` handling on HTTP 429/5xx, and thread-safe token & cost tracking.
- **`main.py`**: CLI entry point that runs all 500 scored requests in `dataset/marketing_requests.csv`, writes `output.csv` at the repository root (UTF-8, LF line endings, compact JSON), saves per-case traces to `code/traces/scored_traces.jsonl`, and writes usage stats to `code/traces/usage_stats.json`.
- **`evaluation/main.py`**: Independent evaluator checking CSV schema/line endings, `as_of` cutoff compliance, metric accuracy against SQLite, A/B comparison coverage, test feasibility, creative/citation grounding, and budget/eligibility constraints. Outputs `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup & Configuration

- **Python**: Python 3.10+ (tested on Python 3.14.7). No external `pip` packages are required (`code/requirements.txt` uses Python standard library modules only).
- **API Key**: Copy `code/.env.example` to `.env` in the repository root (or set environment variables directly):

```bash
export GEMINI_API_KEY="your_api_key_here"
export GEMINI_MODEL="gemini-3.5-flash-lite"
# Optional: adjust RPM limit if using a paid tier (default is 13 for Free Tier safety)
export GEMINI_RPM="13"
```

## How to Run

From the repository root:

### 1. Run Unit Tests & Sample Verification (37 sample cases)
```bash
python code/test_agent_core.py -v
python code/run_sample_check.py
```

### 2. Generate `output.csv` (500 scored requests)
```bash
python3 code/main.py
```
On Windows:
```powershell
python code/main.py
```
Optional flags: `--workers 4`, `--batch-size 5`, `--rpm 13`, `--no-resume` (start fresh without trace checkpoint).

### 3. Run the Evaluator & Generate Reports
```bash
python code/evaluation/main.py
```
This writes:
- `code/evaluation/evaluation.md` — one verdict (`PASS`/`FAIL`) per scored `case_id` across Evidence, Reasoning, and Decision checks.
- `code/evaluation/usage_report.md` — model calls, input/output/total tokens, averages per request, and estimated costs from the final scored run.

## How Comparisons, Evaluation, and Nondeterminism Are Handled

- **A/B Comparisons (`comparisons_json`)**: All completed A/B comparisons (`ab_tests.sqlite`) available by `as_of` are retrieved, linked to their arm deliveries and metrics, and summarized with `status: "analyzed"`. When multiple elements changed simultaneously (confounded arms), the agent credits only the full tested bundle and proposes a follow-up `status: "proposed"` test isolating one variable. When test pricing, capacity, or deadlines are provided in `ad_limits.reason` or `question`, `calculator.py` deterministically computes `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline`.
- **Evaluator Review**: `code/evaluation/main.py` re-queries SQLite independently for every scored `case_id`, verifies zero post-cutoff (`reported_on > as_of`) leaks, checks every `decision_metrics_json` entry within 0.02 tolerance, validates all `source_id` citations, checks completed and proposed comparison rules, and verifies budget reconciliation and scope/ad limits.
- **Reproducibility & Nondeterminism**: All quantitative fields (`allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, test cost/deadline feasibility, and `source_id` validation) are 100% deterministic. Gemini calls (`temperature=0.0`) generate `creative_recommendations_json`, qualitative comparison text, citation details, and `rationale`; minor wording variations may occur across model runs, and API token costs scale with `GEMINI_INPUT_COST_PER_1M` / `GEMINI_OUTPUT_COST_PER_1M`. When running from a cold cache (without `code/.cache/media_descriptions.json`), `MediaInspector` performs ~75 one-time multimodal calls to inspect unique images and videos before caching them.
