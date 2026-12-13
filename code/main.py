"""CLI entry point for running the campaign analysis agent across marketing requests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from config import (
    DEFAULT_INPUT_CSV,
    DEFAULT_OUTPUT_CSV,
    DEFAULT_TRACES_PATH,
    DEFAULT_USAGE_JSON_PATH,
    load_runtime_settings,
)
from data_loader import CampaignDataStore
from gemini_client import GeminiClient, UsageTracker
from media_inspector import MediaInspector

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def run_pipeline(
    input_csv: Path = DEFAULT_INPUT_CSV,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    traces_path: Path = DEFAULT_TRACES_PATH,
    usage_json_path: Path = DEFAULT_USAGE_JSON_PATH,
    workers: int = 4,
    batch_size: int = 5,
    max_rpm: int = 0,
    limit: int = 0,
    resume: bool = True,
) -> Dict[str, Any]:
    settings = load_runtime_settings()
    rpm = max_rpm if max_rpm > 0 else int(settings.get("rpm", "13"))
    tracker = UsageTracker(
        input_cost_per_1m=float(settings["input_cost_per_1m"]),
        output_cost_per_1m=float(settings["output_cost_per_1m"]),
    )
    gemini = GeminiClient(
        api_key=settings["api_key"],
        model=settings["model"],
        usage_tracker=tracker,
        max_rpm=rpm,
    )
    store = CampaignDataStore()
    inspector = MediaInspector(gemini=gemini)
    agent = CampaignAgent(store=store, gemini=gemini, media_inspector=inspector)

    requests = store.load_requests(input_csv)
    if limit > 0:
        requests = requests[:limit]

    total = len(requests)
    completed: Dict[str, Dict[str, Any]] = {}
    if resume and traces_path.is_file():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    tr = json.loads(line)
                    cid = tr.get("case_id")
                    if cid and isinstance(tr.get("output_row"), dict):
                        completed[cid] = {"row": tr["output_row"], "trace": tr}
                except Exception:
                    pass

    pending = [r for r in requests if r["case_id"] not in completed]
    print(
        f"Running CampaignAgent on {total} requests ({len(completed)} cached, {len(pending)} pending) "
        f"using model={settings['model']} (workers={workers}, batch_size={batch_size}, rpm={rpm})...",
        flush=True,
    )
    t0 = time.monotonic()

    traces_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and traces_path.exists():
        traces_path.unlink()

    if pending:
        batches = [pending[i : i + max(1, batch_size)] for i in range(0, len(pending), max(1, batch_size))]
        done_count = len(completed)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {pool.submit(agent.run_batch, b): b for b in batches}
            for fut in as_completed(future_map):
                batch_outs = fut.result()
                with traces_path.open("a", encoding="utf-8", newline="\n") as tf:
                    for item in batch_outs:
                        cid = item["row"]["case_id"]
                        completed[cid] = item
                        tf.write(json.dumps(item["trace"], ensure_ascii=False) + "\n")
                done_count += len(batch_outs)
                elapsed = time.monotonic() - t0
                print(f"  Progress: {done_count}/{total} ({elapsed:.1f}s)", flush=True)

    ordered_rows: List[Dict[str, Any]] = [completed[r["case_id"]]["row"] for r in requests]
    ordered_traces: List[Dict[str, Any]] = [completed[r["case_id"]]["trace"] for r in requests]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in ordered_rows:
            writer.writerow(row)

    # Rewrite traces in deterministic request order
    with traces_path.open("w", encoding="utf-8", newline="\n") as tf:
        for tr in ordered_traces:
            tf.write(json.dumps(tr, ensure_ascii=False) + "\n")

    usage_summary = tracker.summarize(num_requests=total)
    # Merge prior usage if this was a resumed run with 0 or partial calls
    if len(completed) > len(pending) and usage_json_path.is_file() and pending:
        try:
            prev = json.loads(usage_json_path.read_text(encoding="utf-8"))
            usage_summary["total_calls"] += prev.get("total_calls", 0)
            usage_summary["total_input_tokens"] += prev.get("total_input_tokens", 0)
            usage_summary["total_output_tokens"] += prev.get("total_output_tokens", 0)
            usage_summary["total_tokens"] += prev.get("total_tokens", 0)
            denom = max(1, total)
            usage_summary["avg_tokens_per_request"] = round(usage_summary["total_tokens"] / denom, 2)
            usage_summary["avg_input_tokens_per_request"] = round(usage_summary["total_input_tokens"] / denom, 2)
            usage_summary["avg_output_tokens_per_request"] = round(usage_summary["total_output_tokens"] / denom, 2)
            est = (usage_summary["total_input_tokens"] / 1_000_000.0) * usage_summary["input_cost_per_1m_usd"] + (
                usage_summary["total_output_tokens"] / 1_000_000.0
            ) * usage_summary["output_cost_per_1m_usd"]
            usage_summary["estimated_total_cost_usd"] = round(est, 6)
            usage_summary["estimated_cost_per_request_usd"] = round(est / denom, 6)
            # Merge per-model breakdown
            merged_models: Dict[str, Dict[str, Any]] = {}
            for m in prev.get("models", []) + usage_summary.get("models", []):
                key = f"{m['provider']}:{m['model']}"
                if key not in merged_models:
                    merged_models[key] = {
                        "provider": m["provider"],
                        "model": m["model"],
                        "calls": m.get("calls", 0),
                        "input_tokens": m.get("input_tokens", 0),
                        "output_tokens": m.get("output_tokens", 0),
                        "total_tokens": m.get("total_tokens", 0),
                        "purposes": dict(m.get("purposes", {})),
                        "estimated_cost_usd": m.get("estimated_cost_usd", 0.0),
                    }
                else:
                    b = merged_models[key]
                    b["calls"] += m.get("calls", 0)
                    b["input_tokens"] += m.get("input_tokens", 0)
                    b["output_tokens"] += m.get("output_tokens", 0)
                    b["total_tokens"] += m.get("total_tokens", 0)
                    for pk, pv in m.get("purposes", {}).items():
                        b["purposes"][pk] = b["purposes"].get(pk, 0) + pv
                    b["estimated_cost_usd"] = round(
                        (b["input_tokens"] / 1_000_000.0) * usage_summary["input_cost_per_1m_usd"]
                        + (b["output_tokens"] / 1_000_000.0) * usage_summary["output_cost_per_1m_usd"],
                        6,
                    )
            usage_summary["models"] = list(merged_models.values())
        except Exception:
            pass
    elif not pending and usage_json_path.is_file():
        usage_summary = json.loads(usage_json_path.read_text(encoding="utf-8"))

    usage_json_path.parent.mkdir(parents=True, exist_ok=True)
    usage_json_path.write_text(json.dumps(usage_summary, indent=2), encoding="utf-8")

    print(
        f"Done in {time.monotonic() - t0:.1f}s. Wrote {len(ordered_rows)} rows to {output_csv}. "
        f"Tokens={usage_summary['total_tokens']} (est. ${usage_summary['estimated_total_cost_usd']:.4f}).",
        flush=True,
    )
    return usage_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the December 2026 Marketing Campaign Agent.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV, help="Input CSV path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV, help="Output CSV path")
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES_PATH, help="Traces JSONL path")
    parser.add_argument("--usage-json", type=Path, default=DEFAULT_USAGE_JSON_PATH, help="Usage summary JSON path")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads")
    parser.add_argument("--batch-size", type=int, default=5, help="Requests per Gemini reasoning call")
    parser.add_argument("--rpm", type=int, default=0, help="Max Gemini API requests per minute (0 = config/default)")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of requests (0 = all)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing trace checkpoint and run fresh")
    args = parser.parse_args()

    run_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        traces_path=args.traces,
        usage_json_path=args.usage_json,
        workers=args.workers,
        batch_size=args.batch_size,
        max_rpm=args.rpm,
        limit=args.limit,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
