"""Verify the agent and evaluator against the 37 worked sample cases."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR, TRACES_DIR
from evaluation.main import run_evaluation
from main import run_pipeline


def main() -> None:
    sample_in = DATASET_DIR / "sample_marketing_requests.csv"
    sample_ref = DATASET_DIR / "sample_output.csv"
    sample_out = TRACES_DIR / "sample_generated_output.csv"
    sample_traces = TRACES_DIR / "sample_traces.jsonl"
    sample_usage = TRACES_DIR / "sample_usage.json"
    sample_eval_md = TRACES_DIR / "sample_evaluation.md"
    sample_usage_md = TRACES_DIR / "sample_usage_report.md"

    run_pipeline(
        input_csv=sample_in,
        output_csv=sample_out,
        traces_path=sample_traces,
        usage_json_path=sample_usage,
        workers=3,
        batch_size=5,
        resume=False,
    )

    rc = run_evaluation(
        input_csv=sample_in,
        output_csv=sample_out,
        traces_path=sample_traces,
        usage_json_path=sample_usage,
        eval_md_path=sample_eval_md,
        usage_md_path=sample_usage_md,
    )

    with sample_ref.open("r", encoding="utf-8") as f:
        ref = {r["case_id"]: r for r in csv.DictReader(f)}
    with sample_out.open("r", encoding="utf-8") as f:
        gen = {r["case_id"]: r for r in csv.DictReader(f)}

    alloc_match = 0
    unalloc_match = 0
    for cid, rr in ref.items():
        gr = gen[cid]
        ra = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(rr["allocations_json"])}
        ga = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(gr["allocations_json"])}
        if ra == ga:
            alloc_match += 1
        else:
            print(f"Allocation diff on {cid}: got={ga} vs ref={ra}")
        if abs(float(rr["unallocated_budget_usd"]) - float(gr["unallocated_budget_usd"])) < 1e-6:
            unalloc_match += 1

    print(f"Sample check: allocations matched {alloc_match}/{len(ref)}, unallocated matched {unalloc_match}/{len(ref)}, eval_rc={rc}")
    if rc != 0 or alloc_match != len(ref):
        sys.exit(1)


if __name__ == "__main__":
    main()
