"""Full-run evaluator for the December 2026 Marketing Campaign Agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from calculator import analyze_and_allocate
from config import (
    DEFAULT_EVAL_MD_PATH,
    DEFAULT_INPUT_CSV,
    DEFAULT_OUTPUT_CSV,
    DEFAULT_TRACES_PATH,
    DEFAULT_USAGE_JSON_PATH,
    DEFAULT_USAGE_MD_PATH,
)
from data_loader import CampaignDataStore

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def _collect_future_ids(store: CampaignDataStore, req: Dict[str, str]) -> set[str]:
    """Identify IDs whose reported_on > as_of so cutoff leaks can be detected."""
    as_of = req["as_of"]
    future: set[str] = set()
    scopes = store.scopes_by_case.get(req["case_id"], [])
    for s in scopes:
        sid = s["scope_id"]
        for al in store.ad_limits_by_scope.get(sid, []):
            if al.get("reported_on") and al["reported_on"] > as_of:
                future.add(al["limit_id"])
        for d in store.deliveries_by_scope.get(sid, []):
            did = d["delivery_id"]
            for r in store.outcomes_by_delivery.get(did, []):
                if r.get("reported_on") and r["reported_on"] > as_of:
                    future.add(r["report_id"])
            for r in store.secondary_by_delivery.get(did, []):
                if r.get("reported_on") and r["reported_on"] > as_of:
                    future.add(r["report_id"])
            for r in store.ab_by_delivery.get(did, []):
                if r.get("reported_on") and r["reported_on"] > as_of:
                    future.add(r["comparison_id"])
            for r in store.video_segments_by_delivery.get(did, []):
                if r.get("reported_on") and r["reported_on"] > as_of:
                    future.add(r["segment_report_id"])
    return future


def evaluate_case(
    store: CampaignDataStore,
    req: Dict[str, str],
    row: Optional[Dict[str, str]],
    trace: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    cid = req["case_id"]
    if row is None:
        return {
            "case_id": cid,
            "verdict": "FAIL",
            "evidence": "FAIL",
            "reasoning": "FAIL",
            "decision": "FAIL",
            "reason": "Missing output row in output.csv.",
        }

    issues: List[str] = []
    ev_ok = True
    rs_ok = True
    dc_ok = True

    # Parse JSON columns
    parsed: Dict[str, Any] = {}
    for col in JSON_COLS:
        raw = row.get(col, "")
        if "\n" in raw or "\r" in raw:
            rs_ok = False
            issues.append(f"{col} contains newline")
        try:
            val = json.loads(raw)
            if not isinstance(val, list):
                rs_ok = False
                issues.append(f"{col} is not a JSON array")
                val = []
            parsed[col] = val
        except Exception as e:
            rs_ok = False
            issues.append(f"{col} invalid JSON: {e}")
            parsed[col] = []

    bundle = store.get_case_bundle(req)
    future_ids = _collect_future_ids(store, req)
    traf_results = (trace or {}).get("trafficking_results") or {}
    expected = analyze_and_allocate(bundle, trafficking_results=traf_results)

    # Build valid source ID set
    valid_sources = {cid, req["campaign_id"]}
    for s in bundle["scopes"]:
        valid_sources.add(s["scope_id"])
    for al in bundle["ad_limits"].values():
        valid_sources.add(al["limit_id"])
    for comp_id in bundle["comparisons"]:
        valid_sources.add(comp_id)
    for ad_id in bundle["ads"]:
        valid_sources.add(ad_id)
    for did, rec in bundle["delivery_records"].items():
        valid_sources.add(did)
        for r in rec["outcome_reports"]:
            valid_sources.add(r["report_id"])
        for r in rec["secondary_reports"]:
            valid_sources.add(r["report_id"])
        for r in rec["video_segments"]:
            valid_sources.add(r["segment_report_id"])

    # 1. Evidence checks
    if not bundle["brief"]:
        ev_ok = False
        issues.append("Campaign brief not found")
    cited_ids = [e.get("source_id") for e in parsed["evidence_refs_json"] if isinstance(e, dict)]
    if not cited_ids:
        ev_ok = False
        issues.append("Empty evidence_refs_json")
    leaked = [sid for sid in cited_ids if sid in future_ids]
    if leaked:
        ev_ok = False
        issues.append(f"Cutoff leak in evidence_refs_json: {leaked}")
    invalid_cites = [sid for sid in cited_ids if sid not in valid_sources]
    if invalid_cites:
        ev_ok = False
        issues.append(f"Unknown source_ids cited: {invalid_cites}")

    # 2. Reasoning checks
    # Compare decision_metrics_json against expected
    exp_dm = {
        (d["ad_variant_id"], d["scope"]["scope_id"]): d
        for d in expected["decision_metrics_json"]
    }
    got_dm = {
        (d.get("ad_variant_id"), (d.get("scope") or {}).get("scope_id")): d
        for d in parsed["decision_metrics_json"]
        if isinstance(d, dict)
    }
    if set(exp_dm.keys()) != set(got_dm.keys()):
        rs_ok = False
        issues.append(f"decision_metrics_json keys mismatch: expected={len(exp_dm)}, got={len(got_dm)}")
    else:
        for k, ed in exp_dm.items():
            gd = got_dm[k]
            ep = ed["primary"]["value"]
            gp = (gd.get("primary") or {}).get("value")
            if (ep is None) != (gp is None) or (ep is not None and abs(float(ep) - float(gp)) > 0.02):
                rs_ok = False
                issues.append(f"Primary value mismatch for {k}: {gp} != {ep}")
            es = ed["secondary"]["value"]
            gs = (gd.get("secondary") or {}).get("value")
            if (es is None) != (gs is None) or (es is not None and abs(float(es) - float(gs)) > 0.02):
                rs_ok = False
                issues.append(f"Secondary value mismatch for {k}: {gs} != {es}")
            if ed["secondary"]["meets_limit"] != (gd.get("secondary") or {}).get("meets_limit"):
                rs_ok = False
                issues.append(f"meets_limit mismatch for {k}")

    # Check completed A/B comparisons included
    analyzed_ids = {
        c.get("comparison_id")
        for c in parsed["comparisons_json"]
        if isinstance(c, dict) and c.get("status") == "analyzed"
    }
    missing_ab = set(bundle["comparisons"].keys()) - analyzed_ids
    if missing_ab:
        rs_ok = False
        issues.append(f"Missing analyzed A/B comparisons: {sorted(missing_ab)}")

    # Check proposed test feasibility fields when test_feasibility exists
    tf = expected.get("test_feasibility")
    if tf and tf.get("options"):
        proposed = [c for c in parsed["comparisons_json"] if isinstance(c, dict) and c.get("status") == "proposed"]
        if not proposed:
            rs_ok = False
            issues.append("Request has test pricing/slots but no proposed comparison included")
        else:
            p0 = proposed[0]
            if "estimated_cost_usd" not in p0 or "fits_budget" not in p0:
                rs_ok = False
                issues.append("Proposed test missing estimated_cost_usd or fits_budget")

    q_low = req["question"].lower()
    if any(k in q_low for k in ("propose a ", "propose one ", "follow-up test", "future test", "draft a controlled test", "sketch the two-arm")):
        proposed = [c for c in parsed["comparisons_json"] if isinstance(c, dict) and c.get("status") == "proposed"]
        if not proposed:
            rs_ok = False
            issues.append("Question requests a proposed test but comparisons_json has no proposed entry")

    if not str(row.get("rationale") or "").strip():
        rs_ok = False
        issues.append("Empty rationale")

    # 3. Decision checks
    budget = float(req["budget_usd"])
    try:
        unalloc = float(row.get("unallocated_budget_usd", ""))
    except ValueError:
        unalloc = -1.0
        dc_ok = False
        issues.append("Invalid unallocated_budget_usd")

    allocs = parsed["allocations_json"]
    total_alloc = sum(float(a.get("allocation_usd", 0)) for a in allocs if isinstance(a, dict))
    if abs(total_alloc + unalloc - budget) > 1e-4:
        dc_ok = False
        issues.append(f"Budget reconciliation mismatch: {total_alloc} + {unalloc} != {budget}")

    elig_map = {s["scope_id"]: s for s in bundle["scopes"] if s["eligible"] == 1}
    scope_totals: Dict[str, float] = defaultdict(float)
    for a in allocs:
        if not isinstance(a, dict):
            dc_ok = False
            issues.append("Non-object in allocations_json")
            continue
        aid = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        amt = float(a.get("allocation_usd", 0))
        if amt <= 0:
            dc_ok = False
            issues.append(f"Non-positive allocation {amt} for {aid}/{sid}")
        if sid not in elig_map:
            dc_ok = False
            issues.append(f"Ineligible scope {sid} funded")
            continue
        scope_totals[sid] += amt
        al = bundle["ad_limits"].get((sid, aid))
        if al and al["max_spend_usd"] is not None and amt > float(al["max_spend_usd"]) + 1e-6:
            dc_ok = False
            issues.append(f"Ad cap exceeded for {aid}/{sid}: {amt} > {al['max_spend_usd']}")
        dm_rec = got_dm.get((aid, sid))
        if not dm_rec or (dm_rec.get("secondary") or {}).get("meets_limit") is not True:
            dc_ok = False
            issues.append(f"Funded {aid}/{sid} does not meet secondary limit")
        if traf_results.get(f"{sid}::{aid}", {}).get("slot_compliant") is False:
            dc_ok = False
            issues.append(f"Funded {aid}/{sid} violated trafficking slot compliance")

    for sid, stot in scope_totals.items():
        scap = elig_map[sid]["max_spend_usd"]
        if scap is not None and stot > float(scap) + 1e-6:
            dc_ok = False
            issues.append(f"Scope cap exceeded for {sid}: {stot} > {scap}")

    verdict = "PASS" if (ev_ok and rs_ok and dc_ok) else "FAIL"
    reason = "All evidence, cutoff, metric, comparison, citation, and budget checks passed." if verdict == "PASS" else "; ".join(issues)
    return {
        "case_id": cid,
        "verdict": verdict,
        "evidence": "PASS" if ev_ok else "FAIL",
        "reasoning": "PASS" if rs_ok else "FAIL",
        "decision": "PASS" if dc_ok else "FAIL",
        "reason": reason,
    }


def write_usage_report(usage_json_path: Path, usage_md_path: Path) -> None:
    if not usage_json_path.is_file():
        usage_md_path.write_text("# Token Usage and Cost Analysis\n\nNo usage stats found.\n", encoding="utf-8")
        return
    u = json.loads(usage_json_path.read_text(encoding="utf-8"))
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        "Report generated from the full scored run that produced `output.csv`.",
        "",
        "## Overall Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Scored Requests | {u['num_requests']} |",
        f"| Total Model Calls | {u['total_calls']} |",
        f"| Input Tokens | {u['total_input_tokens']:,} |",
        f"| Output Tokens | {u['total_output_tokens']:,} |",
        f"| Total Tokens | {u['total_tokens']:,} |",
        f"| Average Tokens per Request | {u['avg_tokens_per_request']:,.2f} |",
        f"| Pricing Basis (Input / Output per 1M tokens) | ${u['input_cost_per_1m_usd']:.4f} / ${u['output_cost_per_1m_usd']:.4f} |",
        f"| Estimated Total Cost (USD) | ${u['estimated_total_cost_usd']:.6f} |",
        f"| Estimated Cost per Request (USD) | ${u['estimated_cost_per_request_usd']:.6f} |",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) | Call Purposes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in u.get("models", []):
        purposes_str = ", ".join(f"{k}: {v}" for k, v in sorted(m.get("purposes", {}).items()))
        lines.append(
            f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['input_tokens']:,} | "
            f"{m['output_tokens']:,} | {m['total_tokens']:,} | ${m['estimated_cost_usd']:.6f} | {purposes_str} |"
        )
    lines.append("")
    usage_md_path.parent.mkdir(parents=True, exist_ok=True)
    usage_md_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run_evaluation(
    input_csv: Path = DEFAULT_INPUT_CSV,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    traces_path: Path = DEFAULT_TRACES_PATH,
    usage_json_path: Path = DEFAULT_USAGE_JSON_PATH,
    eval_md_path: Path = DEFAULT_EVAL_MD_PATH,
    usage_md_path: Path = DEFAULT_USAGE_MD_PATH,
) -> int:
    store = CampaignDataStore()
    requests = store.load_requests(input_csv)

    raw_bytes = output_csv.read_bytes()
    has_crlf = b"\r\n" in raw_bytes
    with output_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        out_rows = {r["case_id"]: r for r in reader}

    traces: Dict[str, Dict[str, Any]] = {}
    if traces_path.is_file():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                traces[t["case_id"]] = t

    verdicts = [
        evaluate_case(store, req, out_rows.get(req["case_id"]), traces.get(req["case_id"]))
        for req in requests
    ]

    passed = sum(1 for v in verdicts if v["verdict"] == "PASS")
    failed = len(verdicts) - passed
    header_ok = (header == EXPECTED_HEADER)
    count_ok = (len(out_rows) == len(requests))

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        "## Global Contract Checks",
        "",
        f"- **Header match:** {'PASS' if header_ok else 'FAIL'} (`{','.join(header)}`)",
        f"- **Row count match:** {'PASS' if count_ok else 'FAIL'} ({len(out_rows)}/{len(requests)} unique `case_id`s)",
        f"- **Line endings (LF only):** {'PASS' if not has_crlf else 'FAIL'}",
        f"- **Case verdicts:** {passed} PASS, {failed} FAIL out of {len(verdicts)}",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        note = v["reason"].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {v['case_id']} | **{v['verdict']}** | {v['evidence']} | {v['reasoning']} | {v['decision']} | {note} |"
        )
    lines.append("")

    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    write_usage_report(usage_json_path, usage_md_path)

    print(f"Evaluation complete: {passed}/{len(verdicts)} PASS, {failed} FAIL. Reports written to {eval_md_path} and {usage_md_path}.")
    return 0 if (failed == 0 and header_ok and count_ok and not has_crlf) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate output.csv and agent traces.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES_PATH)
    parser.add_argument("--usage-json", type=Path, default=DEFAULT_USAGE_JSON_PATH)
    parser.add_argument("--eval-md", type=Path, default=DEFAULT_EVAL_MD_PATH)
    parser.add_argument("--usage-md", type=Path, default=DEFAULT_USAGE_MD_PATH)
    args = parser.parse_args()

    rc = run_evaluation(
        input_csv=args.input,
        output_csv=args.output,
        traces_path=args.traces,
        usage_json_path=args.usage_json,
        eval_md_path=args.eval_md,
        usage_md_path=args.usage_md,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
