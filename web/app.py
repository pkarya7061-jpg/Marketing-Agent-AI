"""Interactive Marketing Agent AI web application & Campaign Plan Explorer."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request, send_from_directory

WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
CODE_DIR = REPO_ROOT / "code"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from config import load_runtime_settings
from data_loader import CampaignDataStore
from gemini_client import GeminiClient, UsageTracker
from media_inspector import MediaInspector

app = Flask(__name__, template_folder=str(WEB_DIR / "templates"))

STORE = CampaignDataStore(DATASET_DIR)


def _load_dashboard_data() -> Dict[str, Any]:
    with (DATASET_DIR / "marketing_requests.csv").open("r", encoding="utf-8") as f:
        requests_map = {r["case_id"]: r for r in csv.DictReader(f)}

    output_rows: List[Dict[str, Any]] = []
    out_path = REPO_ROOT / "output.csv"
    if out_path.is_file():
        with out_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                req = requests_map.get(r["case_id"], {})
                allocs = json.loads(r["allocations_json"])
                dms = json.loads(r["decision_metrics_json"])
                crec = json.loads(r["creative_recommendations_json"])
                comps = json.loads(r["comparisons_json"])
                ev = json.loads(r["evidence_refs_json"])
                allocated_usd = sum(float(a.get("allocation_usd", 0)) for a in allocs)
                output_rows.append({
                    "case_id": r["case_id"],
                    "campaign_id": req.get("campaign_id", ""),
                    "as_of": req.get("as_of", ""),
                    "decision_deadline": req.get("decision_deadline", ""),
                    "budget_usd": float(req.get("budget_usd", 0) or 0),
                    "allocated_usd": round(allocated_usd, 2),
                    "unallocated_budget_usd": float(r["unallocated_budget_usd"] or 0),
                    "objective": req.get("objective", ""),
                    "secondary_metric": req.get("secondary_metric", ""),
                    "secondary_operator": req.get("secondary_operator", ""),
                    "secondary_limit_pct": req.get("secondary_limit_pct", ""),
                    "question": req.get("question", ""),
                    "allocations": allocs,
                    "decision_metrics": dms,
                    "creative_recommendations": crec,
                    "comparisons": comps,
                    "evidence_refs": ev,
                    "rationale": r["rationale"],
                })

    campaigns: Dict[str, Dict[str, str]] = {}
    for md in sorted((DATASET_DIR / "campaign_briefs").glob("*.md")):
        txt = md.read_text(encoding="utf-8")
        m = re.search(r"`(campaign_\d+)`", txt)
        title_line = txt.splitlines()[0].lstrip("# ").strip() if txt.splitlines() else md.stem
        if m:
            campaigns[m.group(1)] = {
                "campaign_id": m.group(1),
                "title": title_line,
                "slug": md.stem,
                "brief": txt,
            }

    ads: Dict[str, Dict[str, Any]] = {}
    conn = sqlite3.connect(f"file:{DATASET_DIR / 'ads.sqlite'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    for row in conn.execute("SELECT * FROM ads"):
        ads[row["ad_id"]] = dict(row)
    conn.close()

    verdicts: Dict[str, str] = {}
    eval_md = CODE_DIR / "evaluation" / "evaluation.md"
    if eval_md.is_file():
        for line in eval_md.read_text(encoding="utf-8").splitlines():
            if line.startswith("| case_"):
                parts = [p.strip().strip("*") for p in line.split("|")]
                if len(parts) >= 3:
                    verdicts[parts[1]] = parts[2]

    for item in output_rows:
        item["verdict"] = verdicts.get(item["case_id"], "N/A")
        item["campaign_title"] = campaigns.get(item["campaign_id"], {}).get("title", item["campaign_id"])

    usage = {}
    usage_path = CODE_DIR / "traces" / "usage_stats.json"
    if usage_path.is_file():
        usage = json.loads(usage_path.read_text(encoding="utf-8"))

    total_budget = round(sum(x["budget_usd"] for x in output_rows), 2)
    total_allocated = round(sum(x["allocated_usd"] for x in output_rows), 2)
    pass_count = sum(1 for x in output_rows if x["verdict"] == "PASS")

    return {
        "cases": output_rows,
        "requests_map": requests_map,
        "campaigns": list(campaigns.values()),
        "ads": ads,
        "usage": usage,
        "summary": {
            "total_cases": len(output_rows),
            "pass_count": pass_count,
            "total_campaigns": len(campaigns),
            "total_budget_usd": total_budget,
            "total_allocated_usd": total_allocated,
            "total_unallocated_usd": round(total_budget - total_allocated, 2),
        },
    }


DATA = _load_dashboard_data()
CASE_BY_ID = {c["case_id"]: c for c in DATA["cases"]}


def _get_gemini() -> GeminiClient:
    settings = load_runtime_settings()
    tracker = UsageTracker(
        input_cost_per_1m=float(settings["input_cost_per_1m"]),
        output_cost_per_1m=float(settings["output_cost_per_1m"]),
    )
    return GeminiClient(
        api_key=settings["api_key"],
        model=settings["model"],
        usage_tracker=tracker,
        max_rpm=int(settings.get("rpm", "13")),
    )


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    payload = {k: v for k, v in DATA.items() if k != "requests_map"}
    return jsonify(payload)


@app.route("/api/ask", methods=["POST"])
def api_ask():
    """Interactive Marketing Agent AI endpoint supporting case analysis or campaign Q&A."""
    body = request.get_json(silent=True) or {}
    user_message = (body.get("message") or "").strip()
    case_id = (body.get("case_id") or "").strip()
    campaign_id = (body.get("campaign_id") or "").strip()
    run_live = bool(body.get("run_live", False))

    if not user_message and not case_id:
        return jsonify({"error": "Please enter a question or select a case_id."}), 400

    try:
        gemini = _get_gemini()
        if run_live and case_id and case_id in DATA["requests_map"]:
            req_row = dict(DATA["requests_map"][case_id])
            if user_message:
                req_row["question"] = user_message
            inspector = MediaInspector(gemini=gemini)
            agent = CampaignAgent(store=STORE, gemini=gemini, media_inspector=inspector)
            res = agent.run_case(req_row)
            row = res["row"]
            return jsonify({
                "mode": "live_agent_run",
                "case_id": case_id,
                "answer": row["rationale"],
                "plan": {
                    "allocations": json.loads(row["allocations_json"]),
                    "unallocated_budget_usd": row["unallocated_budget_usd"],
                    "decision_metrics": json.loads(row["decision_metrics_json"]),
                    "creative_recommendations": json.loads(row["creative_recommendations_json"]),
                    "comparisons": json.loads(row["comparisons_json"]),
                    "evidence_refs": json.loads(row["evidence_refs_json"]),
                },
                "usage": res["trace"].get("llm_usage", {}),
            })

        # Conversational Marketing Agent AI grounded in case/campaign data
        context: Dict[str, Any] = {}
        if case_id and case_id in CASE_BY_ID:
            context["selected_case"] = CASE_BY_ID[case_id]
        if campaign_id:
            camp = next((c for c in DATA["campaigns"] if c["campaign_id"] == campaign_id), None)
            if camp:
                context["campaign_brief"] = camp
            camp_cases = [
                {
                    "case_id": c["case_id"],
                    "as_of": c["as_of"],
                    "budget_usd": c["budget_usd"],
                    "allocated_usd": c["allocated_usd"],
                    "objective": c["objective"],
                    "rationale": c["rationale"],
                }
                for c in DATA["cases"]
                if c["campaign_id"] == campaign_id
            ][:10]
            context["campaign_cases_sample"] = camp_cases
            context["campaign_ads"] = [
                ad for ad in DATA["ads"].values() if ad.get("campaign_id") == campaign_id
            ]
        if not context:
            context["portfolio_summary"] = DATA["summary"]
            context["campaigns"] = [
                {"campaign_id": c["campaign_id"], "title": c["title"]}
                for c in DATA["campaigns"]
            ]

        prompt = (
            "User Question:\n"
            + (user_message or f"Summarize the plan and key evidence for {case_id}.")
            + "\n\nGrounded Campaign Data:\n"
            + json.dumps(context, ensure_ascii=False)
        )
        reply = gemini.generate(
            parts=[{"text": prompt}],
            system_instruction=(
                "You are Marketing Agent AI, an expert performance marketing analyst and media planner. "
                "Answer clearly in simple, actionable language using ONLY the grounded campaign data provided. "
                "Cite exact ad IDs, scope IDs, metrics, budget limits, and A/B test evidence when available."
            ),
            temperature=0.2,
            max_output_tokens=1500,
            purpose="web_chat",
            case_id=case_id or campaign_id or "chat",
        )
        return jsonify({
            "mode": "chat",
            "answer": reply["text"],
            "usage": reply["usage"],
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/media/<path:filename>")
def serve_media(filename: str):
    return send_from_directory(str(DATASET_DIR / "media"), filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
