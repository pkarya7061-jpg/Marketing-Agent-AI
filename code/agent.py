"""Marketing Campaign Analysis Agent combining deterministic tools with Gemini multimodal reasoning."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

from calculator import analyze_and_allocate
from data_loader import CampaignDataStore, latest_by_cutoff
from gemini_client import GeminiClient
from media_inspector import MediaInspector


SYSTEM_PROMPT = """You are an expert marketing analytics and campaign budget agent.
You must base every claim strictly on the provided evidence (cutoff at `as_of`). Never invent numbers, dates, or source IDs.

Return a single JSON object with exactly these 4 keys:
1. "creative_recommendations_json": array of objects (or [] if the request does not ask for or warrant a creative edit/new creative).
   Each object uses:
   - "ad_variant_id": string (e.g. "ad_13") or null for a brand-new creative concept
   - "element": string (e.g. "video opening", "primary copy", "cup count", "opening shot")
   - "proposed_change": string (clear actionable edit or brief)
   - optional "reference": string (exact timestamp like "00:03–00:04" or exact copy line or image detail)
   - optional "reason": string
   - optional "source_id": string (from valid_source_ids)

2. "comparisons_json": array of objects (or [] if neither a completed A/B test exists nor a future test is requested/needed).
   - For EVERY completed comparison in `ab_tests`, include an entry with:
     {"status": "analyzed", "comparison_id": "<exact comparison_id>", "arms": ["arm_01", "arm_02"], "varied": ["..."], "held_fixed": ["..."], "finding": "<summarize both arms' spend, outcomes, primary & secondary results, limit pass/fail, and what changed>"}
     Give a single element credit ONLY if the A/B test isolated it; if multiple things varied (e.g. flavor and composition), state that the lift applies only to the tested bundle.
   - When the request asks to propose/design/draft/sketch a future A/B test, follow-up test, copy sentence, or opening-shot edit (or when a completed A/B test varied multiple elements and needs a follow-up to isolate one change, or when video segment engagement reveals a stronger opening), ALWAYS include BOTH a `creative_recommendations_json` entry and a `status: "proposed"` entry in `comparisons_json`:
     {"status": "proposed", "comparison_id": null, "arms": ["<control>", "<treatment>"], "varied": ["<single isolated change>"], "held_fixed": ["<audience, placement, offer, spend, etc.>"], "decision_rule": "<exact primary & secondary threshold to switch>"}
     If `test_feasibility` is provided, include "estimated_cost_usd", "available_for_test_usd", "fits_budget", and (when a test result deadline is given) "fits_deadline".
   - When citing video segment timestamps, ALWAYS use the exact `timestamp_range` string provided (e.g. "00:04–00:07.8") and compare `cta_clicks_per_100_starts` across segments.

3. "evidence_refs_json": array of {"source_id": "<id from valid_source_ids>", "detail": "<factual summary of what that record shows>"}.
   Cite the request (`case_id`), relevant scopes, outcome/secondary reports, deliveries used, any `ad_limit`s, `ab_tests`, `video_segments`, and `ads` inspected.

4. "rationale": concise plain-text explanation (2-5 sentences) directly answering all parts of the client's `question` (selected ads/scopes, unallocated funds, why excluded/ineligible/pending options lost, any requested stress-test/cushion/percentage-point gap/conversion math/peer benchmark caveat/test feasibility). Use ONLY verified numbers from the evidence."""


def _fmt_ms(ms: int) -> str:
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


class CampaignAgent:
    """Runs deterministic retrieval/calculation + multimodal Gemini inspection + structured reasoning."""

    def __init__(
        self,
        store: CampaignDataStore,
        gemini: GeminiClient,
        media_inspector: MediaInspector,
    ) -> None:
        self.store = store
        self.gemini = gemini
        self.media_inspector = media_inspector

    @staticmethod
    def _needs_proposed_test(req: Dict[str, str]) -> bool:
        q_low = req["question"].lower()
        return any(
            k in q_low
            for k in (
                "propose a ",
                "propose one ",
                "follow-up test",
                "follow-up a/b test",
                "future test",
                "draft a controlled test",
                "sketch the two-arm",
            )
        )

    @staticmethod
    def _needs_creative_inspection(bundle: Dict[str, Any]) -> bool:
        req = bundle["request"]
        q = req["question"].lower()
        if bundle["comparisons"] or bundle["peer_deliveries"] or bundle["extra_deliveries"]:
            return True
        if any(
            bundle["delivery_records"][d["delivery_id"]]["video_segments"]
            for d in bundle["deliveries"]
        ):
            return True
        if any(
            MediaInspector._is_trafficking_rule(al.get("reason") or "")
            for al in bundle["ad_limits"].values()
        ):
            return True
        creative_kws = (
            "copy", "image", "video", "still", "creative", "opening", "shot",
            "cta", "headline", "caption", "timestamp", "visual", "edit",
            "follow-up", "propose a", "propose one", "a/b", "peer", "benchmark",
            "spanish", "telugu", "master", "artwork", "wording", "message",
            "framing", "cup",
        )
        return any(kw in q for kw in creative_kws)

    def _collect_valid_source_ids(self, bundle: Dict[str, Any]) -> List[str]:
        req = bundle["request"]
        ids: set[str] = {req["case_id"], req["campaign_id"]}
        for s in bundle["scopes"]:
            ids.add(s["scope_id"])
        for al in bundle["ad_limits"].values():
            ids.add(al["limit_id"])
        for comp_id in bundle["comparisons"]:
            ids.add(comp_id)
        for ad_id in bundle["ads"]:
            ids.add(ad_id)
        for did, rec in bundle["delivery_records"].items():
            ids.add(did)
            for r in rec["outcome_reports"]:
                ids.add(r["report_id"])
            for r in rec["secondary_reports"]:
                ids.add(r["report_id"])
            for r in rec["video_segments"]:
                ids.add(r["segment_report_id"])
        return sorted(ids)

    def _build_llm_context(
        self,
        bundle: Dict[str, Any],
        calc: Dict[str, Any],
        media_descriptions: Dict[str, Any],
        trafficking_results: Dict[str, Any],
        valid_source_ids: List[str],
    ) -> Dict[str, Any]:
        req = bundle["request"]
        as_of = req["as_of"]

        # Compact scope summary
        scopes_summary = [
            {
                "scope_id": s["scope_id"],
                "country": s["country"],
                "region": s["region"],
                "audience": s["audience"],
                "platform": s["platform"],
                "channel": s["channel"],
                "language": s["language"],
                "eligible": bool(s["eligible"] == 1),
                "max_spend_usd": s["max_spend_usd"],
            }
            for s in bundle["scopes"]
        ]

        # Compact delivery & report evidence (strictly <= as_of)
        deliveries_summary = []
        for did, rec in bundle["delivery_records"].items():
            d = rec["delivery"]
            sc = rec["scope"]
            latest_out = latest_by_cutoff(
                [r for r in rec["outcome_reports"] if r["stage"] == "outcome"], as_of
            )
            funnel_rows = [
                {
                    "report_id": r["report_id"],
                    "event": r["event"],
                    "count": r["count"],
                    "reported_on": r["reported_on"],
                    "measurement_definition": r.get("measurement_definition"),
                }
                for r in rec["outcome_reports"]
                if r["stage"] == "funnel"
            ]
            latest_sec = latest_by_cutoff(rec["secondary_reports"], as_of)
            vsegs = [
                {
                    "segment_report_id": vs["segment_report_id"],
                    "timestamp_range": f"{_fmt_ms(vs['segment_start_ms'])}–{_fmt_ms(vs['segment_end_ms'])}",
                    "start_sec": round(vs["segment_start_ms"] / 1000.0, 2),
                    "end_sec": round(vs["segment_end_ms"] / 1000.0, 2),
                    "playbacks_at_start": vs["playbacks_at_start"],
                    "playbacks_at_end": vs["playbacks_at_end"],
                    "cta_clicks": vs["cta_clicks"],
                    "cta_clicks_per_100_starts": round(
                        100.0 * vs["cta_clicks"] / vs["playbacks_at_start"], 2
                    )
                    if vs["playbacks_at_start"]
                    else None,
                }
                for vs in rec["video_segments"]
            ]
            deliveries_summary.append({
                "delivery_id": did,
                "scope_id": d["scope_id"],
                "region": sc.get("region"),
                "scope_eligible": sc.get("eligible"),
                "ad_id": d["ad_id"],
                "delivery_date": d["delivery_date"],
                "spend_usd": d["spend_usd"],
                "impressions": d["impressions"],
                "clicks": d["clicks"],
                "interactions": d["interactions"],
                "video_starts": d["video_starts"],
                "funnel_reports": funnel_rows,
                "latest_outcome_report": {
                    "report_id": latest_out["report_id"],
                    "event": latest_out["event"],
                    "count": latest_out["count"],
                    "reported_on": latest_out["reported_on"],
                    "settles_on": latest_out["settles_on"],
                    "measurement_definition": latest_out.get("measurement_definition"),
                }
                if latest_out
                else None,
                "latest_secondary_report": {
                    "report_id": latest_sec["report_id"],
                    "metric": latest_sec["metric"],
                    "numerator": latest_sec["numerator"],
                    "denominator": latest_sec["denominator"],
                    "window_days": latest_sec["window_days"],
                    "reported_on": latest_sec["reported_on"],
                    "settles_on": latest_sec["settles_on"],
                }
                if latest_sec
                else None,
                "video_segments": vsegs,
            })

        ads_summary = {}
        for ad_id, ad in bundle["ads"].items():
            mpath = ad.get("media_path")
            ads_summary[ad_id] = {
                "ad_id": ad_id,
                "ad_source": ad["ad_source"],
                "brand": ad["brand"],
                "ad_copy": ad["ad_copy"],
                "cta": ad["cta"],
                "media_path": mpath,
                "media_inspection": media_descriptions.get(mpath) if mpath else None,
            }

        ad_limits_summary = [
            {
                "limit_id": al["limit_id"],
                "scope_id": al["scope_id"],
                "ad_id": al["ad_id"],
                "max_spend_usd": al["max_spend_usd"],
                "remaining_capacity": al["remaining_capacity"],
                "effective_on": al["effective_on"],
                "reported_on": al["reported_on"],
                "reason": al["reason"],
            }
            for al in bundle["ad_limits"].values()
        ]

        return {
            "request": req,
            "campaign_brief": bundle["brief"].get("content", ""),
            "scopes": scopes_summary,
            "ad_limits": ad_limits_summary,
            "trafficking_compliance": trafficking_results,
            "deliveries": deliveries_summary,
            "ads": ads_summary,
            "ab_tests": bundle["comparisons"],
            "computed_allocations_json": calc["allocations_json"],
            "computed_unallocated_budget_usd": calc["unallocated_budget_usd"],
            "computed_decision_metrics_json": calc["decision_metrics_json"],
            "constraints": calc["constraints"],
            "test_feasibility": calc["test_feasibility"],
            "valid_source_ids": valid_source_ids,
        }

    def _reconcile_output(
        self,
        bundle: Dict[str, Any],
        calc: Dict[str, Any],
        llm_data: Dict[str, Any],
        valid_source_ids: List[str],
    ) -> Dict[str, Any]:
        req = bundle["request"]
        valid_set = set(valid_source_ids)

        # 1. Creative recommendations
        crec = llm_data.get("creative_recommendations_json")
        if not isinstance(crec, list):
            crec = []
        clean_crec = []
        for item in crec:
            if not isinstance(item, dict):
                continue
            entry = {
                "ad_variant_id": item.get("ad_variant_id"),
                "element": str(item.get("element") or "creative"),
                "proposed_change": str(item.get("proposed_change") or ""),
            }
            if item.get("reference"):
                entry["reference"] = str(item["reference"])
            if item.get("reason"):
                entry["reason"] = str(item["reason"])
            if item.get("source_id") and item["source_id"] in valid_set:
                entry["source_id"] = item["source_id"]
            if entry["proposed_change"]:
                clean_crec.append(entry)

        # 2. Comparisons
        comps = llm_data.get("comparisons_json")
        if not isinstance(comps, list):
            comps = []
        clean_comps = []
        seen_comp_ids = set()
        tf = calc.get("test_feasibility")

        for item in comps:
            if not isinstance(item, dict):
                continue
            status = item.get("status")
            if status not in ("analyzed", "proposed"):
                status = "analyzed" if item.get("comparison_id") else "proposed"
            arms = item.get("arms") if isinstance(item.get("arms"), list) else []
            varied = item.get("varied") if isinstance(item.get("varied"), list) else []
            held_fixed = item.get("held_fixed") if isinstance(item.get("held_fixed"), list) else []
            entry: Dict[str, Any] = {
                "status": status,
                "comparison_id": item.get("comparison_id") if status == "analyzed" else None,
                "arms": [str(x) for x in arms],
                "varied": [str(x) for x in varied],
                "held_fixed": [str(x) for x in held_fixed],
            }
            if status == "analyzed":
                if entry["comparison_id"] not in bundle["comparisons"]:
                    continue
                seen_comp_ids.add(entry["comparison_id"])
                entry["finding"] = str(item.get("finding") or "")
            else:
                entry["decision_rule"] = str(item.get("decision_rule") or "")
                # Attach deterministic test feasibility fields when present
                if tf and tf.get("options"):
                    opts = tf["options"]
                    # Prefer feasible option, else first option
                    chosen = next(
                        (
                            o for o in opts
                            if o.get("fits_budget") is True and (o.get("fits_deadline") in (True, None))
                        ),
                        opts[0],
                    )
                    entry["estimated_cost_usd"] = chosen["estimated_cost_usd"]
                    entry["available_for_test_usd"] = chosen["available_for_test_usd"]
                    entry["fits_budget"] = chosen["fits_budget"]
                    if chosen.get("fits_deadline") is not None:
                        entry["fits_deadline"] = chosen["fits_deadline"]
            clean_comps.append(entry)

        # Ensure every completed A/B test <= as_of is represented
        for comp_id, arms_rows in bundle["comparisons"].items():
            if comp_id not in seen_comp_ids:
                clean_comps.insert(
                    0,
                    {
                        "status": "analyzed",
                        "comparison_id": comp_id,
                        "arms": [a["arm_id"] for a in arms_rows],
                        "varied": [arms_rows[-1].get("changed_element", "variant differences")],
                        "held_fixed": [arms_rows[0].get("held_fixed", "audience and placement")],
                        "finding": "Completed A/B comparison recorded across the listed delivery arms.",
                    },
                )

        # 3. Evidence refs (keep only verified source_ids; ensure core citations exist)
        evs = llm_data.get("evidence_refs_json")
        if not isinstance(evs, list):
            evs = []
        clean_evs = []
        cited_ids = set()
        for item in evs:
            if not isinstance(item, dict):
                continue
            sid = item.get("source_id")
            if sid in valid_set and sid not in cited_ids:
                clean_evs.append({
                    "source_id": sid,
                    "detail": str(item.get("detail") or ""),
                })
                cited_ids.add(sid)

        if req["case_id"] not in cited_ids:
            clean_evs.insert(
                0,
                {
                    "source_id": req["case_id"],
                    "detail": f"Objective {req['objective']}, budget ${req['budget_usd']}, cutoff {req['as_of']}.",
                },
            )
            cited_ids.add(req["case_id"])

        for a in calc["allocations_json"]:
            sc_id = a["scope"]["scope_id"]
            if sc_id not in cited_ids and sc_id in valid_set:
                clean_evs.append({
                    "source_id": sc_id,
                    "detail": f"Eligible funded placement allocated ${a['allocation_usd']}.",
                })
                cited_ids.add(sc_id)

        # 4. Rationale
        rationale = str(llm_data.get("rationale") or "").strip().replace("\n", " ")
        if not rationale:
            if calc["allocations_json"]:
                parts_str = ", ".join(
                    f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
                    for a in calc["allocations_json"]
                )
                rationale = (
                    f"Allocate {parts_str}, leaving ${calc['unallocated_budget_usd']} unallocated "
                    f"based on settled evidence as of {req['as_of']}."
                )
            else:
                rationale = f"Leave ${req['budget_usd']} unallocated because no eligible placement meets all requirements as of {req['as_of']}."

        return {
            "case_id": req["case_id"],
            "allocations_json": json.dumps(calc["allocations_json"], ensure_ascii=False, separators=(",", ":")),
            "unallocated_budget_usd": calc["unallocated_budget_usd"],
            "decision_metrics_json": json.dumps(calc["decision_metrics_json"], ensure_ascii=False, separators=(",", ":")),
            "creative_recommendations_json": json.dumps(clean_crec, ensure_ascii=False, separators=(",", ":")),
            "comparisons_json": json.dumps(clean_comps, ensure_ascii=False, separators=(",", ":")),
            "evidence_refs_json": json.dumps(clean_evs, ensure_ascii=False, separators=(",", ":")),
            "rationale": rationale,
        }

    def _prepare_case(self, req: Dict[str, str]) -> Dict[str, Any]:
        t0 = time.monotonic()
        case_id = req["case_id"]
        bundle = self.store.get_case_bundle(req)

        trafficking_candidates = []
        for s in bundle["scopes"]:
            if s["eligible"] != 1:
                continue
            sid = s["scope_id"]
            by_ad: Dict[str, List[Dict[str, Any]]] = {}
            for d in bundle["deliveries"]:
                if d["scope_id"] == sid:
                    by_ad.setdefault(d["ad_id"], []).append(d)
            for ad_id, dlist in by_ad.items():
                al = bundle["ad_limits"].get((sid, ad_id))
                vsegs = []
                for d in dlist:
                    vsegs.extend(bundle["delivery_records"][d["delivery_id"]]["video_segments"])
                trafficking_candidates.append({
                    "scope_id": sid,
                    "scope": s,
                    "ad_id": ad_id,
                    "ad": bundle["ads"].get(ad_id, {}),
                    "trafficking_note": al.get("reason") if al else None,
                    "video_segments": vsegs,
                })

        trafficking_results = self.media_inspector.check_trafficking_compliance(
            case_id=case_id,
            candidates=trafficking_candidates,
        )

        media_descriptions: Dict[str, Any] = {}
        if self._needs_creative_inspection(bundle):
            for ad_id, ad in bundle["ads"].items():
                mpath = ad.get("media_path")
                if mpath and mpath not in media_descriptions:
                    media_descriptions[mpath] = self.media_inspector.describe_media(mpath, case_id=case_id)

        calc = analyze_and_allocate(bundle, trafficking_results=trafficking_results)
        valid_source_ids = self._collect_valid_source_ids(bundle)
        ctx = self._build_llm_context(
            bundle=bundle,
            calc=calc,
            media_descriptions=media_descriptions,
            trafficking_results=trafficking_results,
            valid_source_ids=valid_source_ids,
        )
        return {
            "t0": t0,
            "bundle": bundle,
            "calc": calc,
            "media_descriptions": media_descriptions,
            "trafficking_results": trafficking_results,
            "valid_source_ids": valid_source_ids,
            "ctx": ctx,
        }

    def _finalize_case(
        self,
        prep: Dict[str, Any],
        llm_data: Dict[str, Any],
        usage: Dict[str, Any],
    ) -> Dict[str, Any]:
        bundle = prep["bundle"]
        req = bundle["request"]
        calc = prep["calc"]
        valid_source_ids = prep["valid_source_ids"]
        row = self._reconcile_output(bundle, calc, llm_data, valid_source_ids)
        latency_ms = int((time.monotonic() - prep["t0"]) * 1000)

        trace = {
            "case_id": req["case_id"],
            "campaign_id": req["campaign_id"],
            "as_of": req["as_of"],
            "retrieved_scope_ids": [s["scope_id"] for s in bundle["scopes"]],
            "retrieved_delivery_ids": sorted(bundle["delivery_records"].keys()),
            "retrieved_ad_limit_ids": [al["limit_id"] for al in bundle["ad_limits"].values()],
            "retrieved_comparison_ids": sorted(bundle["comparisons"].keys()),
            "inspected_media_paths": sorted(prep["media_descriptions"].keys()),
            "trafficking_results": prep["trafficking_results"],
            "test_feasibility": calc["test_feasibility"],
            "valid_source_ids": valid_source_ids,
            "llm_usage": usage,
            "latency_ms": latency_ms,
            "output_row": row,
        }
        return {"row": row, "trace": trace}

    def run_case(self, req: Dict[str, str]) -> Dict[str, Any]:
        """Execute the full agent pipeline on a single marketing request."""
        prep = self._prepare_case(req)
        extra_note = ""
        if self._needs_proposed_test(req):
            extra_note = (
                "\nIMPORTANT: The request asks for a proposed/follow-up test. "
                "You MUST include at least one object with \"status\": \"proposed\" in `comparisons_json` "
                "(and a matching entry in `creative_recommendations_json` if a creative/copy change is recommended)."
            )
        prompt = (
            "Analyze the marketing request and verified evidence bundle below, then produce the JSON output."
            + extra_note
            + "\n\n"
            + json.dumps(prep["ctx"], ensure_ascii=False)
        )
        llm_res = self.gemini.generate_json(
            parts=[{"text": prompt}],
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            max_output_tokens=4096,
            purpose="case_reasoning",
            case_id=req["case_id"],
        )
        return self._finalize_case(prep, llm_res["data"], llm_res["usage"])

    def run_batch(self, reqs: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Process a small batch of requests in one structured Gemini reasoning call."""
        if len(reqs) == 1:
            return [self.run_case(reqs[0])]

        preps = [self._prepare_case(req) for req in reqs]
        cids = [r["case_id"] for r in reqs]
        batch_prompt = (
            "Analyze each marketing request and verified evidence bundle in `cases` below. "
            "Return a single JSON object of the form:\n"
            '{"cases": {"<case_id>": {"creative_recommendations_json": [...], "comparisons_json": [...], "evidence_refs_json": [...], "rationale": "..."}}}\n'
            "Follow all field rules from the system instruction independently for every case_id.\n\n"
            + json.dumps({"cases": [p["ctx"] for p in preps]}, ensure_ascii=False)
        )
        cases_map: Dict[str, Any] = {}
        per_case_usage: Dict[str, Any] = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        try:
            batch_res = self.gemini.generate_json(
                parts=[{"text": batch_prompt}],
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=8192,
                purpose="case_reasoning_batch",
                case_id=",".join(cids),
            )
            cases_map = batch_res["data"].get("cases", {}) if isinstance(batch_res["data"], dict) else {}
            per_case_usage = {
                k: round(v / len(reqs), 2) if isinstance(v, (int, float)) else v
                for k, v in batch_res["usage"].items()
            }
        except Exception:
            cases_map = {}

        outputs: List[Dict[str, Any]] = []
        for req, prep in zip(reqs, preps):
            cid = req["case_id"]
            item = cases_map.get(cid)
            out_item = None
            if isinstance(item, dict) and item.get("rationale"):
                out_item = self._finalize_case(prep, item, per_case_usage)
                # Verify proposed test requirement if applicable
                if self._needs_proposed_test(req):
                    comps = json.loads(out_item["row"]["comparisons_json"])
                    if not any(isinstance(c, dict) and c.get("status") == "proposed" for c in comps):
                        out_item = None

            if out_item is None:
                # Fallback to single-case call with explicit proposed-test reminder if needed
                extra_note = ""
                if self._needs_proposed_test(req):
                    extra_note = (
                        "\nIMPORTANT: The request asks for a proposed/follow-up test. "
                        "You MUST include at least one object with \"status\": \"proposed\" in `comparisons_json` "
                        "(and a matching entry in `creative_recommendations_json` if a creative/copy change is recommended)."
                    )
                single_prompt = (
                    "Analyze the marketing request and verified evidence bundle below, then produce the JSON output."
                    + extra_note
                    + "\n\n"
                    + json.dumps(prep["ctx"], ensure_ascii=False)
                )
                single_res = self.gemini.generate_json(
                    parts=[{"text": single_prompt}],
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    max_output_tokens=4096,
                    purpose="case_reasoning",
                    case_id=cid,
                )
                out_item = self._finalize_case(prep, single_res["data"], single_res["usage"])
            outputs.append(out_item)
        return outputs
