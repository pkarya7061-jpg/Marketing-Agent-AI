"""SQLite, CSV, and campaign-brief data loader with strict `as_of` cutoff enforcement."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import CAMPAIGN_BRIEFS_DIR, DATASET_DIR


def latest_by_cutoff(rows: List[Dict[str, Any]], as_of: str) -> Optional[Dict[str, Any]]:
    """Return the latest record with reported_on <= as_of (preferring settled rows on ties)."""
    valid = [r for r in rows if (r.get("reported_on") is None or r["reported_on"] <= as_of)]
    if not valid:
        return None
    valid.sort(
        key=lambda r: (
            r.get("reported_on") or "",
            1 if r.get("settles_on") is None else 0,
            1 if (r.get("count") is not None or r.get("numerator") is not None) else 0,
        )
    )
    return valid[-1]


class CampaignDataStore:
    """In-memory indexed view of all SQLite tables and campaign briefs in `dataset/`."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self.briefs: Dict[str, Dict[str, str]] = {}
        self.ads: Dict[str, Dict[str, Any]] = {}
        self.scopes_by_id: Dict[str, Dict[str, Any]] = {}
        self.scopes_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.deliveries_by_id: Dict[str, Dict[str, Any]] = {}
        self.deliveries_by_scope: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.outcomes_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.secondary_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.ad_limits_by_scope: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.ab_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.ab_by_comparison: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.video_segments_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        self._load_all()

    def _read_sqlite(self, filename: str, table: str) -> List[Dict[str, Any]]:
        db_path = self.dataset_dir / filename
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(f"SELECT * FROM {table}")]
        finally:
            conn.close()

    def _load_all(self) -> None:
        # Campaign briefs
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if briefs_dir.is_dir():
            for md in sorted(briefs_dir.glob("*.md")):
                txt = md.read_text(encoding="utf-8")
                m = re.search(r"`(campaign_\d+)`", txt)
                if m:
                    self.briefs[m.group(1)] = {
                        "brief_id": md.stem,
                        "path": f"dataset/campaign_briefs/{md.name}",
                        "content": txt,
                    }

        for r in self._read_sqlite("ads.sqlite", "ads"):
            self.ads[r["ad_id"]] = r

        for r in self._read_sqlite("case_scopes.sqlite", "case_scopes"):
            self.scopes_by_id[r["scope_id"]] = r
            if r.get("case_id"):
                self.scopes_by_case[r["case_id"]].append(r)

        for r in self._read_sqlite("delivery_report.sqlite", "delivery_report"):
            self.deliveries_by_id[r["delivery_id"]] = r
            self.deliveries_by_scope[r["scope_id"]].append(r)

        for r in self._read_sqlite("outcome_reports.sqlite", "outcome_reports"):
            self.outcomes_by_delivery[r["delivery_id"]].append(r)

        for r in self._read_sqlite("secondary_reports.sqlite", "secondary_reports"):
            self.secondary_by_delivery[r["delivery_id"]].append(r)

        for r in self._read_sqlite("ad_limits.sqlite", "ad_limits"):
            self.ad_limits_by_scope[r["scope_id"]].append(r)

        for r in self._read_sqlite("ab_tests.sqlite", "ab_tests"):
            self.ab_by_delivery[r["delivery_id"]].append(r)
            self.ab_by_comparison[r["comparison_id"]].append(r)

        for r in self._read_sqlite("video_segment_metrics.sqlite", "video_segment_metrics"):
            self.video_segments_by_delivery[r["delivery_id"]].append(r)

    def load_requests(self, csv_path: Path) -> List[Dict[str, str]]:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def get_case_bundle(self, req: Dict[str, str]) -> Dict[str, Any]:
        """Retrieve all cutoff-filtered evidence relevant to a single request."""
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]
        as_of = req["as_of"]
        question = req["question"]

        brief = self.briefs.get(campaign_id, {})
        scopes = list(self.scopes_by_case.get(case_id, []))
        scope_ids = {s["scope_id"] for s in scopes}

        # Collect deliveries inside this case's scopes
        deliveries: List[Dict[str, Any]] = []
        for s in scopes:
            deliveries.extend(self.deliveries_by_scope.get(s["scope_id"], []))

        # Also include any delivery_XXXX explicitly named in the question (e.g. reference/peer extract)
        explicit_delivery_ids = sorted(set(re.findall(r"\bdelivery_\d+\b", question)))
        seen_dids = {d["delivery_id"] for d in deliveries}
        extra_deliveries: List[Dict[str, Any]] = []
        for did in explicit_delivery_ids:
            if did not in seen_dids and did in self.deliveries_by_id:
                d = self.deliveries_by_id[did]
                extra_deliveries.append(d)
                seen_dids.add(did)

        # Also check if question mentions peer/benchmark and any peer delivery belongs to campaign
        # or matches campaign's peer ads via delivery_report/ads
        campaign_ads = {
            ad_id: ad for ad_id, ad in self.ads.items() if ad.get("campaign_id") == campaign_id
        }
        referenced_ad_ids = set(re.findall(r"\bad_\d+\b", question))
        for d in deliveries + extra_deliveries:
            referenced_ad_ids.add(d["ad_id"])

        peer_deliveries: List[Dict[str, Any]] = []
        if any(kw in question.lower() for kw in ("peer", "benchmark", "competitor", "similar compan")):
            peer_ad_ids = [
                ad_id
                for ad_id, ad in campaign_ads.items()
                if ad.get("ad_source") == "peer"
            ]
            for d in self.deliveries_by_id.values():
                if d["ad_id"] in peer_ad_ids and d["delivery_id"] not in seen_dids:
                    if d["delivery_date"] <= as_of:
                        peer_deliveries.append(d)
                        seen_dids.add(d["delivery_id"])
                        referenced_ad_ids.add(d["ad_id"])

        relevant_ads = {
            ad_id: self.ads[ad_id] for ad_id in sorted(referenced_ad_ids) if ad_id in self.ads
        }

        # Filter reports by as_of (and track post-cutoff pending expectations for explanation)
        delivery_records: Dict[str, Dict[str, Any]] = {}
        for d in deliveries + extra_deliveries + peer_deliveries:
            did = d["delivery_id"]
            ors_raw = self.outcomes_by_delivery.get(did, [])
            ors_valid = [r for r in ors_raw if (r["reported_on"] is None or r["reported_on"] <= as_of)]

            srs_raw = self.secondary_by_delivery.get(did, [])
            srs_valid = [r for r in srs_raw if (r["reported_on"] is None or r["reported_on"] <= as_of)]

            vss_raw = self.video_segments_by_delivery.get(did, [])
            vss_valid = sorted(
                [r for r in vss_raw if (r["reported_on"] is None or r["reported_on"] <= as_of)],
                key=lambda x: x["segment_start_ms"],
            )

            abs_raw = self.ab_by_delivery.get(did, [])
            abs_valid = [r for r in abs_raw if (r["reported_on"] is None or r["reported_on"] <= as_of)]

            sc = self.scopes_by_id.get(d["scope_id"], {})
            delivery_records[did] = {
                "delivery": d,
                "scope": sc,
                "outcome_reports": ors_valid,
                "secondary_reports": srs_valid,
                "video_segments": vss_valid,
                "ab_rows": abs_valid,
            }

        # Ad limits up to as_of
        ad_limits_valid: Dict[Tuple[str, str], Dict[str, Any]] = {}
        ad_limits_history: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for sid in scope_ids:
            for al in self.ad_limits_by_scope.get(sid, []):
                if al["reported_on"] is None or al["reported_on"] <= as_of:
                    ad_limits_history[(sid, al["ad_id"])].append(al)
        for key, rows in ad_limits_history.items():
            rows.sort(key=lambda x: (x.get("effective_on") or "", x.get("reported_on") or "", x["limit_id"]))
            ad_limits_valid[key] = rows[-1]

        # Completed A/B tests touching this case's deliveries up to as_of
        comparisons: Dict[str, List[Dict[str, Any]]] = {}
        for d in deliveries:
            for ab in self.ab_by_delivery.get(d["delivery_id"], []):
                if ab["reported_on"] is None or ab["reported_on"] <= as_of:
                    comp_id = ab["comparison_id"]
                    if comp_id not in comparisons:
                        arms = [
                            row
                            for row in self.ab_by_comparison.get(comp_id, [])
                            if (row["reported_on"] is None or row["reported_on"] <= as_of)
                        ]
                        arms.sort(key=lambda x: x["arm_id"])
                        comparisons[comp_id] = arms

        return {
            "request": req,
            "brief": brief,
            "scopes": scopes,
            "deliveries": deliveries,
            "extra_deliveries": extra_deliveries,
            "peer_deliveries": peer_deliveries,
            "delivery_records": delivery_records,
            "ads": relevant_ads,
            "campaign_ads": campaign_ads,
            "ad_limits": ad_limits_valid,
            "ad_limits_history": dict(ad_limits_history),
            "comparisons": comparisons,
        }
