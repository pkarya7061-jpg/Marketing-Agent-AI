"""Unit tests for deterministic data loading, cutoff filtering, calculations, and evaluator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from calculator import analyze_and_allocate
from config import DATASET_DIR
from data_loader import CampaignDataStore


class TestCampaignCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = CampaignDataStore(DATASET_DIR)
        cls.scored = {r["case_id"]: r for r in cls.store.load_requests(DATASET_DIR / "marketing_requests.csv")}
        cls.samples = {r["case_id"]: r for r in cls.store.load_requests(DATASET_DIR / "sample_marketing_requests.csv")}

    def test_cutoff_excludes_future_reports(self) -> None:
        bundle = self.store.get_case_bundle(self.scored["case_59"])
        as_of = self.scored["case_59"]["as_of"]
        for al in bundle["ad_limits"].values():
            self.assertLessEqual(al["reported_on"], as_of)
        for rec in bundle["delivery_records"].values():
            for r in rec["outcome_reports"] + rec["secondary_reports"]:
                if r["reported_on"]:
                    self.assertLessEqual(r["reported_on"], as_of)

    def test_block_reservation_net_value(self) -> None:
        bundle = self.store.get_case_bundle(self.scored["case_59"])
        calc = analyze_and_allocate(bundle)
        # Indivisible $135 block: at most 1 allocation, <= $135
        self.assertLessEqual(len(calc["allocations_json"]), 1)
        total = sum(a["allocation_usd"] for a in calc["allocations_json"])
        self.assertEqual(total + calc["unallocated_budget_usd"], 135)

    def test_block_reservation_max_outcomes(self) -> None:
        bundle = self.store.get_case_bundle(self.scored["case_586"])
        calc = analyze_and_allocate(bundle)
        self.assertLessEqual(len(calc["allocations_json"]), 1)
        for a in calc["allocations_json"]:
            self.assertIn(a["allocation_usd"], (73, 139))

    def test_unresolved_cohort_worst_case_bounds(self) -> None:
        # case_642: 0 misroutes + 2 unresolved out of 100 = 2.0% worst-case <= 2.0% (PASS)
        b642 = self.store.get_case_bundle(self.scored["case_642"])
        c642 = analyze_and_allocate(b642)
        self.assertTrue(len(c642["allocations_json"]) > 0)

        # case_643: 1 misroute + 2 unresolved out of 100 = 3.0% worst-case > 2.0% (FAIL)
        b643 = self.store.get_case_bundle(self.scored["case_643"])
        c643 = analyze_and_allocate(b643)
        for dm in c643["decision_metrics_json"]:
            if dm["ad_variant_id"] == "ad_191":
                self.assertFalse(dm["secondary"]["meets_limit"])

    def test_feasibility_deadline_and_capacity(self) -> None:
        bundle = self.store.get_case_bundle(self.scored["case_433"])
        calc = analyze_and_allocate(bundle)
        opts = {o["slot_name"]: o for o in calc["test_feasibility"]["options"]}
        self.assertFalse(opts["Standard"]["fits_deadline"])
        self.assertTrue(opts["Accelerated"]["fits_deadline"])
        self.assertTrue(opts["Accelerated"]["fits_budget"])

    def test_minimum_confirmed_outcomes_constraint(self) -> None:
        bundle = self.store.get_case_bundle(self.scored["case_102"])
        calc = analyze_and_allocate(bundle)
        self.assertEqual(calc["constraints"]["min_confirmed_outcomes"], 11)
        for a in calc["allocations_json"]:
            dm = next(
                d for d in calc["decision_metrics_json"]
                if d["ad_variant_id"] == a["ad_variant_id"] and d["scope"]["scope_id"] == a["scope"]["scope_id"]
            )
            self.assertGreaterEqual(dm["qualifying_outcomes"], 11)

    def test_case_36_signed_per_ad_contribution(self) -> None:
        bundle = self.store.get_case_bundle(self.scored["case_36"])
        calc = analyze_and_allocate(bundle)
        self.assertEqual(calc["constraints"]["per_ad_contribution_usd"], {"ad_09": 22.0, "ad_11": 25.0})
        self.assertEqual(
            sum(a["allocation_usd"] for a in calc["allocations_json"]) + calc["unallocated_budget_usd"],
            125,
        )


if __name__ == "__main__":
    unittest.main()
