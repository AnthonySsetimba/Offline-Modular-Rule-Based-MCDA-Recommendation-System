"""Tests for the pipeline.   Run:  python3 -m unittest discover -s tests -v   (from karamoja_pipeline/)

The worked-example tests check that the code reproduces, to 3 decimals, the numbers printed in the
methodology explainer.  The scenario tests check invariants that must hold on any data.
"""
import csv
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
DATA = os.path.abspath(os.path.join(ROOT, "..", "karamoja_dataset"))
FIX = os.path.join(ROOT, "tests", "fixtures", "worked_example")

from pipeline import CRITERIA, allocation, bwm, checks, intake, rules, scoring  # noqa: E402
import run_pipeline  # noqa: E402

SCEN = ["A_baseline", "B_scarcity", "C_high_competition", "D_perishable_heavy", "E_sparse_data"]


def build(scenario_dir, weights_path):
    ref = intake.load_reference(DATA)
    ds = intake.load_scenario(ref, scenario_dir)
    w = bwm.load_weights(weights_path)["weights"]
    pairs, feas, excl = rules.filter_pairs(ds)
    scored = scoring.score_pairs(feas, ds, w)
    return ds, w, pairs, feas, excl, scored


class TestBWM(unittest.TestCase):
    def test_explainer_example(self):
        r = bwm.load_weights(os.path.join(FIX, "bwm.json"))
        w = r["weights"]
        self.assertAlmostEqual(w["proximity"], 1 / 6, places=3)
        self.assertAlmostEqual(w["urgency"], 0.5, places=3)
        self.assertAlmostEqual(w["shelf_life_slack"], 1 / 12, places=3)
        self.assertAlmostEqual(w["recipient_size"], 0.25, places=3)
        self.assertLess(r["experts"][0]["xi"], 1e-6)
        self.assertAlmostEqual(r["experts"][0]["cr"], 0.0, places=6)

    def test_weights_sum_to_one_and_nonnegative(self):
        r = bwm.load_weights(os.path.join(ROOT, "config", "bwm_panel.json"))
        self.assertAlmostEqual(sum(r["weights"].values()), 1.0, places=9)
        self.assertTrue(all(v >= 0 for v in r["weights"].values()))
        self.assertEqual(len(r["experts"]), 5)

    def test_invalid_judgements_rejected(self):
        ok_b = {"proximity": 3, "urgency": 1, "shelf_life_slack": 6, "recipient_size": 2}
        ok_w = {"proximity": 2, "urgency": 6, "shelf_life_slack": 1, "recipient_size": 3}
        with self.assertRaises(ValueError):
            bwm.solve_bwm(CRITERIA, "urgency", "urgency", ok_b, ok_w)
        bad = dict(ok_b, proximity=11)
        with self.assertRaises(ValueError):
            bwm.solve_bwm(CRITERIA, "urgency", "shelf_life_slack", bad, ok_w)
        bad = dict(ok_b, urgency=2)          # best vs itself must be 1
        with self.assertRaises(ValueError):
            bwm.solve_bwm(CRITERIA, "urgency", "shelf_life_slack", bad, ok_w)

    def test_inconsistent_expert_gets_positive_xi(self):
        # E4 in the illustrative panel is deliberately a little inconsistent
        r = bwm.load_weights(os.path.join(ROOT, "config", "bwm_panel.json"))
        self.assertTrue(any(e["xi"] > 1e-6 for e in r["experts"]))

    def test_roc_weights(self):
        w = bwm.roc_weights(["urgency", "recipient_size", "proximity", "shelf_life_slack"])
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertGreater(w["urgency"], w["recipient_size"])
        self.assertGreater(w["recipient_size"], w["proximity"])
        self.assertGreater(w["proximity"], w["shelf_life_slack"])
        self.assertAlmostEqual(w["urgency"], (1 + 1/2 + 1/3 + 1/4) / 4)


class TestWorkedExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds, cls.w, cls.pairs, cls.feas, cls.excl, cls.scored = build(FIX, os.path.join(FIX, "bwm.json"))
        cls.idx = {(r["lot_id"], r["point_id"]): r for r in cls.scored}

    def test_seven_of_nine_feasible(self):
        self.assertEqual((len(self.pairs), len(self.feas), len(self.excl)), (9, 7, 2))

    def test_the_two_exclusions_and_reasons(self):
        ex = {(e["lot_id"], e["point_id"]): e for e in self.excl}
        self.assertEqual(set(ex), {("S3", "R1"), ("S3", "R2")})
        self.assertFalse(ex[("S3", "R1")]["R3"])               # food type
        self.assertTrue(ex[("S3", "R1")]["R1"])
        self.assertFalse(ex[("S3", "R2")]["R1"])               # shelf life 3 < 2.29 + 1
        self.assertAlmostEqual(ex[("S3", "R2")]["transit_days"], 500 / 280 + 0.5, places=6)

    def test_transit_time(self):
        p = [x for x in self.pairs if (x["lot_id"], x["point_id"]) == ("S1", "R1")][0]
        self.assertAlmostEqual(p["transit_days"], 300 / 280 + 0.5, places=6)

    def test_scores_match_explainer_table(self):
        expected = {("S2", "R1"): 0.984, ("S1", "R1"): 0.952, ("S2", "R2"): 0.616, ("S1", "R2"): 0.583,
                    ("S2", "R3"): 0.259, ("S1", "R3"): 0.237, ("S3", "R3"): 0.149}
        for k, v in expected.items():
            self.assertAlmostEqual(self.idx[k]["score"], v, places=3, msg=str(k))
        self.assertEqual([(r["lot_id"], r["point_id"]) for r in self.scored], list(expected))
        self.assertEqual(self.scored[0]["rank"], 1)

    def test_contributions_sum_to_score(self):
        for r in self.scored:
            self.assertAlmostEqual(sum(r["contrib"].values()), r["score"], places=12)

    def test_greedy_without_priority_matches_explainer(self):
        res = allocation.greedy_allocate(self.scored, self.ds, time_critical_priority=False)
        got = [(a["lot_id"], a["point_id"], round(a["kg"])) for a in res["allocations"]]
        self.assertEqual(got, [("S2", "R1", 8000), ("S1", "R1", 7000), ("S1", "R2", 3000), ("S1", "R3", 2500)])
        self.assertAlmostEqual(res["supply_left"]["S3"], 4000)          # all vegetables unallocated
        lp = allocation.lp_benchmark(self.scored, self.ds)
        self.assertAlmostEqual(res["objective"], lp["objective"], places=3)   # ratio 1.000
        self.assertAlmostEqual(res["objective"], 16875.8, places=1)

    def test_greedy_with_priority_rescues_vegetables(self):
        res = allocation.greedy_allocate(self.scored, self.ds, time_critical_priority=True)
        got = [(a["lot_id"], a["point_id"], round(a["kg"])) for a in res["allocations"]]
        self.assertEqual(got[0], ("S3", "R3", 2500))
        self.assertEqual(set(got[1:]), {("S2", "R1", 8000), ("S1", "R1", 7000), ("S1", "R2", 3000)})
        self.assertAlmostEqual(res["supply_left"]["S3"], 1500)
        self.assertAlmostEqual(res["supply_left"]["S1"], 10000)
        lots_left, pts_left = allocation.unallocated_report(res, self.scored, self.excl, self.ds)
        self.assertEqual([l["lot_id"] for l in lots_left], ["S1", "S3"])
        self.assertEqual(pts_left, [])


class TestScoringProperties(unittest.TestCase):
    def test_dominating_pair_scores_higher_and_topsis_agrees(self):
        ds, w, _, _, _, scored = build(FIX, os.path.join(FIX, "bwm.json"))
        top, bottom = scored[0], scored[-1]
        self.assertGreater(top["score"], bottom["score"])
        ts = scoring.topsis_scores(scored, w)
        self.assertGreater(ts[0], ts[-1])
        self.assertTrue(all(0 <= t <= 1 for t in ts))

    def test_constant_criterion_gets_value_one(self):
        ds, w, _, feas, _, _ = build(FIX, os.path.join(FIX, "bwm.json"))
        one = [feas[0]]
        rows = scoring.normalise(one, ds)
        self.assertTrue(all(v == 1.0 for v in rows[0]["v"].values()))


class TestIntake(unittest.TestCase):
    def test_rejections_and_flagged_defaults(self):
        tmp = tempfile.mkdtemp()
        try:
            def w(name, header, rows):
                with open(os.path.join(tmp, name), "w", newline="") as f:
                    c = csv.writer(f); c.writerow(header); c.writerows(rows)
            w("surplus_lots.csv", ["lot_id", "source_town", "region", "food_type", "quantity_kg", "shelf_life_days"],
              [["X1", "Soroti", "Teso", "maize_grain", 5000, 90],
               ["X2", "Soroti", "Teso", "", 5000, 90],                   # missing food type -> reject
               ["X3", "Atlantis", "Teso", "beans", 5000, 90],             # unknown town -> reject
               ["X4", "Mbale", "Elgon", "beans", -5, 90]])                # bad quantity -> reject
            w("demand_points.csv", ["point_id", "district", "facility_type", "required_kg", "beneficiaries", "urgency_ipc"],
              [["Y1", "Moroto", "school", 3000, 1500, 4],
               ["Y2", "Moroto", "school", 3000, "", ""],                  # optional blanks -> defaults + flags
               ["Y3", "Narnia", "school", 3000, 1000, 3]])                # unknown district -> reject
            w("pair_distances.csv", ["lot_id", "point_id", "distance_km"], [["X1", "Y1", 200]])  # X1->Y2 missing
            ds = intake.load_scenario(intake.load_reference(DATA), tmp)
            self.assertEqual(list(ds.lots), ["X1"])
            self.assertEqual(list(ds.points), ["Y1", "Y2"])
            rej = {(r["record_type"], r["id"]) for r in ds.rejections}
            self.assertEqual(rej, {("lot", "X2"), ("lot", "X3"), ("lot", "X4"), ("point", "Y3"), ("pair", "X1->Y2")})
            self.assertEqual(ds.points["Y2"]["urgency"], 4.0)             # district baseline for Moroto
            self.assertEqual(ds.points["Y2"]["beneficiaries"], 1500.0)    # facility-type median
            self.assertEqual(len(ds.flags["Y2"]), 2)
            self.assertNotIn("Y1", ds.flags)
        finally:
            shutil.rmtree(tmp)

    def test_scenario_e_has_flags_and_no_rejections(self):
        ds = intake.load_scenario(intake.load_reference(DATA), os.path.join(DATA, "scenarios", "E_sparse_data"))
        self.assertEqual(ds.rejections, [])
        self.assertGreater(len(ds.flags), 0)
        self.assertTrue(all(p["urgency"] and p["beneficiaries"] for p in ds.points.values()))


class TestScenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.res = {}
        for s in SCEN:
            cls.res[s] = run_pipeline.run_one(s, os.path.join(DATA, "scenarios", s), DATA,
                                              os.path.join(ROOT, "config", "bwm_panel.json"),
                                              cls.tmp, quiet=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_no_constraint_violations_anywhere(self):
        for s, r in self.res.items():
            for v in ("V3", "V3p"):
                self.assertEqual(r[v]["C1"]["violations"], 0, f"{s} {v}: {r[v]['C1']['details']}")

    def test_coverage_in_bounds_and_allocated_not_above_supply(self):
        for s, r in self.res.items():
            for v in ("V3", "V3p"):
                self.assertLessEqual(r[v]["C2"]["coverage"], 1.0 + 1e-9, s)
                self.assertGreaterEqual(r[v]["C2"]["coverage"], 0.0)

    def test_greedy_never_beats_lp_optimum(self):
        for s, r in self.res.items():
            for v in ("V3", "V3p"):
                self.assertLessEqual(r[v]["C4"]["greedy_objective"], r[v]["C4"]["lp_objective"] + 1e-6, f"{s} {v}")

    def test_scarcity_scenario_cannot_exceed_supply_ratio(self):
        self.assertLessEqual(self.res["B_scarcity"]["V3"]["C2"]["coverage"], 0.40 + 1e-6)

    def test_priority_never_leaves_more_perishables_than_pure_score_order(self):
        for s, r in self.res.items():
            self.assertLessEqual(r["V3"]["C3"]["time_critical_kg_unallocated"],
                                 r["V3p"]["C3"]["time_critical_kg_unallocated"] + 1e-6, s)

    def test_sensitivity_and_cross_method_present(self):
        for s, r in self.res.items():
            self.assertIsNotNone(r["C5"], s)
            self.assertGreater(r["C5"]["kendall_tau_mean"], 0.8, s)
            self.assertIsNotNone(r["C6"], s)

    def test_output_files_written(self):
        for s in SCEN:
            for f in ("weights.json", "intake_log.json", "pairs_all.csv", "excluded_pairs.csv", "V1_rules_only.csv",
                      "V2_ranked_pairs.csv", "V3_allocations.csv", "V3p_allocations.csv", "V3_unallocated.csv",
                      "V3_unserved_demand.csv", "explanations_V3.md", "run_summary.json"):
                self.assertTrue(os.path.exists(os.path.join(self.tmp, s, f)), f"{s}/{f}")

    def test_v1_baseline_is_neutral_order(self):
        with open(os.path.join(self.tmp, "A_baseline", "V1_rules_only.csv")) as f:
            rows = [(r["lot_id"], r["point_id"]) for r in csv.DictReader(f)]
        self.assertEqual(rows, sorted(rows))

    def test_explanations_cover_every_allocation(self):
        for s in SCEN:
            with open(os.path.join(self.tmp, s, "V3_allocations.csv")) as f:
                n = sum(1 for _ in csv.DictReader(f))
            with open(os.path.join(self.tmp, s, "explanations_V3.md"), encoding="utf-8") as f:
                text = f.read()
            self.assertEqual(sum(1 for line in text.splitlines() if line.startswith("## ")), n, s)


class TestDeterminismAndOrdering(unittest.TestCase):
    def test_two_runs_identical(self):
        outs = []
        for _ in range(2):
            tmp = tempfile.mkdtemp()
            run_pipeline.run_one("A_baseline", os.path.join(DATA, "scenarios", "A_baseline"), DATA,
                                 os.path.join(ROOT, "config", "bwm_panel.json"), tmp, quiet=True)
            outs.append({f: open(os.path.join(tmp, "A_baseline", f), "rb").read()
                         for f in ("V3_allocations.csv", "V2_ranked_pairs.csv", "explanations_V3.md", "weights.json")})
            shutil.rmtree(tmp)
        self.assertEqual(outs[0], outs[1])

    def test_shelf_life_ordering_serves_the_most_perishable_lot(self):
        ds, w, _, _, excl, scored = build(os.path.join(DATA, "scenarios", "A_baseline"),
                                          os.path.join(ROOT, "config", "bwm_panel.json"))
        by_score = allocation.greedy_allocate(scored, ds, True, "score")
        by_life = allocation.greedy_allocate(scored, ds, True, "shelf_life")
        served = lambda res, lot: sum(a["kg"] for a in res["allocations"] if a["lot_id"] == lot)
        self.assertEqual(served(by_score, "L11"), 0)         # 2-day lot is starved under Chapter 3 ordering
        self.assertGreater(served(by_life, "L11"), 0)        # ...and served under most-perishable-first
        self.assertEqual(checks.c1_constraint_integrity(by_life, ds)["violations"], 0)

    def test_bad_tc_order_rejected(self):
        ds, w, _, _, _, scored = build(FIX, os.path.join(FIX, "bwm.json"))
        with self.assertRaises(ValueError):
            allocation.greedy_allocate(scored, ds, True, "random")


if __name__ == "__main__":
    unittest.main()
