import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import FeatureTest, make_model

from uai import update


class CurrentModelFitTests(FeatureTest):
    def setUp(self):
        super().setUp()
        self.large = make_model("large", name="Large", hf_repo="org/large",
                                quants={"Q4_K_M": 8.0}, ugi=80, natint=80)
        self.small = make_model("small", name="Small", hf_repo="org/small",
                                quants={"Q4_K_M": 3.0}, ugi=20, natint=20)
        self.hw = {"mode": "cpu", "budget_gb": 6.0, "ram_gb": 10.0, "free_disk_gb": 50.0}

    def installed(self, model, quant="Q4_K_M"):
        return {"model": {"id": model.id}, "my_ai": {"ref": model.ref(quant)}}

    def test_higher_scoring_model_that_no_longer_fits_does_not_block_switch(self):
        plan = update.plan(self.installed(self.large), [self.large, self.small], self.hw)
        self.assertTrue(plan["switch"])
        self.assertEqual(plan["best"]["id"], "small")
        self.assertIn("memory", plan["message"])

    def test_same_model_can_switch_from_oversized_quant_to_fitting_quant(self):
        self.small.quants["Q8_0"] = 8.0
        plan = update.plan(self.installed(self.small, "Q8_0"), [self.small], self.hw)
        self.assertTrue(plan["switch"])
        self.assertEqual(plan["best"]["ref"], self.small.ref("Q4_K_M"))
        self.assertIn("Q8_0", plan["message"])
        self.assertIn("Q4_K_M", plan["message"])

    def test_explicit_lower_quant_that_fits_is_kept(self):
        self.small.quants["Q3_K_M"] = 2.5
        plan = update.plan(self.installed(self.small, "Q3_K_M"), [self.small], self.hw)
        self.assertFalse(plan["switch"])

    def test_current_model_still_fits_keeps_existing_behavior(self):
        plan = update.plan(self.installed(self.large), [self.large, self.small], dict(self.hw, budget_gb=12.0))
        self.assertFalse(plan["switch"])

    def test_no_replacement_that_fits_does_not_offer_switch(self):
        plan = update.plan(self.installed(self.large), [self.large], self.hw)
        self.assertFalse(plan["switch"])


if __name__ == "__main__":
    unittest.main()
