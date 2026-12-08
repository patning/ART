"""CPU scientific contracts retained from the experiment development checks."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from art import statistics
from experiments.appearance import data, paired_appearance, runtime, stress
from tests import mechanism_fixtures, calibration_fixtures


class CoreTests(unittest.TestCase):
    def test_mechanisms_and_factual_selection(self):
        # Exact moments test gain/rotation/identity selection and target-map errors.
        mechanism_fixtures.audit()

    def test_calibration_nominal_alias_and_feasibility(self):
        calibration_fixtures.run()

    def test_paired_appearance_bootstrap(self):
        with tempfile.TemporaryDirectory() as folder:
            result = paired_appearance.audit(statistics, folder)
        self.assertTrue(result["passed"])

    def test_registered_stress_design(self):
        plan = stress.proposal()
        cells = stress.cases(plan)
        self.assertEqual(len(cells), 80)
        self.assertEqual(len(cells) * len(plan["seeds"]), 400)
        self.assertEqual(len({c["case_id"] for c in cells}), 80)
        self.assertEqual(len(stress.smoke_cases(plan)), 4)

    def test_visual_pairing(self):
        # Equal block seeds must preserve physical draws across appearance modes.
        plan = json.loads((runtime.HERE / "protocol_plan.json").read_text())
        for first, second in (("rotating", "rotating_appearance"),
                              ("combined", "combined_appearance")):
            self.assertEqual(plan["primary_seeds"][first], plan["primary_seeds"][second])
            self.assertEqual(data.physical_regime(first), data.physical_regime(second))
            self.assertNotEqual(data.appearance_mode(first), data.appearance_mode(second))

    def test_command_counts_and_complete_ablations(self):
        from experiments.reproduce import commands
        self.assertEqual(len(list(commands("mechanism"))), 64)
        self.assertEqual(len(list(commands("appearance"))), 81)
        self.assertEqual(len(list(commands("calibration"))), 61)
        jobs = list(commands("ablations"))
        self.assertEqual(len(jobs), 11)
        self.assertEqual([int(j[-1]) for j in jobs[:-1]], list(range(10)))


if __name__ == "__main__":
    unittest.main()
