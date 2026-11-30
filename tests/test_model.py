import unittest

import numpy as np

from model import CU1_SATURATION_M, simulate


class ModelTests(unittest.TestCase):
    def test_baseline_conserves_copper(self) -> None:
        _, cu2_m, cu1_m, _, _ = simulate()
        conserved_total_m = 2.0 * cu2_m + cu1_m
        self.assertLess(
            np.max(np.abs(conserved_total_m - conserved_total_m[0])),
            1.0e-7,
        )

    def test_cu2_depletion_stops_simulation_without_negative_concentration(self) -> None:
        _, cu2_m, cu1_m, _, _ = simulate(initial_cu2_m=0.1)
        self.assertAlmostEqual(cu2_m[-1], 0.0, delta=1.0e-7)
        self.assertGreaterEqual(float(np.min(cu2_m)), -1.0e-7)
        self.assertLess(cu1_m[-1], CU1_SATURATION_M)


if __name__ == "__main__":
    unittest.main()
