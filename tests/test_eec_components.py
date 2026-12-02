import unittest

import numpy as np

from eis_services import circuit_parameters, eec_component_curves


def _parameter_map(circuit, values):
    parameters = circuit_parameters(circuit)
    names = [parameter.name for parameter in parameters]
    assert len(names) == len(values)
    return names, list(values)


class EECComponentCurveTests(unittest.TestCase):
    def test_two_randles_branches_labeled_by_r_and_shifted_by_cumulative_resistance(self):
        circuit = "R0-L0-p(R1,CPE1)-p(R2,CPE2)"
        names, values = _parameter_map(
            circuit, [10.0, 1e-6, 50.0, 1e-4, 0.8, 200.0, 3e-3, 0.9]
        )
        frequency = np.logspace(4, -2, 50)
        curves = eec_component_curves(circuit, names, values, frequency)

        self.assertEqual([curve.label for curve in curves], ["R1", "R2"])
        self.assertAlmostEqual(curves[0].shift_ohm, 10.0)
        self.assertAlmostEqual(curves[1].shift_ohm, 60.0)
        self.assertLess(curves[0].tau_s, curves[1].tau_s)

        from impedance.models.circuits import CustomCircuit

        branch = CustomCircuit("p(R1,CPE1)", initial_guess=[50.0, 1e-4, 0.8])
        branch.parameters_ = np.array([50.0, 1e-4, 0.8])
        np.testing.assert_allclose(
            curves[0].impedance, branch.predict(frequency), rtol=1e-9, atol=1e-12
        )

    def test_curves_sorted_by_tau_regardless_of_circuit_order(self):
        # tau(R2 branch) << tau(R1 branch), so R2 must come first even though
        # p(R1,CPE1) appears first in the circuit string.
        circuit = "R0-p(R1,CPE1)-p(R2,CPE2)"
        names, values = _parameter_map(
            circuit, [10.0, 50.0, 1e-4, 0.8, 10.0, 1e-6, 0.9]
        )
        frequency = np.logspace(5, -3, 200)
        curves = eec_component_curves(circuit, names, values, frequency)

        self.assertEqual([curve.label for curve in curves], ["R2", "R1"])
        self.assertLess(curves[0].tau_s, curves[1].tau_s)
        self.assertAlmostEqual(curves[0].shift_ohm, 10.0)
        self.assertAlmostEqual(curves[1].shift_ohm, 20.0)

        from impedance.models.circuits import CustomCircuit

        branch = CustomCircuit("p(R2,CPE2)", initial_guess=[10.0, 1e-6, 0.9])
        branch.parameters_ = np.array([10.0, 1e-6, 0.9])
        np.testing.assert_allclose(
            curves[0].impedance, branch.predict(frequency), rtol=1e-9, atol=1e-12
        )

    def test_series_only_circuit_has_no_arcs(self):
        names, values = _parameter_map("R0-L0", [5.0, 1e-6])
        curves = eec_component_curves("R0-L0", names, values, np.logspace(3, -1, 10))
        self.assertEqual(curves, [])

    def test_single_parallel_branch_has_zero_shift(self):
        names, values = _parameter_map("p(R1,CPE1)", [30.0, 1e-5, 0.9])
        curves = eec_component_curves(
            "p(R1,CPE1)", names, values, np.logspace(3, -2, 20)
        )
        self.assertEqual(len(curves), 1)
        self.assertEqual(curves[0].label, "R1")
        self.assertAlmostEqual(curves[0].shift_ohm, 0.0)

    def test_blocking_series_element_contributes_no_shift(self):
        names, values = _parameter_map("C0-p(R1,CPE1)", [1e-6, 25.0, 2e-4, 0.85])
        curves = eec_component_curves(
            "C0-p(R1,CPE1)", names, values, np.logspace(3, -2, 20)
        )
        self.assertEqual(len(curves), 1)
        self.assertAlmostEqual(curves[0].shift_ohm, 0.0)

    def test_mismatched_parameter_count_rejected(self):
        with self.assertRaises(ValueError):
            eec_component_curves(
                "R0-p(R1,CPE1)", ["R0", "R1"], [1.0], np.logspace(2, -1, 5)
            )


if __name__ == "__main__":
    unittest.main()
