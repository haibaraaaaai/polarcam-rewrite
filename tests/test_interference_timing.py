"""Exposure matching and the phase-averaging assumptions behind the readout."""

import unittest

import numpy as np

from polarcam.live.interference_timing import one_cycle_timing, timing_readout


class ExposureMatchingTests(unittest.TestCase):
    def test_rounded_handover_settings_are_not_one_cycle(self):
        result = one_cycle_timing(1200.0, 830.0)
        self.assertAlmostEqual(result["target_hz"], 833.333333333333)
        self.assertAlmostEqual(result["cycles_per_exposure"], 0.996)
        self.assertAlmostEqual(result["cycle_error_percent"], -0.4)
        self.assertAlmostEqual(result["duration_error_us"], -4.819277108434)

    def test_match_uses_quantized_hardware_exposure(self):
        exposure = 1205.0
        result = one_cycle_timing(exposure, 1e6 / exposure)
        self.assertAlmostEqual(result["cycles_per_exposure"], 1.0)
        self.assertAlmostEqual(result["duration_error_us"], 0.0)
        self.assertNotAlmostEqual(result["target_hz"], 830.0)

    def test_missing_and_invalid_inputs_do_not_report_a_match(self):
        for exposure in (None, 0, -1, float("nan"), float("inf")):
            self.assertIn("Waiting", timing_readout(exposure, "830"))
        for drive in ("", "bad", "0", "-1", "nan", "inf", "1e999", "1e-320"):
            with self.subTest(drive=drive):
                text = timing_readout(1200, drive)
                self.assertIn("One-cycle target: 833.333333 Hz", text)
                self.assertNotIn("Cycles/exposure:", text)

    def test_half_and_multiple_cycles_are_not_labelled_one_cycle(self):
        self.assertAlmostEqual(one_cycle_timing(600, 830)["cycles_per_exposure"], .498)
        self.assertAlmostEqual(one_cycle_timing(2400, 1e6 / 1200)["cycle_error_percent"], 100)


class PhaseIntegrationTests(unittest.TestCase):
    @staticmethod
    def average(cycles, phase_peak, starts):
        # Unit-period triangular displacement, including both turning points.
        u = np.linspace(0, cycles, 20001)
        phase = phase_peak * (4 * np.abs((starts[:, None] + u) % 1 - .5) - 1)
        return np.trapezoid(np.exp(1j * phase), u, axis=1) / cycles

    def test_full_cycle_removes_start_phase_dependence_but_not_static_bias(self):
        starts = np.linspace(0, 1, 33)
        for peak in (1.0, np.pi, 2 * np.pi):
            measured = self.average(1, peak, starts)
            np.testing.assert_allclose(measured, np.sinc(peak / np.pi), atol=1e-7)
        self.assertGreater(abs(self.average(1, 1.0, starts)[0]), .8)

    def test_doubled_excursion_does_not_fix_arbitrary_half_cycle_exposures(self):
        starts = np.linspace(0, 1, 33)
        residual = self.average(.5, 2 * np.pi, starts)
        self.assertGreater(np.max(np.abs(residual)), .3)
        self.assertLess(np.min(np.abs(residual)), 1e-7)


if __name__ == "__main__":
    unittest.main()
