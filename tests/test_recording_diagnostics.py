import unittest
import numpy as np

from polarcam.live import recording_diagnostics as diag
from polarcam.optics import camera_theta_models, radius_from_theta


class RecordingDiagnosticsTests(unittest.TestCase):
    def test_xy_summary_distinguishes_radius_variation_from_rotation(self):
        # Rotation at fixed r has negligible radius SD but substantial X/Y spread.
        phi = np.linspace(0, 2*np.pi, 100, endpoint=False)
        result = diag.xy_summary(.2*np.column_stack((np.cos(phi), np.sin(phi))))
        self.assertEqual(result['n_valid'], 100)
        self.assertAlmostEqual(result['r_mean'], .2)
        self.assertLess(result['r_std'], 1e-12)
        self.assertGreater(result['xy_p14_p86_spread_max'], .3)
        # A single outlier changes full range, but not the central percentile span.
        quiet = [(0.1, 0.2)]*99 + [(1.1, 0.2)]
        result = diag.xy_summary(quiet)
        self.assertEqual(result['xy_p14_p86_spread_max'], 0)
        self.assertAlmostEqual(result['range_x'], 1)
        self.assertGreater(result['r_max'], 1)  # No r/theta selection in this summary.

    def test_xy_summary_reports_invalid_samples_and_json_safe_missing_values(self):
        import json
        result = diag.xy_summary([(0.3, 0.4), (np.nan, 1), (1, np.inf)])
        self.assertEqual(result['n_frames'], 3)
        self.assertEqual(result['n_valid'], 1)
        self.assertAlmostEqual(result['r_mean'], .5)
        self.assertEqual(result['r_std'], 0)
        for values in ([], [(np.nan, 0)]):
            result = diag.xy_summary(values)
            self.assertEqual(result['n_valid'], 0)
            self.assertIsNone(result['xy_p14_p86_spread_max'])
            self.assertIsNone(result['r_mean'])
            json.dumps(result, allow_nan=False)

    def test_theta_recovery_keeps_invalid_gaps_and_radius_above_limit(self):
        for model in camera_theta_models().values():
            expected = np.radians([0, 30, 60, 90])
            r = radius_from_theta(expected, model['A'], model['B'], model['C'])
            xy = np.column_stack((np.r_[r, 1.1, np.nan], np.zeros(6)))
            radius, phi, theta = diag.orientation_series(xy, model)
            np.testing.assert_allclose(theta[:4], expected, atol=1e-7)
            self.assertTrue(np.isnan(theta[4:]).all())
            self.assertEqual(radius[4], 1.1)
            self.assertTrue(np.isnan(phi[0]))

    def test_welch_recovers_frequency_variance_and_amplitude_scaling(self):
        fs = 1024
        t = np.arange(8192)/fs
        signal = 3*np.sin(2*np.pi*64*t)
        result = diag.spectra(signal, fs)
        self.assertEqual(result['freq'][np.argmax(result['power'])], 64)
        self.assertAlmostEqual(np.sum(result['power'])*result['df'], 4.5, places=8)
        doubled = diag.spectra(2*signal, fs)
        np.testing.assert_allclose(doubled['power'], 4*result['power'])

    def test_azimuth_wrap_does_not_invent_spectral_peaks(self):
        t = np.arange(4096)/1024
        continuous = np.radians(88+10*np.sin(2*np.pi*16*t))
        wrapped = (continuous+np.pi/2) % np.pi-np.pi/2
        recovered = diag.unwrap_azimuth(wrapped)
        a = diag.spectra(np.degrees(continuous), 1024, detrend='linear')
        b = diag.spectra(np.degrees(recovered), 1024, detrend='linear')
        np.testing.assert_allclose(a['power'], b['power'], atol=1e-10)
        self.assertEqual(b['freq'][np.argmax(b['power'])], 16)

    def test_rotation_signs_match_scipy_cross_spectrum(self):
        t = np.arange(8192)/1024
        for direction in (1, -1):
            xy = np.column_stack((np.cos(2*np.pi*64*t), direction*np.sin(2*np.pi*64*t)))
            result = diag.spectra(xy, 1024, complex_xy=True)
            self.assertAlmostEqual(result['B'], direction, places=10)
            self.assertEqual(result['freq'][np.argmax(result['power'])], direction*64)
            self.assertEqual(np.sign(result['hand'][result['freq'] == 64])[0], -direction)
        # An inclined line in XY has PSD power, but no net circulation.
        line = np.column_stack((np.sin(2*np.pi*64*t), .3*np.sin(2*np.pi*64*t)))
        result = diag.spectra(line, 1024, complex_xy=True)
        self.assertAlmostEqual(result['B'], 0, places=10)
        self.assertLess(np.max(np.abs(result['hand'])), 1e-12)

    def test_msd_drift_is_quadratic_and_never_bridges_missing_frames(self):
        phi = np.radians(np.linspace(80, 100, 80))
        wrapped = (phi+np.pi/2) % np.pi-np.pi/2
        result = diag.angular_msd(wrapped, 100)
        np.testing.assert_allclose(result['msd'], (result['tau']*100*(phi[1]-phi[0]))**2, rtol=1e-10)
        self.assertAlmostEqual(result['alpha'], 2, places=10)
        disconnected = np.r_[np.zeros(100), np.nan, np.ones(100)]
        gaps = diag.angular_msd(disconnected, 100)
        np.testing.assert_allclose(gaps['msd'], 0)
        np.testing.assert_array_equal(gaps['counts'], 2*(100-np.rint(gaps['tau']*100).astype(int)))
        self.assertTrue(np.isnan(gaps['alpha']))
        spectrum = diag.spectra(disconnected, 100)
        np.testing.assert_allclose(spectrum['power'], 0, atol=1e-20)

    def test_free_angular_random_walk_has_approximately_linear_msd(self):
        phi = np.cumsum(np.random.default_rng(13).normal(0, .01, 80000))
        wrapped = (phi+np.pi/2) % np.pi-np.pi/2
        result = diag.angular_msd(wrapped, 1000)
        self.assertLess(abs(result['alpha']-1), .15)
        self.assertNotIn('is_brownian', result)

    def test_figures_show_degrees_saved_roi_intensity_and_model_limit(self):
        model = camera_theta_models()['water']
        radius = radius_from_theta(np.radians(30), model['A'], model['B'], model['C'])
        xy = np.tile(radius*np.array([np.cos(np.pi/3), np.sin(np.pi/3)]), (100, 1))
        xy[-1] = [1.2, 0]
        figures = diag.make_figures(xy, np.full(100, 409.5), 100, model)
        self.assertEqual(tuple(figures), diag.PLOT_KEYS)
        np.testing.assert_allclose(figures['phi'].axes[0].lines[0].get_ydata()[:-1], 30)
        theta = figures['theta'].axes[0].lines[0].get_ydata()
        np.testing.assert_allclose(theta[:-1], 30)
        self.assertTrue(np.isnan(theta[-1]))
        self.assertEqual(figures['radius'].axes[0].lines[0].get_ydata()[-1], 1.2)
        np.testing.assert_allclose(figures['intensity'].axes[0].lines[0].get_ydata(), 25.5)
        self.assertIn('deg²/Hz', figures['spectrum'].axes[0].get_ylabel())
        for figure in figures.values():
            self.assertTrue(figure.axes[0].get_title())
            self.assertTrue(figure.axes[0].get_xlabel())
            self.assertTrue(figure.axes[0].get_ylabel())
            figure.clear()


if __name__ == '__main__':
    unittest.main()
