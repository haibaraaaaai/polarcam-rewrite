"""Checks on inversion, conventions, density mass and streamed TDMS handling."""
from pathlib import Path
import sys
import json
import tempfile
import unittest

import numpy as np
from nptdms import TdmsWriter, ChannelObject

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'src'))
import apd_analysis as apd


def forward(theta, phi, model):
    sin2 = np.sin(theta)**2
    polarizers = np.deg2rad([0, 90, 45, 135])
    return model['A']+model['B']*sin2[:, None]+model['C']*sin2[:, None]*np.cos(2*(polarizers-phi[:, None]))


class ScientificChecks(unittest.TestCase):
    def test_circular_increment_is_branch_independent(self):
        np.testing.assert_allclose(apd.circular_difference_deg([1, 359, 190], [359, 1, 10]), [2, -2, -180])
        np.testing.assert_allclose(apd.circular_difference_deg([361, -1, 550], [-1, 361, 10]), [2, -2, -180])

    def test_inverse_order_offsets_and_angles(self):
        model = apd.theta_model()
        theta, phi = np.deg2rad([7, 24, 59, 83]), np.deg2rad([-65, 0, 32, 84])
        expected = forward(theta, phi, model)
        gains = np.array([1., .8, 1.2, .95]); offsets = np.array([.02, .03, -.01, .08])
        raw = (expected@np.linalg.inv(apd.polarcam_apd_inverse()).T)/gains+offsets
        actual = apd.correct_polarcam_apd(raw-offsets, gains)
        result = apd.recover(actual, model)
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        np.testing.assert_allclose(result['theta'], theta, atol=1e-12)
        np.testing.assert_allclose(result['phi'], phi, atol=1e-12)

    def test_invalid_angles_and_pole_not_fabricated(self):
        model = apd.theta_model()
        c = np.array([[1, 1, 1, 1], [1.99, .01, 1, 1], [-.1, 1, 1, 1], [0, 0, 0, 0]])
        a = apd.recover(c, model)
        self.assertEqual(a['theta'][0], 0)
        self.assertTrue(np.isnan(a['phi'][0]))
        self.assertTrue(np.isnan(a['theta'][1:]).all())
        self.assertFalse(a['valid'].any())

    def test_cone_axis_rotation_and_projection(self):
        n = np.array([.8, 0, .6]); e1 = np.array([0, 1., 0]); e2 = np.cross(n, e1)
        phase = np.linspace(0, 2*np.pi, 1200, endpoint=False); alpha = .75
        p = np.cos(alpha)*n+np.sin(alpha)*(np.cos(phase)[:, None]*e1+np.sin(phase)[:, None]*e2)
        fit = apd.cone_fit(p)
        self.assertGreater(abs(fit['n']@n), 1-1e-10)
        self.assertLess(fit['rms_deg'], 1e-7)
        np.testing.assert_allclose(fit['rotation'].T@fit['rotation'], np.eye(3), atol=1e-13)
        np.testing.assert_allclose((p@fit['rotation'])@fit['rotation'].T, p, atol=1e-13)
        xy = apd.stereo(p); r2 = np.sum(xy**2, 1)/4
        back = np.column_stack((xy[:, 0]/(1+r2), xy[:, 1]/(1+r2), (1-r2)/(1+r2)))
        np.testing.assert_allclose(back, p, atol=1e-12)

    def test_branch_and_solid_angle_mass(self):
        rng = np.random.default_rng(97)
        theta = np.arccos(rng.uniform(0, 1, 200000)); phi = rng.uniform(-np.pi/2, np.pi/2, len(theta))
        cut = .43
        ph = apd.wrap(phi, cut)
        np.testing.assert_allclose(np.cos(2*ph), np.cos(2*phi), atol=1e-14)
        np.testing.assert_allclose(np.sin(2*ph), np.sin(2*phi), atol=1e-14)
        te = np.linspace(0, np.pi/2, 20); pe = np.linspace(cut, cut+np.pi, 30)
        area = apd.solid_angles(te, pe)
        self.assertAlmostEqual(area.sum(), np.pi, places=12)
        counts = np.histogram2d(theta, ph, bins=(te, pe))[0]
        density = counts/len(theta)/area
        self.assertAlmostEqual(np.sum(density*area), 1, places=12)
        th_counts = counts.sum(1)/len(theta)
        self.assertLess(np.max(np.abs(th_counts-(np.cos(te[:-1])-np.cos(te[1:])))), .003)

    def test_tdms_name_mapping_stream_tail_and_saturation(self):
        model = apd.theta_model(); samples = 2333; dt = 4e-6
        phi = np.linspace(.1, 3., samples); theta = np.full(samples, .8)
        ideal = forward(theta, phi, model)
        raw = ideal@np.linalg.inv(apd.polarcam_apd_inverse()).T
        # Make one documented ADC rail hit in the native data.
        raw[11, 0] = .5
        native_by_ai = [raw[:, 1], raw[:, 2], raw[:, 3], raw[:, 0]]
        props = {'wf_increment':dt, 'unit_string':'Volts', 'wf_start_offset':0.}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'fixture.tdms'
            with TdmsWriter(path) as writer:
                # Intentionally scrambled storage order tests named-channel mapping.
                writer.write_segment([ChannelObject('g', f'Dev/ai{k}', native_by_ai[k], props) for k in (2, 0, 3, 1)])
            rec = apd.Recording(path, model, adc_rails=(-1, .5), chunk_samples=1000)
            window = rec.window(0, 20*dt)
            np.testing.assert_allclose(window['raw'], raw[:20])
            self.assertFalse(window['valid'][11])
            run = apd.prepare(rec, overview_block=100, preview_size=1000)
            h = apd.histogram_all(run, (1, 10, 100))
            self.assertEqual(h['native_samples'], samples)
            self.assertEqual(h['saturation_flagged'], 1)
            self.assertEqual(h['orientation_valid'], samples-1)
            self.assertEqual(h['averaging'][100]['total'], 23)
            self.assertEqual(h['averaging'][100]['valid'], 22)
            self.assertEqual(h['averaging'][100]['tail'], 33)
            self.assertEqual(h['lab'].sum(), h['relative'].sum())
            fig, report = apd.dynamics_plot(run, 0, samples*dt, nperseg=256)
            self.assertEqual(report['samples'], samples-12)
            self.assertAlmostEqual(report['actual_valid_window_s'][0], 12*dt)
            json.dumps(report)  # Export must not contain unhandled NumPy scalar types.
            apd.plt.close(fig)


if __name__ == '__main__':
    unittest.main(verbosity=2)
