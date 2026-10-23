"""Mask-only optics: independent limits, recovery, registration and portability."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from codex.work.signal_processing_guide import optics_simulation as optics
from polarcam.optics import annular_coefficients


class OpticsSimulationTests(unittest.TestCase):
    def circle(self, folder, radius=350, inner=.39):
        centre = radius+2
        yy, xx = np.indices((2*radius+5, 2*radius+5))
        distance = np.hypot(xx-centre, yy-centre)
        binary = (distance <= radius) & (distance >= radius*inner/1.3)
        path = Path(folder)/"annulus.tif"
        Image.fromarray(binary.astype(np.uint8)*255).save(path)
        return dict(mask=path, centre_xy=(centre, centre), outer_radius_px=radius)

    def test_full_pupil_homogeneous_limit_matches_closed_form_fourkas(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = self.circle(folder, inner=0)
            for n in (1.33, 1.5):
                model = optics.build_model(**cfg, n_sample=n, n_oil=n)
                c = np.sqrt(1-(1.3/n)**2)
                a, b, cc = (1/6-c/4+c**3/12, c/8-c**3/8,
                            7/48-c/16-c*c/16-c**3/48)
                th, ph = np.deg2rad([10, 40, 80]), np.deg2rad([25, 67.5, 157.5])
                expected = a+b*np.sin(th[:, None])**2+cc*np.sin(th[:, None])**2*np.cos(
                    2*(np.deg2rad(optics.CHANNEL_ORDER)[None, :]-ph[:, None]))
                np.testing.assert_allclose(optics._predict(model["response"], th, ph),
                                           expected, atol=2e-14)

    def test_circle_mask_matches_radial_integrals_in_other_media(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = self.circle(folder, radius=700)
            for ns, no in ((1.33, 1.51268), (1.398, 1.515), (1.47, 1.51)):
                model = optics.build_model(**cfg, n_sample=ns, n_oil=no)
                a, b, c = annular_coefficients(1.3, .39, ns, no)
                th, ph = np.deg2rad([10, 40, 80]), np.deg2rad([25, 67.5, 157.5])
                expected = a+b*np.sin(th[:, None])**2+c*np.sin(th[:, None])**2*np.cos(
                    2*(np.deg2rad(optics.CHANNEL_ORDER)[None, :]-ph[:, None]))
                # Pixelated hole boundary; the outer circle is integrated exactly.
                np.testing.assert_allclose(optics._predict(model["response"], th, ph),
                                           expected, rtol=2e-4, atol=1e-6)

    def test_invalid_inputs_stay_invalid(self):
        model = optics.build_model("r85_pupil_transmission.tif")
        rows = np.array([[0, 0, 0, 0], [1, np.nan, 1, 1], [-1, 2, 2, 2]])
        result = optics.recover_angles(*rows.T, model=model)
        self.assertEqual(result["status"].tolist(),
                         ["nonpositive_pair_sum", "nonfinite", "negative_intensity"])
        self.assertTrue(np.isnan(result["theta_deg"]).all())

    def test_common_scale_cancels_and_unequal_pairs_leave_residual(self):
        model = optics.build_model("r87_pupil_transmission.tif")
        y = optics.simulate_intensities(55, 37, model=model)
        for scale in (1, 1e4):
            result = optics.recover_angles(*(y*scale), model=model)
            self.assertTrue(any(abs(s["theta_deg"]-55) < 1e-5 for s in result["solutions"][0]))
        y[[0, 2]] *= 1.2
        bad = optics.recover_angles(*y, model=model)
        self.assertGreater(float(bad["relative_residual"]), .05)
        self.assertGreater(abs(float(bad["pair_sum_imbalance"])), .05)

    def test_non_square_mask_axes_rotation_reflection_and_polarity(self):
        with tempfile.TemporaryDirectory() as folder:
            yy, xx = np.indices((201, 261))
            hole = ((xx-122)/18)**2+((yy-106)/25)**2 < 1
            binary = (np.hypot(xx-130, yy-100) <= 85) & ~hole
            path = Path(folder)/"mask.png"
            Image.fromarray(binary.astype(np.uint8)*255).save(path)
            cfg = dict(mask=path, centre_xy=(130, 100), outer_radius_px=85)
            model = optics.build_model(**cfg)
            rotated = optics.build_model(**cfg, rotation_deg=90)
            y = optics.simulate_intensities(43, 23, model=model)
            np.testing.assert_allclose(optics.simulate_intensities(43, 113, model=rotated),
                                       y[[2, 3, 0, 1]], atol=2e-14)
            reflected = optics.build_model(**cfg, flip_x=True)
            np.testing.assert_allclose(optics.simulate_intensities(43, 180-23, model=reflected),
                                       y[[0, 3, 2, 1]], atol=2e-14)
            Image.fromarray((~binary).astype(np.uint8)*255).save(path)
            inverse = optics.build_model(**cfg, white="block")
            np.testing.assert_allclose(model["response"], inverse["response"], atol=2e-14)

    def test_both_supplied_masks_recover_known_axes_across_hemisphere(self):
        theta, phi = np.meshgrid([10, 30, 60, 85], [7, 67.5, 155, 225, 313])
        for name in ("r85", "r87"):
            model = optics.build_model(name+"_pupil_transmission.tif")
            values = optics.simulate_intensities(theta, phi, model=model, scale=1234)
            result = optics.recover_angles(*np.moveaxis(values, -1, 0), model=model)
            for th, ph, fits in zip(theta.ravel(), phi.ravel(), result["solutions"]):
                truth = optics._axis(*np.deg2rad([th, ph]))
                distances = [optics._axis_distance(truth, optics._axis(*np.deg2rad(
                    [f["theta_deg"], f["phi_deg"]]))) for f in fits]
                self.assertTrue(distances)
                self.assertLess(min(distances), .005, (name, th, ph, fits))
                self.assertGreaterEqual(len(fits), 2)
            self.assertLess(np.max(result["relative_residual"]), 1e-8)
            q = model["response"]
            np.testing.assert_allclose(q[0]+q[2], q[1]+q[3], atol=2e-14)
            self.assertGreaterEqual(np.linalg.eigvalsh(q).min(), -1e-14)

    def test_pole_and_equator(self):
        for name in ("r85", "r87"):
            model = optics.build_model(name+"_pupil_transmission.tif")
            y = optics.simulate_intensities([0, 90], [0, 23], model=model)
            pole, equator = optics.recover_angles(*y.T, model=model)["solutions"]
            self.assertTrue(any(s["theta_deg"] < 1e-5 and np.isnan(s["phi_deg"]) for s in pole))
            self.assertTrue(any(abs(s["theta_deg"]-90) < 1e-8 and
                                abs(s["phi_deg"] % 180-23) < 1e-6 for s in equator))

    def test_invalid_geometry_cropped_source_and_rim_cut_are_rejected(self):
        with self.assertRaises(ValueError):
            optics.build_model("r85_pupil_transmission.tif", n_sample=1.0)
        with self.assertRaises(ValueError):
            optics.build_model(optics.HERE/"sources/r87_image_mirror_binary.tif",
                               centre_xy=(230, 217), outer_radius_px=2.4/(1.4/235), white="block")
        with tempfile.TemporaryDirectory() as folder:
            cfg = self.circle(folder, radius=100)
            data = np.asarray(Image.open(cfg["mask"])).copy()
            data[:105, 100:105] = 0  # slot joins the central hole to the outside
            Image.fromarray(data).save(cfg["mask"])
            with self.assertRaises(ValueError):
                optics.build_model(**cfg)

    def test_python_and_two_masks_are_portable_without_repository(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("optics_simulation.py", "r85_pupil_transmission.tif",
                         "r87_pupil_transmission.tif"):
                shutil.copy2(optics.HERE/name, Path(folder)/name)
            result = subprocess.run([sys.executable, str(Path(folder)/"optics_simulation.py")],
                                    cwd=folder, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("r85: SIMULATED", result.stdout)
            self.assertIn("r87: SIMULATED", result.stdout)


if __name__ == "__main__":
    unittest.main()
