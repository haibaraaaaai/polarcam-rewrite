"""Physical checks for the guide's standalone pupil-integration script."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from polarcam.optics import annular_coefficients

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("guide_recovery", ROOT/"codex/parked/orientation_recovery/recover_orientation.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


class OrientationScriptTests(unittest.TestCase):
    def cfg(self, **changes):
        return dict(script.SETTINGS, **changes)

    def make_mask(self, folder, **changes):
        yy, xx = np.indices((161, 161))
        radius = np.hypot(xx-80, yy-80)
        # Displaced elliptical hole, intentionally asymmetric about the optical axis.
        hole = ((xx-76)/17)**2+((yy-85)/22)**2 < 1
        mask = (radius <= 64) & ~hole
        p = Path(folder)/"mask.png"
        Image.fromarray(mask.astype(np.uint8)*255).save(p)
        return self.cfg(pupil="image", mask_file=str(p), mask_centre_xy=[80, 80],
                        mask_outer_radius_px=64, mask_rotation_deg=0, **changes)

    def test_circle_matches_independent_radial_coefficients(self):
        for ns in (1.33, 1.398, 1.47):
            for inner in (.38, .39):
                cfg = self.cfg(n_sample=ns, na_inner=inner)
                q, abc = script.build_model(cfg)
                expected = annular_coefficients(1.3, inner, ns, cfg["n_oil"])
                np.testing.assert_allclose(abc, expected, atol=2e-14, rtol=2e-12)
                for theta, phi in ((.3, .7), (1.2, 2.1), (np.pi/2, .2)):
                    a, b, c = expected
                    predicted = a+b*np.sin(theta)**2+c*np.sin(theta)**2*np.cos(2*(np.deg2rad(script.ORDER)-phi))
                    np.testing.assert_allclose(script.predict(q, theta, phi), predicted, atol=2e-14)

    def test_equal_indices_match_closed_form_fourkas(self):
        def filled(na, n):
            v = np.sqrt(1-(na/n)**2)
            return np.array([1/6-v/4+v**3/12, v/8-v**3/8,
                             7/48-v/16-v*v/16-v**3/48])
        _, abc = script.build_model(self.cfg(n_sample=1.5, n_oil=1.5))
        np.testing.assert_allclose(abc, filled(1.3, 1.5)-filled(.39, 1.5), atol=2e-14)

    def test_mask_rotation_and_polarity(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = self.make_mask(folder)
            q, _ = script.build_model(cfg)
            rotated, _ = script.build_model(dict(cfg, mask_rotation_deg=90))
            values = script.predict(q, .7, 1.2)
            np.testing.assert_allclose(script.predict(rotated, .7, 1.2+np.pi/2),
                                       values[[1, 0, 3, 2]], atol=2e-13)
            im = np.asarray(Image.open(cfg["mask_file"]))
            Image.fromarray(255-im).save(cfg["mask_file"])
            inverted, _ = script.build_model(dict(cfg, mask_white="block"))
            np.testing.assert_allclose(q, inverted, atol=2e-14)

    def test_full_mask_inverse_recovers_known_axis_among_alternatives(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = self.make_mask(folder)
            q, _ = script.build_model(cfg)
            fitter = script.MaskFitter(q, np.eye(4), cfg)
            for theta, phi in ((25, 12), (48, 225), (78, 313)):
                th, ph = np.deg2rad([theta, phi])
                truth = script.unit_axis(th, ph)
                fits = fitter.solve(2400*script.predict(q, th, ph))
                distances = [script.axis_distance(truth, script.unit_axis(
                    *np.deg2rad([f["theta_deg"], f["phi_deg"]]))) for f in fits]
                self.assertLess(min(distances), .02)
                self.assertLess(fits[0]["relative_residual"], 1e-8)
                self.assertGreaterEqual(len(fits), 2)  # do not hide the tilt ambiguity

    def test_apd_matrix_order_and_covariance(self):
        cfg = self.cfg(detector="apd_r85", inverse_gains=[1, .7, 1.2, .9])
        q, abc = script.build_model(cfg)
        transform, _ = script.correction_matrix(cfg)
        ideal = 2000*script.predict(q, np.deg2rad([30, 60]), np.deg2rad([25, 120]))
        measured = ideal @ np.linalg.inv(transform).T
        rows, _, corrected = script.recover(measured, q, abc, transform, cfg)
        np.testing.assert_allclose(corrected, ideal, atol=1e-11)
        np.testing.assert_allclose([r["theta_deg"] for r in rows], [30, 60], atol=1e-8)
        white = script.whitening(cfg, transform)
        np.testing.assert_allclose(white @ transform @ transform.T @ white.T, np.eye(4), atol=1e-12)
        m, _ = script.correction_matrix(self.cfg(detector="apd_r87"))
        np.testing.assert_allclose(m @ np.ones(4), [.82236842, .84459459, .81408235, .79685323], atol=1e-8)

    def test_camera_roi_tracks_odd_saved_origin_and_parity(self):
        pattern = np.array([[90, 45], [135, 0]])
        height, width = 10, 12
        yy, xx = np.indices((height, width))
        full_x, full_y = xx+3, yy+5
        labels = pattern[full_y % 2, full_x % 2]
        frame = np.zeros((height, width))
        for angle, value in zip(script.ORDER, [10, 20, 30, 40]):
            frame[labels == angle] = value
        result = script.camera_channels(np.stack([frame, frame*2]), [1, 1, 6, 4], [3, 5], pattern)
        np.testing.assert_array_equal(result, [[60, 120, 180, 240], [120, 240, 360, 480]])
        with self.assertRaises(ValueError):
            script.camera_channels(frame[None], [0, 0, 5, 4], [3, 5], pattern)

    def test_invalid_and_saturated_rows_are_retained_without_angles(self):
        cfg = self.cfg()
        q, abc = script.build_model(cfg)
        data = np.array([[1, 0, .5, .5], [0, 0, 0, 0], [1, np.nan, 1, 1],
                         [-1, 2, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
        flags = np.array([0, 0, 0, 0, 1, 0], bool)
        rows, _, _ = script.recover(data, q, abc, np.eye(4), cfg, saturated=flags,
                                    saturation_checked=True)
        self.assertEqual([r["status"] for r in rows],
                         ["above_circular_r_limit", "nonpositive_pair_sum", "nonfinite",
                          "negative_intensity", "saturated", "recovered"])
        self.assertTrue(all(np.isnan(r["theta_deg"]) for r in rows[:5]))
        self.assertTrue(np.isnan(rows[5]["phi_deg"]))

    def test_csv_and_npy_input_order_and_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"channels.csv"
            p.write_text("time_s,I135,I45,I90,I0,saturated\n0,4,3,2,1,0\n.1,8,6,4,2,1\n")
            values, time, flags, indices, checked = script.read_input(self.cfg(input_file=str(p)))
            np.testing.assert_array_equal(values, [[1, 2, 3, 4], [2, 4, 6, 8]])
            self.assertTrue(checked)
            self.assertTrue(flags[1])
            p = Path(folder)/"channels.npy"
            np.save(p, values[:, [1, 2, 3, 0]])
            new, _, _, indices, checked = script.read_input(self.cfg(
                input_file=str(p), npy_channel_order=[90, 45, 135, 0], sample_slice=[1, None, 1]))
            np.testing.assert_array_equal(new, values[1:])
            self.assertFalse(checked)
            np.testing.assert_array_equal(indices, [1])

    def test_bad_geometry_and_camera_apd_mix_are_rejected(self):
        with self.assertRaises(ValueError):
            script.build_model(self.cfg(n_sample=1.0))
        with self.assertRaises(ValueError):
            script.correction_matrix(self.cfg(inverse_gains=[1, 2, 1, 1]))
        with tempfile.TemporaryDirectory() as folder:
            cfg = self.make_mask(folder)
            with self.assertRaises(ValueError):
                script.read_mask(dict(cfg, mask_rotation_deg=None))
            with self.assertRaises(ValueError):
                script.read_mask(dict(cfg, mask_outer_radius_px=200))
            Image.fromarray(np.full((161, 161), 127, np.uint8)).save(cfg["mask_file"])
            with self.assertRaises(ValueError):
                script.read_mask(cfg)

    def test_tdms_mapping_and_timestamps_are_explicit(self):
        from nptdms import TdmsWriter, ChannelObject
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"recording.tdms"
            names = ["Dev1/ai3", "Dev1/ai0", "Dev1/ai1", "Dev1/ai2"]
            with TdmsWriter(p) as writer:
                writer.write_segment([
                    ChannelObject("data", name, np.arange(4)+10*j,
                                  properties={"wf_increment":.002, "wf_start_offset":0.0})
                    for j,name in enumerate(names)])
            cfg = self.cfg(detector="apd_r85", input_kind="tdms", input_file=str(p),
                           tdms_group="data", tdms_channels=names)
            data, time, _, _, _ = script.read_input(cfg)
            np.testing.assert_array_equal(data[0], [0, 10, 20, 30])
            np.testing.assert_allclose(time, np.arange(4)*.002)
            with self.assertRaises(ValueError):
                script.read_input(dict(cfg, tdms_channels=None))

    def test_r87_uses_its_own_default_inner_na(self):
        cfg = self.cfg(detector="apd_r87")
        _, abc = script.build_model(cfg)
        expected = annular_coefficients(1.3, .38, cfg["n_sample"], cfg["n_oil"])
        np.testing.assert_allclose(abc, expected, atol=2e-14)

    def test_end_to_end_demo_saves_reproducible_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = self.cfg(output_dir=str(Path(folder)/"run"))
            out, rows, _ = script.run(cfg, demo=True)
            metadata = json.loads((out/"settings_and_model.json").read_text())
            self.assertTrue(metadata["simulated_input"])
            self.assertEqual(metadata["processed_samples"], 12)
            self.assertTrue(all(r["status"] == "recovered" for r in rows))
            for name in ("angles.csv", "alternative_solutions.csv", "diagnostics.png", "model_and_channels.npz"):
                self.assertTrue((out/name).is_file())


if __name__ == "__main__":
    unittest.main()
