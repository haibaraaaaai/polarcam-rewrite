from collections import deque
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import textwrap
import threading
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import Mock, patch

import numpy as np
from polarcam import cli
from polarcam.live import intensity_spots
from polarcam.live.acquisition_helpers import save_raw_peak, brightness_source
from polarcam.live.background_profiles import read_background_profile, save_active_background
from polarcam.live.intensity_tuning import IntensityDiagnostic, IntensityTuner, compare_modulation, display_envelope, modulation_stats


LIVE_DIR = Path(__file__).resolve().parents[1] / "src" / "polarcam" / "live"
with patch.object(sys, "path", [str(LIVE_DIR), *sys.path]):
    from polarcam.live import angle_distribution_analysis, fetch_frames, recording_io
    from polarcam.live import Spinners_gui_live as live_gui
    from backend.ids_backend import IDSCamera, _StreamWorker


class CameraEventDispatchTests(unittest.TestCase):
    def test_dispatch_delivers_only_queued_calls_and_deferred_deletes(self):
        from PySide6.QtCore import QCoreApplication, QEvent

        with patch.object(QCoreApplication, "sendPostedEvents") as send:
            with patch.object(QCoreApplication, "processEvents", side_effect=AssertionError("Native event pump used")):
                live_gui._dispatch_camera_events()
        self.assertEqual(send.call_count, 2)
        self.assertEqual(send.call_args_list[0].args, (None, QEvent.Type.MetaCall))
        self.assertEqual(send.call_args_list[1].args, (None, QEvent.Type.DeferredDelete))

    def test_tk_and_real_qt_worker_delivery_in_isolated_process(self):
        if sys.platform != "win32" and not os.environ.get("DISPLAY"):
            self.skipTest("Tk display unavailable")
        script = textwrap.dedent('''
            import sys
            import threading
            import tkinter as tk
            from pathlib import Path
            import numpy as np
            from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt, QCoreApplication, QEvent
            from PySide6.QtWidgets import QApplication
            sys.path.insert(0, sys.argv[1])
            from Spinners_gui_live import _dispatch_camera_events
            from backend.ids_backend import IDSCamera

            root = tk.Tk()
            root.withdraw()
            application = QApplication.instance() or QApplication([])
            main_thread = threading.get_ident()
            camera = IDSCamera()
            delivered = []
            heartbeat = []
            deleted = []
            failures = []
            root.report_callback_exception = lambda *error: failures.append(error)
            status = tk.StringVar(root)

            class Producer(QObject):
                frame = Signal(object, float)
                finished = Signal()

                @Slot()
                def run(self):
                    for index in range(1000):
                        self.frame.emit(np.full((14, 256), index, dtype=np.uint16), index / 1000)
                    self.finished.emit()

            def receive(frame, stamp):
                assert threading.get_ident() == main_thread
                assert frame[0, 0] == len(delivered)
                assert stamp == len(delivered) / 1000
                delivered.append(stamp)
                status.set(str(len(delivered)))

            class UnrelatedEvent(QObject):
                seen = False

                def event(self, event):
                    if event.type() == QEvent.Type.User:
                        self.seen = True
                        return True
                    return super().event(event)

            sink = UnrelatedEvent()
            QCoreApplication.postEvent(sink, QEvent(QEvent.Type.User))
            disposable = QObject()
            disposable.destroyed.connect(lambda: deleted.append(True))
            disposable.deleteLater()
            camera.frame_timed.connect(receive)
            producer = Producer()
            thread = QThread()
            producer.moveToThread(thread)
            producer.frame.connect(camera._publish_frame, Qt.ConnectionType.QueuedConnection)
            producer.finished.connect(producer.deleteLater)
            producer.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
            thread.started.connect(producer.run)

            def pump():
                _dispatch_camera_events()
                heartbeat.append(True)
                if len(delivered) == 1000 and len(heartbeat) >= 3:
                    root.quit()
                else:
                    root.after(1, pump)

            thread.start()
            root.after(0, pump)
            root.after(5000, root.quit)
            try:
                root.mainloop()
                assert len(delivered) == 1000, len(delivered)
                assert status.get() == "1000"
                assert deleted and not sink.seen
                assert not failures, failures
                print("Delivered 1000 queued camera frames under Tk; deferred cleanup passed", flush=True)
            finally:
                thread.quit()
                assert thread.wait(5000)
                root.destroy()
        ''')
        result = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-c", script, str(LIVE_DIR)],
            capture_output=True, text=True, env=cli._tk_environment(), timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Delivered 1000", result.stdout)


class GuiStartupTests(unittest.TestCase):
    def test_window_builds_and_closes_without_camera_access(self):
        self.enterContext(patch.dict(os.environ, cli._tk_environment()))
        try:
            root = live_gui.tk.Tk()
        except live_gui.tk.TclError as exc:
            if sys.platform != "win32" and ("no display name" in str(exc) or "couldn't connect to display" in str(exc)):
                self.skipTest(f"Tk display unavailable: {exc}")
            raise
        root.withdraw()
        callback_errors = []
        root.report_callback_exception = lambda *error: callback_errors.append(error)
        try:
            with tempfile.TemporaryDirectory() as directory:
                with contextlib.chdir(directory):
                    with patch.object(fetch_frames.Controller, "open", side_effect=AssertionError("Startup opened the camera")):
                        with patch.object(live_gui.messagebox, "showerror", side_effect=AssertionError("Unexpected startup error dialog")):
                            player = live_gui.BasicVideoPlayer(root)
                            root.update_idletasks()
                            root.update()
                            self.assertEqual(len(player._notebook.tabs()), 3)
                            self.assertFalse(hasattr(player, "_stationary_tab"))
                            self.assertFalse(player._live_running)
                            self.assertFalse(player._spotrec_running)
                            self.assertIsNone(player._live_controller)
                            self.assertEqual(float(player._live_gain_var.get()), 20.0)
                            for variable in (
                                player._live_exp_ms_var,
                                player._live_capture_exp_ms_var,
                                player._fetch_exp_ms_var,
                                player._spotrec_exp_ms_var,
                            ):
                                self.assertEqual(float(variable.get()), 1.2)
                            for variable in (
                                player._live_background_subtract_var,
                                player._live_capture_background_subtract_var,
                                player._fetch_background_subtract_var,
                                player._spotrec_background_subtract_var,
                            ):
                                self.assertFalse(variable.get())
                            self.assertFalse(player._live_background_subtract_enabled)
                            self.assertTrue(player._session_dir().is_dir())
                            self.assertTrue(player._live_mag_enabled_var.get())
                            self.assertEqual(callback_errors, [])
                            player.on_close()
                            self.assertIsNone(player._ui_pump_after_id)
        finally:
            try:
                root.destroy()
            except live_gui.tk.TclError:
                pass


class IntensitySpotTests(unittest.TestCase):
    def test_gui_direct_theta_matches_shared_model_and_records_provenance(self):
        player = live_gui.BasicVideoPlayer.__new__(live_gui.BasicVideoPlayer)
        player._theta_recon_lut_cache = {}
        player._intensity_medium_var = SimpleNamespace(get=lambda: "water")
        self.assertAlmostEqual(np.degrees(player._theta_from_cutout_model(.39473051184, "water")),
                               39.15066994496402, places=10)
        self.assertIsNotNone(player._theta_from_cutout_model(.85, "water"))
        self.assertIsNone(player._theta_from_cutout_model(.98, "water"))
        metadata = player._theta_models_from_r(.4)
        self.assertEqual(metadata["theta_optical_models"]["water"]["model_version"], "annular-fresnel-bfp-v1")
        player._intensity_medium_var = SimpleNamespace(get=lambda: "glycerol50")
        self.assertEqual(player._theta_models_from_r(.4)["theta_active_key"], "glycerol50")

    def theta_lut(self):
        theta = np.linspace(0, np.pi / 2, 1001)
        return {"r": np.sin(theta)**2, "theta_rad": theta, "r_max": 1.0}

    def test_native_channel_means_use_sensor_and_crop_parity(self):
        sensor = np.tile(np.array([[100, 700], [300, 900]], dtype=np.uint16), (10, 10))
        for phase_x in (0, 1):
            for phase_y in (0, 1):
                frame = sensor[phase_y:phase_y+16, phase_x:phase_x+16]
                for left, top in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    result = intensity_spots.channel_means(frame, [(left, left+8, top, top+8)], (phase_x, phase_y))
                    np.testing.assert_array_equal(result[0], [900, 100, 700, 300])

    def test_cartesian_average_handles_azimuth_boundary(self):
        phi = np.radians([179.0, 1.0])
        xy = .5 * np.column_stack((np.cos(2*phi), np.sin(2*phi)))
        channels = np.column_stack((100*(1+xy[:, 0]), 100*(1-xy[:, 0]), 100*(1+xy[:, 1]), 100*(1-xy[:, 1])))
        result = intensity_spots.average_directions(channels[:, None, :], self.theta_lut())
        direction = result["directions"][0, 0]
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0)
        self.assertLess(abs(direction[1]), .001)
        self.assertGreater(abs(direction[0]), .7)
        self.assertGreater(result["resultant_length"][0, 0], .99)

    def test_averaging_orders_are_distinct(self):
        channels = np.array([[[180, 20, 100, 100]], [[20, 20, 20, 20]]], dtype=float)
        results = [intensity_spots.average_directions(channels, self.theta_lut(), method)["directions"]
                   for method in intensity_spots.AVERAGING_METHODS]
        for first, second in zip(results, results[1:]):
            self.assertFalse(np.allclose(first, second))

    def test_invalid_samples_are_not_projected_to_the_pole(self):
        channels = np.array([[[0, 0, 0, 0]], [[10, 0, 10, 0]]], dtype=float)
        result = intensity_spots.average_directions(channels, self.theta_lut())
        self.assertTrue(np.isnan(result["directions"]).all())
        self.assertEqual(result["valid_counts"][0, 0], 0)

    def test_windows_and_density_are_normalized(self):
        channels = np.tile([150, 50, 100, 100], (5, 2, 1))
        result = intensity_spots.average_directions(channels, self.theta_lut(), window_frames=2)
        np.testing.assert_array_equal(result["window_stop"], [2, 4, 5])
        np.testing.assert_array_equal(result["valid_counts"][:, 0], [2, 2, 1])
        density, x_edges, y_edges = intensity_spots.projected_density(result["projected"])
        self.assertAlmostEqual(float(np.sum(density*np.diff(x_edges)[:, None]*np.diff(y_edges)[None, :])), 1.0)

    def test_theta_histogram_counts_each_rod_window_and_integrates_to_one(self):
        angles = np.radians([0, 40, 90])
        vectors = np.column_stack((np.sin(angles), np.zeros(3), np.cos(angles)))
        vectors = np.concatenate((vectors, [[np.nan]*3], [[0, 0, 0]]))[None]
        result = intensity_spots.theta_distribution(vectors)
        np.testing.assert_allclose(result["theta_deg"][0, :3], [0, 40, 90], atol=1e-10)
        self.assertTrue(np.isnan(result["theta_deg"][0, 3:]).all())
        self.assertEqual(result["theta_counts"].sum(), 3)
        self.assertEqual(result["theta_counts"][-1], 1)
        self.assertAlmostEqual(float(np.sum(result["theta_density_per_sr"]*result["theta_solid_angle_sr"])), 1.)
        empty = intensity_spots.theta_distribution(np.full((1, 2, 3), np.nan))
        self.assertEqual(empty["theta_counts"].sum(), 0)
        self.assertTrue(np.isfinite(empty["theta_density_per_sr"]).all())
        repeated = intensity_spots.theta_distribution(np.repeat(vectors, 2, axis=0))
        self.assertEqual(repeated["theta_counts"].sum(), 6)

    def test_detection_map_preserves_native_counts_and_ignores_polarization_split(self):
        first = np.tile(np.array([[100, 700], [300, 900]], dtype=np.uint16), (8, 8))
        second = np.full_like(first, 500)
        np.testing.assert_array_equal(live_gui.detect_spinners.intensity_detection_map(first), second)

    def test_stationary_bright_spot_is_detected(self):
        rows, columns = np.indices((64, 64))
        frame = 100 + 2000 * np.exp(-((rows - 32) ** 2 + (columns - 32) ** 2) / 18)
        detection_map = live_gui.detect_spinners.intensity_detection_map(frame)
        centers = live_gui.detect_spinners.find_spot_centers_dog(
            detection_map, sigma_small=1.0, sigma_large=3.0, k_std=1.0,
            min_area=3, max_area=None,
        )
        self.assertTrue(any(np.hypot(center[0] - 32, center[1] - 32) < 2 for center in centers))

    def test_detection_map_rejects_invalid_frames(self):
        for frame in (np.zeros((3, 4)), np.zeros((2, 2, 2)), np.full((4, 4), np.nan)):
            with self.assertRaises(ValueError):
                live_gui.detect_spinners.intensity_detection_map(frame)


class IntensityDiagnosticTests(unittest.TestCase):
    def test_raw_channels_timing_and_clipping_are_preserved(self):
        sensor = np.tile(np.array([[10, 70], [30, 90]], dtype=np.uint16), (5, 5))
        for phase_x in (0, 1):
            for phase_y in (0, 1):
                with self.subTest(phase_x=phase_x, phase_y=phase_y):
                    diagnostic = IntensityDiagnostic()
                    diagnostic.begin(100.0, 60.0, {})
                    raw = sensor[phase_y:phase_y + 8, phase_x:phase_x + 8]
                    diagnostic.add(raw, 40.0, 101.0, 101.7, 22, (phase_x, phase_y))
                    row = dict(zip(diagnostic.COLUMNS, diagnostic.data[0]))
                    self.assertEqual(row["raw_mean_dn"], 50.0)
                    self.assertEqual(row["analysed_mean_dn"], 40.0)
                    self.assertEqual([row[key] for key in diagnostic.COLUMNS[5:9]], [90, 10, 70, 30])
                    self.assertAlmostEqual(row["processed_s"] - row["received_s"], 0.7)
                    raw = np.zeros((8, 8), dtype=np.uint16)
                    raw[0, 0] = 4095
                    diagnostic.add(raw, 0.0, 102.0, 102.0, 23, (0, 0))
                    self.assertEqual(diagnostic.count, 2)
                    self.assertEqual(diagnostic.data[1, -1], 1 / 64)
                    self.assertEqual(diagnostic.data[1, -2], 63 / 64)

    def test_capture_bounds_markers_and_export_without_reference(self):
        diagnostic = IntensityDiagnostic()
        diagnostic.begin(100.0, 60.0, {"fps": None})
        raw = np.full((4, 4), 1025, dtype=np.uint16)
        for index, timestamp in enumerate((99.0, 100.0, 159.99, 160.0)):
            diagnostic.add(raw, 1025.0, timestamp, 160.1, index, (0, 0))
        self.assertEqual(diagnostic.count, 2)
        self.assertEqual(diagnostic.metadata["pre_start_frames_excluded"], 1)
        diagnostic.mark(130.0, "Knobs unchanged", {"note": "4 Vpp dial estimate"})
        diagnostic.finish(160.2, "duration")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diagnostic.npz"
            diagnostic.save(path)
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["samples"], diagnostic.data[:2])
                metadata = json.loads(str(saved["metadata_json"]))
                self.assertEqual(metadata["events"][0]["label"], "Knobs unchanged")
                self.assertEqual(metadata["sample_count"], 2)
                self.assertEqual(metadata["stop_reason"], "duration")

    def test_sample_limit_stops_instead_of_dropping_silently(self):
        diagnostic = IntensityDiagnostic()
        diagnostic.MAX_SAMPLES = 2
        diagnostic.begin(0.0, 10.0, {})
        for index in range(3):
            diagnostic.add(np.ones((2, 2)), 1.0, float(index), float(index), index, (0, 0))
        self.assertFalse(diagnostic.active)
        self.assertEqual(diagnostic.count, 2)
        self.assertEqual(diagnostic.metadata["stop_reason"], "sample_limit")

    def test_invalid_duration_does_not_begin_recording(self):
        diagnostic = IntensityDiagnostic()
        for duration in (0.0, 5.0, 121.0, float("nan")):
            with self.assertRaises(ValueError):
                diagnostic.begin(0.0, duration, {})
        self.assertFalse(diagnostic.active)


class IntensityMetricTests(unittest.TestCase):
    def make_trial(self, tuner, kind, amplitude, now, *, age=0.01, clipped=False):
        tuner.begin(kind, kind, {"fps": 100.0, "exposure_us": 1200.0}, now, duration=2.0)
        for index in range(200):
            received = now + 0.5 + index / 100.0
            value = 1000.0 + amplitude * np.sin(2.0 * np.pi * index / 50.0)
            tuner.add(value, received, received + age, clipped=clipped)
        return tuner.update(now + 2.5)

    def test_trial_comparison_is_live_but_target_requires_complete_capture(self):
        tuner = IntensityTuner()
        self.make_trial(tuner, "reference", 100.0, 0.0)
        tuner.begin("test", "4 Vpp", {"fps": 100.0, "exposure_us": 1200.0}, 3.0, duration=2.0)
        for index in range(200):
            received = 3.5 + index / 100.0
            tuner.add(1000.0 + 8.0 * np.sin(2.0 * np.pi * index / 50.0), received, received)
        partial = tuner.update(4.5)
        self.assertAlmostEqual(partial["comparison"]["reduction"], 12.5)
        self.assertFalse(partial["comparison"]["target_reached"])
        complete = tuner.update(5.5)
        self.assertTrue(complete["comparison"]["target_reached"])
        self.assertEqual(len(tuner.trials), 2)
        self.assertEqual(len(complete["intensity_dn"]), 200)

    def test_old_frames_and_settling_samples_do_not_enter_trial(self):
        tuner = IntensityTuner()
        tuner.begin("reference", "ref", {"fps": 100.0}, 10.0, duration=2.0)
        for stamp in (9.0, 10.0, 10.49, 12.5):
            tuner.add(1000.0, stamp, 12.6)
        self.assertEqual(tuner.active["intensity_dn"], [])
        result = tuner.update(12.6)
        self.assertIn("Incomplete capture", result["warnings"])
        self.assertIsNone(tuner.reference)

    def test_backlog_or_saturation_cannot_qualify_a_trial(self):
        for options in ({"age": 1.0}, {"clipped": True}):
            with self.subTest(options=options):
                tuner = IntensityTuner()
                self.make_trial(tuner, "reference", 100.0, 0.0)
                result = self.make_trial(tuner, "test", 5.0, 3.0, **options)
                self.assertFalse(result["comparison"]["target_reached"])
                self.assertTrue(result["warnings"])

    def test_changed_exposure_requires_new_reference(self):
        tuner = IntensityTuner()
        self.make_trial(tuner, "reference", 100.0, 0.0)
        with self.assertRaisesRegex(ValueError, "Settings"):
            tuner.begin("test", "trial", {"fps": 100.0, "exposure_us": 600.0}, 3.0, duration=2.0)
        tuner.reset()
        self.assertIsNone(tuner.reference)
        self.assertEqual(len(tuner.trials), 1)

    def test_known_amplitude_reduction_and_target(self):
        phase = np.linspace(0.0, 8.0 * np.pi, 2000)
        reference = modulation_stats(1000.0 + 100.0 * np.sin(phase))
        current = modulation_stats(1000.0 + 8.0 * np.sin(phase))
        result = compare_modulation(reference, current)
        self.assertAlmostEqual(result["reduction"], 12.5)
        self.assertAlmostEqual(result["relative_reduction"], 12.5)
        self.assertTrue(result["target_reached"])
        smaller = modulation_stats(1000.0 + 20.0 * np.sin(phase))
        self.assertFalse(compare_modulation(reference, smaller)["target_reached"])

    def test_dimming_is_not_suppression(self):
        values = np.linspace(900.0, 1100.0, 1000)
        result = compare_modulation(modulation_stats(values), modulation_stats(values / 20.0))
        self.assertAlmostEqual(result["reduction"], 20.0)
        self.assertAlmostEqual(result["relative_reduction"], 1.0)
        self.assertFalse(result["target_reached"])
        self.assertTrue(result["warnings"])

    def test_flat_or_clipped_data_cannot_reach_target(self):
        reference = modulation_stats(np.linspace(500.0, 1500.0, 1000))
        for current in (
            modulation_stats(np.full(1000, 1000.0)),
            modulation_stats(np.linspace(995.0, 1005.0, 1000), clipped=True),
        ):
            result = compare_modulation(reference, current)
            self.assertFalse(result["target_reached"])
            self.assertTrue(result["warnings"])

    def test_invalid_samples_are_not_silently_removed(self):
        for values in (np.arange(10.0), np.full(100, np.nan), np.ones((10, 10))):
            with self.assertRaises(ValueError):
                modulation_stats(values)

    def test_display_envelope_keeps_peaks_without_changing_measurements(self):
        times = np.arange(20000) / 2000.0
        values = np.full(20000, 1000.0)
        values[123] = 1500.0
        values[3456] = 500.0
        original = values.copy()
        plotted_times, plotted = display_envelope(times, values)
        self.assertLessEqual(len(plotted), 1200)
        self.assertEqual(plotted.min(), 500.0)
        self.assertEqual(plotted.max(), 1500.0)
        self.assertTrue(np.all(np.diff(plotted_times) >= 0.0))
        np.testing.assert_array_equal(values, original)


class ChannelConventionTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.tile(np.array([[10, 70], [30, 90]], dtype=np.uint16), (4, 4))
        self.expected = (0.8, 0.4, 0.5 * np.arctan2(0.4, 0.8))
        self.player = live_gui.BasicVideoPlayer.__new__(live_gui.BasicVideoPlayer)
        self.angle_app = angle_distribution_analysis.AngleDistributionApp.__new__(
            angle_distribution_analysis.AngleDistributionApp
        )

    def test_direct_phi_preserves_all_four_anisotropy_quadrants(self):
        model = live_gui.BasicVideoPlayer.THETA_RECON_MODELS['water']
        for degrees in (15, 60, 105, 150):
            with self.subTest(phi_degrees=degrees):
                phi = np.radians(degrees)
                x, y = 0.3 * np.array([np.cos(2*phi), np.sin(2*phi)])
                channel = lambda value: np.full((2, 2), value, dtype=float)
                actual = self.player._xy_phi_stats_from_channel_windows(
                    a0=channel(100*(1+x)), a90=channel(100*(1-x)),
                    a45=channel(100*(1+y)), a135=channel(100*(1-y)))
                self.assertAlmostEqual(actual[2], 0.5*np.arctan2(y, x), places=6)
                vector = intensity_spots.unit_vectors(np.array([[x, y]]), model)[0]
                self.assertAlmostEqual(np.arctan2(vector[1], vector[0]), phi, places=6)

    def test_brownian_msd_has_no_false_jump_at_azimuth_wrap(self):
        continuous = np.radians(np.linspace(80, 100, 80))
        wrapped = (continuous + np.pi/2) % np.pi - np.pi/2
        result = self.player._spotrec_brownian_metrics(wrapped.tolist(), 100.0)
        self.assertIsNotNone(result)
        lag_frames = np.rint(result['tau'] * 100.0)
        expected_msd = (lag_frames * (continuous[1]-continuous[0]))**2
        np.testing.assert_allclose(result['msd'], expected_msd, rtol=1e-10, atol=1e-14)

    def test_cross_spectrum_fallback_preserves_scipy_handedness_sign(self):
        t = np.arange(4096)/1024
        x, y = np.cos(2*np.pi*64*t), np.sin(2*np.pi*64*t)
        freq, cross = live_gui._csd_fallback(x, y, 1024, 256, 128)
        self.assertLess(cross.imag[freq == 64][0], 0)
        self.assertGreater(cross.imag[freq == -64][0], 0)

    def test_angle_bounds_agree_with_sensor_and_live(self):
        result = self.angle_app._xy_phi_from_gray_bounds(self.frame, (0, 4, 0, 4))
        np.testing.assert_allclose(result, self.expected, atol=1e-6)
        live_result = self.player._xy_phi_stats_from_raw_window(self.frame)
        np.testing.assert_allclose(result, live_result[:3], atol=1e-6)

    def test_angle_append_uses_sensor_convention(self):
        self.angle_app._spot_bounds_int_all = [(0, 4, 0, 4)]
        self.angle_app._spot_xy_series_all = [[]]
        self.angle_app._spot_phi_series_all = [[]]
        self.angle_app._append_xy_from_frame(self.frame)
        result = (*self.angle_app._spot_xy_series_all[0][0], self.angle_app._spot_phi_series_all[0][0])
        np.testing.assert_allclose(result, self.expected, atol=1e-6)

    def test_auto_capture_uses_sensor_convention_for_all_roi_parities(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            path = out_dir / "capture.npy"
            self.player._spotrec_save_dir = Mock(return_value=out_dir)
            sensor = np.tile(np.array([[10, 70], [30, 90]], dtype=np.uint16), (5, 5))
            for offset_y in (0, 1):
                for offset_x in (0, 1):
                    with self.subTest(offset_x=offset_x, offset_y=offset_y):
                        frame = sensor[offset_y:offset_y + 8, offset_x:offset_x + 8]
                        marker = np.zeros_like(frame)
                        marker[offset_y, offset_x] = 1
                        np.save(path, np.stack([frame, marker]))
                        process = Mock(returncode=0)
                        process.communicate.return_value = (json.dumps({
                            "path": str(path), "actual_fps": 1600.0,
                            "roi": {"OffsetX": offset_x, "OffsetY": offset_y, "Width": 8, "Height": 8},
                        }), "")
                        with patch.object(live_gui.subprocess, "Popen", return_value=process):
                            xy, phi, fps, count = self.player._capture_auto_spot_series(
                                center=(4.0, 4.0), n_frames=1, roi_raw=8, exp_ms=None
                            )
                        self.assertEqual(count, 1)
                        self.assertEqual(fps, 1600.0)
                        np.testing.assert_allclose((*xy[0], phi[0]), self.expected, atol=1e-6)

    def test_playback_signed_channels_and_energy(self):
        self.player._spot_window_size = 5
        self.player.S_MAP_SMOOTH_K = 3
        with patch.object(live_gui.cv2, "boxFilter", wraps=live_gui.cv2.boxFilter) as smooth:
            with patch.object(live_gui.detect_spinners, "to_u8_preview", wraps=live_gui.detect_spinners.to_u8_preview) as preview:
                self.player._spot_playback_windows(self.frame, 4.0, 4.0)
        self.assertEqual(smooth.call_count, 2)
        np.testing.assert_array_equal(smooth.call_args_list[0].args[0], 80.0)
        np.testing.assert_array_equal(smooth.call_args_list[1].args[0], 40.0)
        np.testing.assert_array_equal(preview.call_args.args[0], 8000.0)


class PreviewBrightnessTests(unittest.TestCase):
    def test_spot_preview_stretches_nonzero_values_without_mutating_input(self):
        frame = np.array([[0, 10, 20], [30, 40, 50]], dtype=np.uint16)
        original = frame.copy()
        preview = live_gui.detect_spinners.to_u8_preview(frame, lo_pct=0.0, hi_pct=99.5)
        np.testing.assert_array_equal(preview, [[0, 0, 64], [128, 192, 255]])
        brighter_preview = live_gui.detect_spinners.to_u8_preview(frame * 4, lo_pct=0.0, hi_pct=99.5)
        np.testing.assert_array_equal(brighter_preview, preview)
        np.testing.assert_array_equal(frame, original)


class SignalStub:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)

    def disconnect(self, callback):
        self.callbacks.remove(callback)

    def emit(self, *payload):
        for callback in list(self.callbacks):
            callback(*payload)


class IntensityLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, cli._tk_environment()))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(directory))
        self.enterContext(patch.object(sys, "path", [str(LIVE_DIR), *sys.path]))
        self.controllers = []
        self.events = []
        self.qt_app = SimpleNamespace(processEvents=lambda: None)
        self.enterContext(patch.object(live_gui, "_dispatch_camera_events", side_effect=lambda: self.qt_app.processEvents()))
        self.enterContext(patch("PySide6.QtWidgets.QApplication", SimpleNamespace(instance=lambda: self.qt_app)))
        self.enterContext(patch(f"{fetch_frames.Controller.__module__}.Controller", side_effect=self.make_controller))
        self.enterContext(patch.object(fetch_frames.Controller, "open", side_effect=AssertionError("Real camera access")))
        self.errors = self.enterContext(patch.object(live_gui.messagebox, "showerror"))
        try:
            self.root = live_gui.tk.Tk()
        except live_gui.tk.TclError as exc:
            if sys.platform != "win32" and ("no display name" in str(exc) or "couldn't connect to display" in str(exc)):
                self.skipTest(f"Tk display unavailable: {exc}")
            raise
        self.root.withdraw()
        self.addCleanup(self.close_gui)
        self.player = live_gui.BasicVideoPlayer(self.root)
        self.root.update()
        self.player._set_live_zoom_center((32.0, 32.0))
        self.player._live_last_frame = np.full((64, 64), 1024, dtype=np.uint16)

    def close_gui(self):
        if hasattr(self, "player"):
            self.player._close_video()
            self.player._stop_live_intensity_analysis()
            self.player._stop_live_feed()
        for timer in self.root.tk.call("after", "info"):
            self.root.after_cancel(timer)
        self.root.destroy()

    def make_controller(self):
        camera = SimpleNamespace(**{name: SignalStub() for name in ("frame", "frame_timed", "roi", "timing", "gains", "error")})
        controller = Mock(cam=camera)
        index = len(self.controllers)
        for method in ("open", "start", "stop", "close"):
            getattr(controller, method).side_effect = lambda action=method: self.events.append((index, action))
        controller.set_roi.side_effect = lambda width, height, offset_x, offset_y: camera.roi.emit(
            {"Width": width, "Height": height, "OffsetX": offset_x, "OffsetY": offset_y}
        )
        controller.set_timing.side_effect = lambda fps, exposure: camera.timing.emit(
            {"resulting_fps": min(float(fps), 800.0), "exposure_us": float(exposure) * 1000.0}
        )
        controller.set_gains.side_effect = lambda analog, digital: camera.gains.emit(
            {"analog": {"val": analog}, "digital": {"val": digital}}
        )
        self.controllers.append(controller)
        return controller

    def start_analyser(self):
        self.player._live_intensity_start_btn.invoke()
        self.assertTrue(self.player._live_intensity_running)
        self.assertFalse(self.player._live_running)
        self.assertTrue(self.player._live_mag_enabled_var.get())
        return self.controllers[-1]

    def test_frequency_readout_uses_hardware_exposure_and_rejects_stale_stream(self):
        controller = self.start_analyser()
        player = self.player
        player._interference_frequency_var.set("830")
        player._live_intensity_last_received_at = live_gui.time.perf_counter()
        controller.cam.timing.emit({"exposure_us": 1205.0, "resulting_fps": 700.0})
        text = player._interference_timing_var.get()
        self.assertIn("Camera exposure: 1205.000 us", text)
        self.assertIn("One-cycle target: 829.875519 Hz", text)
        self.assertIn("Cycles/exposure: 1.000150000", text)
        # A frame-rate change must not move the exposure-based target.
        controller.cam.timing.emit({"exposure_us": 1205.0, "resulting_fps": 730.0})
        self.assertEqual(player._interference_timing_var.get(), text)
        player._live_intensity_last_received_at -= 1
        player._refresh_interference_timing()
        self.assertIn("unverified", player._interference_timing_var.get())
        player._stop_live_intensity_analysis()
        self.assertNotIn("One-cycle target:", player._interference_timing_var.get())

    def load_intensity_stack(self, *, blank_frame=False):
        rows, columns = np.indices((32, 32))
        brightness = 200 + 2000*np.exp(-((rows-16)**2+(columns-16)**2)/4.5)
        frame = np.empty((64, 64), dtype=np.uint16)
        frame[0::2, 0::2] = brightness*.8
        frame[0::2, 1::2] = brightness*1.2
        frame[1::2, 0::2] = brightness*.8
        frame[1::2, 1::2] = brightness*1.2
        stack = np.repeat(frame[None], 5, axis=0)
        if blank_frame:
            stack[2] = 0
        path = Path.cwd() / "intensity_stack.npy"
        np.save(path, stack)
        metadata = {"actual": {"fps": 80, "phase_marker_appended": False},
                    "roi": {"OffsetX": 0, "OffsetY": 0},
                    "background": {"background_subtracted": False},
                    "conditions": {"recording_role": "Sample", "interference_drive": "On"}}
        path.with_suffix(".json").write_text(json.dumps(metadata))
        self.player._detection_mode_var.set("Intensity")
        self.player._dog_k_std = 1.0
        self.player._dog_k_var.set("1")
        self.assertTrue(self.player._load_npy_source(str(path)))
        self.player.decode_thread.join(5)
        self.player.recon_thread.join(5)
        self.assertFalse(self.player.recon_thread.is_alive())
        while not self.player._ui_queue.empty():
            callback, args, kwargs = self.player._ui_queue.get_nowait()
            callback(*args, **kwargs)
        return path, stack

    def test_intensity_stack_replay_keeps_static_rods_and_native_values(self):
        path, stack = self.load_intensity_stack()
        self.assertEqual(len(self.player._spot_centers), 1)
        self.assertTrue(self.player._analysis_finished)
        self.assertTrue(self.player._abs_range_filter_enabled)
        self.assertIn("disabled", self.player._motion_range_checkbox.state())
        self.assertIn("disabled", self.player._ring_score_entry.state())
        self.player._apply_ring_filter(force=True)
        self.assertEqual(len(self.player._spot_centers), 1)
        np.testing.assert_allclose(self.player._intensity_mean_frame, stack.mean(axis=0))
        self.assertGreater(self.player._intensity_channels.max(), 255)
        self.assertEqual(self.player._intensity_channels.shape, (5, 1, 4))
        np.testing.assert_array_equal(np.load(path), stack)
        self.assertEqual(self.controllers, [])
        self.assertEqual(self.player._brightness_frames, 5)
        np.testing.assert_array_equal(self.player._brightness_peak, stack.max(axis=0))
        self.assertIn("Sensor clipping: 0", self.player._brightness_summary_var.get())
        counts = [int(self.player._brightness_table.item(item, "values")[1])
                  for item in self.player._brightness_table.get_children()]
        self.assertEqual(sum(counts), 1)
        self.errors.assert_not_called()

    def test_intensity_distribution_export_keeps_acquisition_metadata(self):
        self.load_intensity_stack()
        self.player._intensity_window_var.set("All")
        result, metadata = self.player._intensity_distribution_data()
        path = Path.cwd() / "orientation.npz"
        with patch.object(live_gui.filedialog, "asksaveasfilename", return_value=str(path)):
            self.player._save_intensity_distribution(result, metadata)
        with np.load(path, allow_pickle=False) as saved:
            self.assertEqual(saved["channels"].shape, (5, 1, 4))
            self.assertEqual(saved["directions"].shape, (1, 1, 3))
            self.assertEqual(saved["theta_deg"].shape, (1, 1))
            self.assertEqual(saved["theta_counts"].sum(), 1)
            exported = json.loads(saved["metadata_json"].item())
            self.assertEqual(exported["source_metadata"][0]["conditions"]["interference_drive"], "On")
            self.assertEqual(exported["averaging"], "3D Cartesian")
            self.assertEqual(exported["origin_source"], "recording_metadata")
        self.assertFalse(path.with_suffix(".npz.tmp").exists())
        self.player._open_intensity_distribution()
        self.root.update_idletasks()
        self.assertIsNotNone(self.player._intensity_distribution_window)
        self.errors.assert_not_called()

    def test_spot_variation_summary_is_descriptive_and_clears_on_close(self):
        self.load_intensity_stack()
        centers = list(self.player._spot_centers)
        xy = list(self.player._spot_xy_series[0])
        summary = live_gui.recording_diagnostics.xy_summary(xy)
        self.assertLess(summary['r_mean'], .35)  # Legacy stationary threshold rejected this.
        for mode in ('Intensity', 'Time variation'):
            self.player._analysis_detection_mode = mode
            self.player._update_spot_view()
            label = self.player._spot_variation_var.get()
            self.assertIn('5/5 finite X/Y samples', label)
            self.assertIn(f"mean r {summary['r_mean']:.3f}", label)
            self.assertIn('r SD 0.000', label)
            self.assertEqual(self.player._spot_centers, centers)
            self.assertEqual(self.player._spot_xy_series[0], xy)
        self.player._close_video()
        self.assertEqual(self.player._spot_variation_var.get(), 'No spot selected.')
        self.errors.assert_not_called()

    def load_moving_stack(self, moving=True):
        from test_moving_spots import movie
        frames, _, pose = movie(moving_sample=moving)
        path = Path.cwd() / 'moving.npy'
        np.save(path, frames)
        path.with_suffix('.json').write_text(json.dumps({
            'actual': {'fps': 50, 'phase_marker_appended': False},
            'background': {'background_subtracted': False},
            'roi': {'OffsetX': 1, 'OffsetY': 3}}))
        self.player._detection_mode_var.set(live_gui.moving_spots.MODE_NAME)
        self.assertTrue(self.player._load_npy_source(str(path)))
        self.player.decode_thread.join(10)
        self.player.recon_thread.join(10)
        self.assertFalse(self.player.recon_thread.is_alive())
        while not self.player._ui_queue.empty():
            callback, args, kwargs = self.player._ui_queue.get_nowait()
            callback(*args, **kwargs)
        return path, frames, pose

    def test_moving_mode_uses_tracked_native_apertures_and_exports_provenance(self):
        path, frames, pose = self.load_moving_stack()
        p = self.player
        moving = p._moving_result
        self.assertTrue(moving['reliable'], moving['message'])
        self.assertTrue(p._analysis_finished)
        self.assertTrue(p._dog_k_entry.instate(['disabled']))
        self.assertTrue(p._add_spot_btn.instate(['disabled']))
        self.assertTrue(p._remove_spot_btn.instate(['disabled']))
        self.assertGreaterEqual(len(p._spot_centers), 16)
        np.testing.assert_array_equal(p._intensity_channels, moving['channels'][:, moving['selected_indices']])
        result, metadata = p._intensity_distribution_data()
        self.assertTrue(metadata['raw_clipping_verified'])
        self.assertEqual(metadata['sensor_origin'], [1, 3])
        self.assertEqual(metadata['moving_settings']['min_frames'], 5)
        self.assertIn('translation', metadata['detector'])
        self.assertEqual(result['directions'].shape[0], len(frames))
        p._open_moving_inspector()
        self.root.update_idletasks()
        self.assertIsNotNone(p._moving_window)
        # Stored moving-stage coordinates must not silently target a live capture.
        self.assertIsNone(p._get_selected_spot_center(tracked=False))
        from polarcam.live.moving_spot_view import save_tracks
        exported = Path.cwd() / 'tracks.npz'
        save_tracks(exported, moving, path, 50)
        with np.load(exported) as saved:
            np.testing.assert_array_equal(saved['pose'], moving['pose'])
            self.assertEqual(json.loads(saved['metadata_json'].item())['settings']['k'], 1)
        output = Path.cwd() / 'orientations.npz'
        with patch.object(live_gui.filedialog, 'asksaveasfilename', return_value=str(output)):
            p._save_intensity_distribution(result, metadata)
        with np.load(output) as saved:
            np.testing.assert_array_equal(saved['channels'], p._intensity_channels)
            np.testing.assert_array_equal(saved['stage_pose'], moving['pose'])
            np.testing.assert_array_equal(saved['reference_frame'], frames[0])
            self.assertNotIn('mean_frame', saved)
        p._close_video()
        self.assertIsNone(p._moving_window)
        self.assertIsNone(p._moving_result)
        self.errors.assert_not_called()

    def test_moving_mode_refuses_unsupported_stage_path_and_resets_on_mode_change(self):
        self.load_moving_stack(moving=False)
        self.assertFalse(self.player._moving_result['reliable'])
        self.assertEqual(len(self.player._spot_centers), 0)
        with self.assertRaisesRegex(ValueError, 'No orientation statistics'):
            self.player._intensity_distribution_data()
        self.player._open_moving_inspector()  # Diagnostics remain accessible after failure.
        self.assertIsNotNone(self.player._moving_window)
        self.player._close_video()
        self.load_intensity_stack()
        self.assertIsNone(self.player._moving_result)
        self.assertFalse(self.player._dog_k_entry.instate(['disabled']))
        self.assertEqual(len(self.player._spot_centers), 1)
        self.errors.assert_not_called()

    def test_distribution_vetoes_any_raw_clipped_pixel_in_the_whole_rod(self):
        self.load_intensity_stack()
        self.player._intensity_window_var.set("1")
        before, _ = self.player._intensity_distribution_data()
        self.assertEqual(before["theta_counts"].sum(), 5)
        left, right, top, bottom = self.player._spot_bounds_int_all[0]
        self.player._brightness_peak[top, left] = 4095
        result, metadata = self.player._intensity_distribution_data()
        self.assertTrue(metadata["raw_clipping_verified"])
        self.assertEqual(metadata["excluded_clipped_spots"], 1)
        self.assertEqual(result["theta_counts"].sum(), 0)
        self.assertTrue(np.isnan(result["projected"]).all())
        self.assertEqual(self.player._intensity_channels.shape, (5, 1, 4))

    def test_distribution_reports_unverified_legacy_background(self):
        self.load_intensity_stack()
        self.player._source_recording_metadata[0]["background"]["background_subtracted"] = True
        result, metadata = self.player._intensity_distribution_data()
        self.assertFalse(metadata["raw_clipping_verified"])
        self.assertEqual(result["theta_counts"].sum(), 5)

    def test_frame_toggle_defaults_to_unaveraged_and_ignores_average_space(self):
        self.load_intensity_stack(blank_frame=True)
        self.assertEqual(self.player._intensity_window_var.get(), "1")
        self.assertIn("disabled", self.player._intensity_average_combo.state())
        expected, metadata = self.player._intensity_distribution_data()
        self.assertEqual(metadata["averaging"], "None (individual frames)")
        self.assertEqual(metadata["frame_mode"], "each")
        self.assertEqual(expected["directions"].shape, (5, 1, 3))
        self.assertTrue(np.isnan(expected["directions"][2]).all())
        xy_before = np.array(self.player._spot_xy_series)
        for method in intensity_spots.AVERAGING_METHODS:
            self.player._intensity_average_var.set(method)
            result, _ = self.player._intensity_distribution_data()
            np.testing.assert_allclose(result["directions"], expected["directions"], equal_nan=True)
        self.player._intensity_window_var.set("All")
        self.assertNotIn("disabled", self.player._intensity_average_combo.state())
        self.assertIn("readonly", self.player._intensity_average_combo.state())
        result, metadata = self.player._intensity_distribution_data()
        self.assertEqual(result["directions"].shape, (1, 1, 3))
        self.assertEqual(metadata["averaging"], "Four intensities")
        self.assertEqual(result["valid_counts"][0, 0], 4)
        self.player._intensity_window_var.set("1")
        self.assertIn("disabled", self.player._intensity_average_combo.state())
        np.testing.assert_allclose(self.player._spot_xy_series, xy_before, equal_nan=True)

    def test_theta_plot_matches_per_frame_distribution_for_both_models(self):
        self.load_intensity_stack(blank_frame=True)
        self.player._intensity_window_var.set("1")
        xy = self.player._spot_xy_series[0]
        for model in ("water", "glycerol50"):
            with self.subTest(model=model):
                self.player._intensity_medium_var.set(model)
                result, _ = self.player._intensity_distribution_data()
                expected = np.degrees(np.arccos(np.clip(result["directions"][:, 0, 2], -1, 1)))
                figure = live_gui.Figure(figsize=(3.3, 2.0), dpi=100)
                with patch.object(live_gui, "Figure", return_value=figure):
                    image = self.player._make_theta_plot_image(xy, 80.0)
                line = figure.axes[0].lines[0]
                np.testing.assert_allclose(line.get_ydata(), expected, equal_nan=True)
                np.testing.assert_allclose(line.get_xdata(), np.arange(5)/80)
                self.assertEqual(image.size, (330, 200))
                self.assertEqual(figure.axes[0].get_ylim(), (0, 90))
                self.assertIn(model if model == "water" else "glycerol", figure.axes[0].get_title())

    def test_theta_plot_preserves_invalid_gaps_and_rejects_above_model_radius(self):
        self.player._intensity_medium_var.set("water")
        figure = live_gui.Figure(figsize=(3.3, 2.0), dpi=100)
        with patch.object(live_gui, "Figure", return_value=figure):
            self.player._make_theta_plot_image([(0, 0), (.4, 0), (np.nan, 0), (.98, 0)], 10)
        theta = figure.axes[0].lines[0].get_ydata()
        self.assertEqual(theta[0], 0)
        self.assertGreater(theta[1], 0)
        self.assertTrue(np.isnan(theta[2:]).all())
        np.testing.assert_allclose(figure.axes[0].lines[0].get_xdata(), [0, .1, .2, .3])

    def test_theta_plot_refreshes_on_model_selection_and_clears_on_close(self):
        self.load_intensity_stack()
        self.assertIsNotNone(self.player._theta_img_ref)
        with patch.object(self.player, "_make_theta_plot_image", wraps=self.player._make_theta_plot_image) as render:
            self.player._intensity_medium_var.set("glycerol50")
            self.player._theta_model_combo.event_generate("<<ComboboxSelected>>")
            self.root.update()
            self.assertTrue(render.called)
        self.assertTrue(self.player._close_video())
        self.assertIsNone(self.player._theta_img_ref)
        self.assertFalse(self.player._theta_img_label.cget("image"))
        self.errors.assert_not_called()

    def test_theta_plot_follows_selected_spot_and_inspection_timing_in_both_modes(self):
        self.load_intensity_stack()
        self.player._spot_centers.append((42.0, 42.0))
        self.player._spot_xy_series.append([(.2, .1)] * 5)
        self.player._spot_phi_series.append([.1] * 5)
        for mode in ("Intensity", "Time variation"):
            with self.subTest(mode=mode):
                self.player._analysis_detection_mode = mode
                self.player._spot_idx = 0
                with patch.object(self.player, "_make_theta_plot_image", wraps=self.player._make_theta_plot_image) as render:
                    self.player._next_spot()
                    render.assert_called_with(self.player._spot_xy_series[1], 80.0)
                    self.player._prev_spot()
                    render.assert_called_with(self.player._spot_xy_series[0], 80.0)
                    key = self.player._spot_center_key(self.player._spot_centers[0])
                    self.player._spot_inspect_overrides[key] = {"xy": [(.3, .1)], "phi": [.1], "fps": 123.0}
                    self.player._update_spot_view()
                    render.assert_called_with([(.3, .1)], 123.0)
                self.player._spot_inspect_overrides.clear()
        self.errors.assert_not_called()

    def test_theta_plot_handles_empty_and_all_invalid_series(self):
        for xy, message in (([], "Waiting for frames"), ([(np.nan, 0), (1, 1)], "No valid theta samples")):
            with self.subTest(xy=xy):
                figure = live_gui.Figure(figsize=(3.3, 2.0), dpi=100)
                with patch.object(live_gui, "Figure", return_value=figure):
                    self.player._make_theta_plot_image(xy, 0)
                axis = figure.axes[0]
                self.assertEqual(axis.get_xlabel(), "Frame index")
                self.assertIn(message, [text.get_text() for text in axis.texts])
                self.assertFalse(np.isfinite(axis.lines[0].get_ydata()).any())

    def test_intensity_mode_can_switch_back_to_time_variation(self):
        self.load_intensity_stack()
        self.player._detection_mode_var.set("Time variation")
        self.player._apply_spot_params()
        self.player.decode_thread.join(5)
        self.player.recon_thread.join(5)
        self.assertFalse(self.player.recon_thread.is_alive())
        while not self.player._ui_queue.empty():
            callback, args, kwargs = self.player._ui_queue.get_nowait()
            callback(*args, **kwargs)
        self.assertEqual(self.player._analysis_detection_mode, "Time variation")
        self.assertNotIn("disabled", self.player._motion_range_checkbox.state())
        self.assertEqual(len(self.player._spot_centers), 0)
        self.errors.assert_not_called()

    def test_cancelled_intensity_worker_does_not_publish_completion(self):
        self.player._analysis_detection_mode = "Intensity"
        self.player.stop_event.set()
        self.player._intensity_recon_worker((8, 8))
        self.assertFalse(self.player._analysis_finished)
        self.assertIsNone(self.player._intensity_channels)

    def test_intensity_decode_error_cancels_partial_analysis(self):
        self.player._analysis_detection_mode = "Intensity"
        self.player.npy_frames = np.zeros((1, 8, 8), dtype=np.uint16)
        self.player.npy_has_frames_dim = True
        self.player.frame_count = 1
        self.player.stop_event.clear()
        with patch.object(self.player, "_analysis_frame", side_effect=ValueError("Invalid frame format")):
            self.player._decode_worker_npy()
        self.assertTrue(self.player.stop_event.is_set())
        self.assertTrue(self.player.decode_done)
        self.root.update()
        self.errors.assert_called_once()
        self.assertFalse(self.player._analysis_finished)

    def test_intensity_origin_falls_back_to_saved_marker_not_display_coordinates(self):
        self.player._source_recording_metadata = []
        self.player._source_phase = {"phase_x": 1, "phase_y": 0}
        self.assertEqual(self.player._recorded_intensity_origin(), ((1, 0), "phase_marker"))

    def test_intensity_blank_frame_remains_invalid_without_crashing_plots(self):
        self.load_intensity_stack(blank_frame=True)
        self.player._intensity_window_var.set("All")
        result, _ = self.player._intensity_distribution_data()
        self.assertEqual(result["valid_counts"][0, 0], 4)
        self.assertTrue(np.isfinite(result["directions"]).all())
        self.errors.assert_not_called()

    def test_shared_capture_settings_labels_and_background_toggle(self):
        self.player._live_exp_ms_var.set("0.8")
        self.player._spotrec_gain_analog_var.set("12")
        self.assertEqual(self.player._fetch_exp_ms_var.get(), "0.8")
        self.assertEqual(self.player._live_capture_exp_ms_var.get(), "0.8")
        self.assertEqual(self.player._live_gain_var.get(), "12")
        self.player._filename_label_var.set("gold wide")
        self.assertEqual(self.player._capture_conditions()["filename_label"], "gold_wide")
        with patch.object(self.player, "_load_background_profile", return_value=np.zeros((8, 8))):
            self.player._live_background_subtract_var.set(True)
            self.player._on_live_background_toggle()
        for variable in (self.player._fetch_background_subtract_var,
                         self.player._spotrec_background_subtract_var):
            self.assertTrue(variable.get())
        self.player._spotrec_background_subtract_var.set(False)
        self.assertFalse(self.player._fetch_background_subtract_var.get())
        self.assertTrue(self.player._live_background_subtract_var.get())
        self.assertFalse((self.player._session_dir() / "stationary").exists())

    def test_interference_unknown_is_not_inferred_from_sound_checkbox(self):
        self.player._sound_on_var.set(True)
        self.assertEqual(self.player._capture_conditions()["interference_drive"], "Unknown")
        self.player._interference_state_var.set("Off")
        self.player._capture_role_var.set("Background")
        self.assertEqual(self.player._capture_conditions()["recording_role"], "Background")
        self.assertEqual(self.player._capture_conditions()["interference_drive"], "Off")

    def test_fetch_stack_sidecar_preserves_background_and_interference_states(self):
        path = Path.cwd() / "captured.npy"
        np.save(path, np.full((2, 8, 8), 1024, dtype=np.uint16))
        output = {"path": str(path), "count": 2, "actual_fps": 80,
                  "background_subtracted": False, "phase_marker_appended": False,
                  "roi": {"OffsetX": 2, "OffsetY": 4}}
        self.player._interference_state_var.set("On")
        conditions = self.player._capture_conditions()
        with patch.object(live_gui.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=json.dumps(output), stderr="")) as capture:
            self.player._capture_frames_to_npy(path, 2, 80, 1.2, 1, False, conditions=conditions)
        command = capture.call_args.args[0]
        self.assertEqual(command[command.index("--out-path") + 1], str(path))
        saved = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(saved["conditions"]["interference_drive"], "On")
        self.assertFalse(saved["background"]["background_subtracted"])
        self.assertEqual(saved["actual"]["frames"], 2)

    def test_clear_spot_plots_keeps_recording_and_companions(self):
        source = Path.cwd() / "original.npy"
        raw = np.array([[4095, 1000], [2000, 3000]], dtype=np.uint16)
        np.save(source, raw[None])
        diagnostic = save_raw_peak(source, raw, 1)
        source.with_suffix(".json").write_text(json.dumps({"actual": {"raw_peak": diagnostic}}))
        files = [source, source.with_suffix(".json"), source.parent / diagnostic["path"]]
        before = {path: path.read_bytes() for path in files}
        self.player._spotrec_tmp_path = source
        self.player._spotrec_xy_series = [(0.2, 0.1)]
        self.player._spotrec_phi_series = [0.2]
        self.player._spotrec_intensity_series = [100.]
        self.player._spotrec_discard()
        self.assertIsNone(self.player._spotrec_tmp_path)
        self.assertEqual(self.player._spotrec_xy_series, [])
        self.assertEqual(self.player._spotrec_intensity_series, [])
        self.assertEqual({path: path.read_bytes() for path in files}, before)
        self.assertIn("saved file kept", self.player._spotrec_status_var.get())
        self.errors.assert_not_called()

    def test_unused_stationary_directory_is_not_created_by_labels(self):
        root = self.player._session_dir() / "stationary"
        self.player._refresh_save_dir_labels()
        self.assertFalse(root.exists())
        self.assertTrue(self.player._spotrec_save_dir().exists())
        # Existing legacy recordings remain untouched by the same refresh.
        root.mkdir()
        marker = root / "existing.json"
        marker.write_text('{"legacy": true}')
        self.player._refresh_save_dir_labels()
        self.assertEqual(marker.read_text(), '{"legacy": true}')

    def test_stop_button_closes_roi_camera_before_restarting_live(self):
        analyser = self.start_analyser()
        self.player._live_intensity_preview_queue.put(np.ones((14, 14), dtype=np.uint8))
        self.player._spot_centers = [(12.0, 12.0)]
        self.player._live_intensity_stop_btn.invoke()
        live = self.controllers[-1]
        self.assertIsNot(live, analyser)
        self.assertEqual(self.events[-3:], [(0, "close"), (1, "open"), (1, "start")])
        live.full_sensor.assert_called_once()
        live.set_timing.assert_called_once_with(10.0, 1.2)
        self.assertFalse(self.player._live_intensity_running)
        self.assertTrue(self.player._live_running)
        self.assertEqual(self.player._live_zoom_center, (32.0, 32.0))
        self.assertTrue(self.player._live_mag_enabled_var.get())
        self.assertTrue(self.player._live_intensity_preview_queue.empty())
        self.assertIsNone(self.player._live_intensity_after_id)
        self.assertIsNone(self.player._live_intensity_controller)
        self.assertIn("disabled", self.player._live_intensity_stop_btn.state())
        for signal in vars(analyser.cam).values():
            self.assertEqual(signal.callbacks, [])
        self.errors.assert_not_called()

    def test_live_status_requires_frames_and_reports_camera_errors(self):
        self.player._start_live_feed()
        self.assertIn("Waiting", self.player._live_status_var.get())
        live = self.controllers[-1]
        live.cam.error.emit("No device found")
        self.player._live_tick()
        self.assertFalse(self.player._live_running)
        self.assertIsNone(self.player._live_controller)
        self.assertIn("No device found", self.player._live_status_var.get())
        self.assertEqual(live.cam.error.callbacks, [])
        live.close.assert_called_once()

    def test_failed_live_open_preserves_error_without_pyside_disconnect_warning(self):
        from PySide6.QtCore import QObject, Signal

        class CameraSignals(QObject):
            frame = Signal(object)
            error = Signal(str)

        reason = "ids_peak import failed: No module named 'ids_peak'"
        for failure_kind in ("signal", "exception"):
            with self.subTest(failure_kind=failure_kind):
                controller = self.make_controller()
                controller.cam = CameraSignals()
                if failure_kind == "signal":
                    controller.open.side_effect = lambda: controller.cam.error.emit(reason)
                else:
                    controller.open.side_effect = RuntimeError(reason)
                terminal = io.StringIO()
                with patch(f"{fetch_frames.Controller.__module__}.Controller", return_value=controller):
                    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(terminal):
                        warnings.simplefilter("always", RuntimeWarning)
                        self.player._start_live_feed()
                        self.assertFalse(self.player._live_running)
                        self.assertIsNone(self.player._live_controller)
                        self.assertIn(reason, self.player._live_status_var.get())
                        self.assertIn(reason, terminal.getvalue())
                        controller.start.assert_not_called()
                        controller.close.assert_called_once()
                        self.player._stop_live_feed()
                        # Repeated stop and a later successful start must also be safe.
                        controller.open.side_effect = None
                        self.player._start_live_feed()
                        self.assertTrue(self.player._live_running)
                        self.player._stop_live_feed()
                        self.player._stop_live_feed()
                    self.assertEqual([str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)], [])
                self.assertEqual(self.player._live_connections, [])

    def test_failed_frame_connection_only_disconnects_installed_error_callback(self):
        controller = self.make_controller()
        controller.cam.frame.connect = Mock(side_effect=RuntimeError("frame connection failed"))
        controller.cam.frame.disconnect = Mock(wraps=controller.cam.frame.disconnect)
        with patch(f"{fetch_frames.Controller.__module__}.Controller", return_value=controller):
            with contextlib.redirect_stderr(io.StringIO()):
                self.player._start_live_feed()
        controller.cam.frame.disconnect.assert_not_called()
        self.assertEqual(controller.cam.error.callbacks, [])
        self.assertIn("frame connection failed", self.player._live_status_var.get())
        self.assertFalse(self.player._live_running)
        controller.stop.assert_called_once()
        controller.close.assert_called_once()

    def test_live_preview_discards_stale_frames_before_background_processing(self):
        self.player._start_live_feed()
        self.player._live_background_subtract_enabled = True
        frames = [np.full((64, 64), value, dtype=np.uint16) for value in range(1024, 1184, 16)]
        original = frames[-1].copy()
        with patch.object(self.player, "_subtract_background_frame", side_effect=lambda frame, **kwargs: frame - 16) as subtract:
            for frame in frames:
                self.controllers[-1].cam.frame.emit(frame)
            subtract.assert_not_called()
            self.assertLessEqual(self.player._live_queue.qsize(), 2)
            with patch.object(self.root, "after", return_value=None):
                self.player._live_tick()
            subtract.assert_called_once()
            self.assertIs(subtract.call_args.args[0], frames[-1])
        np.testing.assert_array_equal(self.player._live_last_frame, live_gui.preview_u8(original - 16))
        np.testing.assert_array_equal(frames[-1], original)
        self.assertTrue(self.player._live_queue.empty())

    def test_background_subtraction_preserves_rounding_clipping_and_inputs(self):
        for dtype in (np.uint8, np.uint16, np.int16, np.float32):
            for background_dtype in (np.float32, np.float64):
                with self.subTest(dtype=dtype, background_dtype=background_dtype):
                    frame = np.array([[0, 10, 20], [100, 120, 200]], dtype=dtype)
                    background = np.array([[.5, 1.5, 30], [10.5, -100000, .5]], dtype=background_dtype)
                    original_frame = frame.copy()
                    original_background = background.copy()
                    expected = frame.astype(np.float32) - background
                    np.maximum(expected, 0, out=expected)
                    if np.issubdtype(dtype, np.integer):
                        info = np.iinfo(dtype)
                        expected = np.clip(np.rint(expected), float(info.min), float(info.max)).astype(dtype)
                    actual = self.player._subtract_background_frame(frame, profile=background)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(frame, original_frame)
                    np.testing.assert_array_equal(background, original_background)

    def test_returned_live_frames_update_the_magnifier(self):
        self.start_analyser()
        self.player._live_intensity_stop_btn.invoke()
        self.root.geometry("1600x1000")
        self.root.deiconify()
        self.root.update()
        self.root.update_idletasks()
        self.root.withdraw()
        live = self.controllers[-1]
        previous_image = None
        for value in (512, 1024):
            live.cam.frame.emit(np.full((64, 64), value, dtype=np.uint16))
            with patch.object(self.root, "after", return_value=None):
                self.player._live_tick()
            image = self.player._live_zoom_label.cget("image")
            self.assertTrue(image)
            self.assertNotEqual(str(image), str(self.player._live_zoom_blank_ref))
            self.assertNotEqual(str(image), previous_image)
            previous_image = str(image)
            expected = round(value * 255 / 4095)
            self.assertEqual(self.player._live_mag_max_var.get(), f"Magnifier max pixel: {expected}")

    def test_preview_xy_is_native_precision_and_roi_box_updates_without_analyser(self):
        self.root.geometry("1360x960")
        self.root.deiconify()
        self.root.update()
        self.player._start_live_feed()
        self.player._live_display_stretch_enabled = True
        frame = np.tile(np.array([[801, 751], [1249, 1199]], dtype=np.uint16), (32, 32))
        original = frame.copy()
        self.controllers[-1].cam.frame.emit(frame)
        with patch.object(self.root, "after", return_value=None):
            self.player._live_tick()
        np.testing.assert_allclose(self.player._live_xy_series[-1], [.199, -.249])
        np.testing.assert_array_equal(frame, original)
        magnifier = np.asarray(live_gui.ImageTk.getimage(self.player._live_zoom_label.image))
        self.assertTrue(np.any(np.all(magnifier[:, :, :3] == [0, 220, 255], axis=2)))
        self.assertFalse(self.player._live_intensity_running)
        self.player._spotrec_size_var.set("26")
        self.assertEqual(self.player._live_capture_roi_var.get(), "26")
        self.assertEqual(self.player._live_roi_bounds(frame.shape, (32, 32)), (18, 18, 44, 44))
        self.assertEqual(self.player._live_xy_series, [])
        self.player._live_capture_roi_var.set("30")
        self.assertEqual(self.player._spotrec_size_var.get(), "30")

    def test_background_capture_releases_analyser_and_blocks_competing_starts(self):
        analyser = self.start_analyser()
        with patch.object(live_gui.threading, "Thread") as worker:
            self.player._capture_background_profile_from_live_settings()
        analyser.close.assert_called_once()
        self.assertFalse(self.player._live_intensity_running)
        self.assertFalse(self.player._live_running)
        self.assertTrue(self.player._live_capture_running)
        worker.return_value.start.assert_called_once()
        self.assertIn("6 s", self.player._live_capture_status_var.get())
        self.assertIn("disabled", self.player._live_intensity_start_btn.state())
        self.player._start_live_feed()
        with patch.object(live_gui.messagebox, "showinfo"):
            self.player._start_live_intensity_analysis()
            with patch.object(live_gui.subprocess, "Popen") as recorder:
                self.player._start_spotrec()
            recorder.assert_not_called()
            with patch.object(live_gui.threading, "Thread") as frame_capture:
                self.player._on_fetch_frames()
            frame_capture.assert_not_called()
        self.assertEqual(len(self.controllers), 1)
        self.player._finish_background_capture()
        self.assertFalse(self.player._live_capture_running)
        self.assertTrue(self.player._live_running)
        self.assertEqual(len(self.controllers), 2)

    def test_live_spot_routes_to_only_spot_recording_tab(self):
        with patch.object(live_gui.subprocess, "Popen") as capture:
            self.player._use_live_spot()
        capture.assert_not_called()
        self.assertEqual(self.player._notebook.select(), str(self.player._spotrec_tab))
        self.assertFalse(self.player._spotrec_running)
        visible = [self.player._notebook.tab(tab, "text") for tab in self.player._notebook.tabs()
                   if self.player._notebook.tab(tab, "state") != "hidden"]
        self.assertEqual(visible, ["Live view", "Spot detection", "Spot recording"])

    def test_internal_stop_does_not_restart_camera(self):
        self.start_analyser()
        self.player._stop_live_intensity_analysis()
        self.assertEqual(len(self.controllers), 1)
        self.assertFalse(self.player._live_running)
        self.assertFalse(self.player._live_intensity_running)

    def test_repeated_cycles_release_each_controller_and_enable_magnifier(self):
        for cycle in range(3):
            analyser = self.start_analyser()
            self.player._live_intensity_stop_btn.invoke()
            self.player._on_stop_live_intensity_analysis()
            self.assertEqual(len(self.controllers), 2 * (cycle + 1))
            analyser.close.assert_called_once()
            self.assertEqual(self.player._live_zoom_center, (32.0, 32.0))
            self.assertTrue(self.player._live_mag_enabled_var.get())
            self.assertTrue(self.player._live_running)
        for controller in self.controllers[:-1]:
            controller.close.assert_called_once()

    def test_live_start_is_ignored_while_roi_analysis_owns_camera(self):
        self.start_analyser()
        self.player._start_live_feed()
        self.assertEqual(len(self.controllers), 1)
        self.assertFalse(self.player._live_running)

    def test_leaving_live_tab_stops_analysis_without_reopening_live(self):
        self.start_analyser()
        self.player._notebook.select(self.player._analysis_tab)
        self.player._on_tab_changed()
        self.assertFalse(self.player._live_intensity_running)
        self.assertFalse(self.player._live_running)
        self.assertEqual(len(self.controllers), 1)

    def test_stop_does_not_open_live_during_another_capture(self):
        self.start_analyser()
        self.player._live_capture_running = True
        self.player._live_intensity_stop_btn.invoke()
        self.assertFalse(self.player._live_running)
        self.assertEqual(len(self.controllers), 1)

    def test_start_error_cleans_up_and_restores_previous_live_view(self):
        self.player._start_live_feed()
        failed = self.make_controller()
        replacement = self.make_controller()
        failed.set_roi.side_effect = RuntimeError("ROI rejected")
        with patch(f"{fetch_frames.Controller.__module__}.Controller", side_effect=[failed, replacement]):
            self.player._live_intensity_start_btn.invoke()
        failed.stop.assert_called_once()
        failed.close.assert_called_once()
        self.assertTrue(self.player._live_running)
        self.assertFalse(self.player._live_intensity_running)
        self.assertEqual(self.player._live_zoom_center, (32.0, 32.0))
        self.errors.assert_called_once()

    def test_window_shutdown_does_not_restart_live_camera(self):
        analyser = self.start_analyser()
        with patch.object(self.root, "destroy") as destroy:
            self.player.on_close()
        destroy.assert_called_once()
        analyser.close.assert_called_once()
        self.assertEqual(len(self.controllers), 1)
        self.assertFalse(self.player._live_running)
        self.assertFalse(self.player._live_intensity_running)
        self.assertIsNone(self.player._ui_pump_after_id)

    def test_tick_does_not_reschedule_after_stop_during_qt_events(self):
        self.start_analyser()
        with patch.object(self.qt_app, "processEvents", side_effect=self.player._stop_live_intensity_analysis):
            with patch.object(self.root, "after") as schedule:
                self.player._live_intensity_tick()
        schedule.assert_not_called()
        self.assertIsNone(self.player._live_intensity_after_id)

    def test_live_tick_does_not_reschedule_after_stop_during_qt_events(self):
        self.player._start_live_feed()
        self.assertTrue(self.player._live_running)
        with patch.object(self.qt_app, "processEvents", side_effect=self.player._stop_live_feed):
            self.player._live_tick()
        self.assertFalse(self.player._live_running)
        self.assertIsNone(self.player._live_after_id)

    def test_intensity_measurements_keep_native_precision(self):
        analyser = self.start_analyser()
        for value in (1025, 1026):
            analyser.cam.frame_timed.emit(np.full((14, 14), value, dtype=np.uint16))
        self.assertEqual([sample[1] for sample in self.player._live_intensity_buffer], [1025.0, 1026.0])

    def test_absent_background_is_not_searched_again_per_frame(self):
        self.player._live_background_subtract_enabled = True
        with patch.object(self.player, "_load_background_profile", return_value=None) as load:
            analyser = self.start_analyser()
            for _ in range(10):
                analyser.cam.frame_timed.emit(np.full((14, 14), 1025, dtype=np.uint16))
        load.assert_called_once()
        self.assertEqual(self.player._live_intensity_buffer[-1][1], 1025.0)

    def test_cached_background_crop_preserves_subtraction(self):
        self.player._live_background_subtract_enabled = True
        profile = np.full((64, 64), 32.0, dtype=np.float32)
        with patch.object(self.player, "_load_background_profile", return_value=profile) as load:
            analyser = self.start_analyser()
            with patch.object(self.player, "_crop_background_profile", wraps=self.player._crop_background_profile) as crop:
                for _ in range(5):
                    analyser.cam.frame_timed.emit(np.full((14, 14), 1025, dtype=np.uint16))
        load.assert_called_once()
        self.assertEqual(self.player._live_intensity_buffer[-1][1], 993.0)
        self.assertEqual(crop.call_count, 6)
        self.player._live_background_subtract_var.set(False)
        self.player._on_live_background_toggle()
        self.assertEqual(len(self.player._live_intensity_buffer), 0)
        analyser.cam.frame_timed.emit(np.full((14, 14), 1025, dtype=np.uint16))
        self.assertEqual(self.player._live_intensity_buffer[-1][1], 1025.0)

    def test_intensity_plot_reuses_figure_and_canvas(self):
        self.player._live_intensity_buffer = deque((index / 100.0, 1000.0 + index % 10) for index in range(100))
        self.player._live_render_intensity_plot(force=True)
        figure = self.player._live_intensity_figure
        canvas = self.player._live_intensity_canvas
        self.assertIsNotNone(figure)
        self.player._live_render_intensity_plot(force=True)
        self.assertIs(self.player._live_intensity_figure, figure)
        self.assertIs(self.player._live_intensity_canvas, canvas)
        self.assertEqual(len(self.player._live_intensity_axis.lines), 1)

    def test_combined_live_xy_keeps_native_anisotropy_and_reuses_canvas(self):
        self.player._live_trace_mode_var.set('X + Y anisotropy')
        self.player._live_intensity_buffer=deque((i/100,1000,.1+i/1000,-.2-i/2000) for i in range(100))
        self.player._live_render_intensity_plot(force=True)
        canvas=self.player._live_xy_trace_canvas
        self.player._live_render_intensity_plot(force=True)
        self.assertIs(canvas,self.player._live_xy_trace_canvas)
        self.assertIn('X SD',self.player._live_intensity_status_var.get())
        for line,expected in zip(self.player._live_xy_trace_lines,(.199,-.2495)):
            self.assertAlmostEqual(line.get_ydata()[-1],expected)

    def test_analyser_scatter_uses_native_roi_channels_and_handles_dark_frames(self):
        analyser = self.start_analyser()
        # The ROI is aligned to (24,24): its top-left analyser is I90.
        frame = np.tile(np.array([[100, 700], [300, 900]], dtype=np.uint16), (7, 7))
        self.player._live_display_stretch_enabled = True
        analyser.cam.frame_timed.emit(frame, 100.0)
        analyser.cam.frame_timed.emit(np.zeros_like(frame), 100.1)
        self.player._live_trace_mode_var.set("XY scatter")
        with patch.object(self.player, "_make_xy_scatter_image", wraps=self.player._make_xy_scatter_image) as plot:
            self.player._live_render_intensity_plot(force=True)
            np.testing.assert_allclose(plot.call_args.args[0], [[.8, .4]])
        self.assertEqual(self.player._live_intensity_buffer[0][1], 500.0)
        self.assertIn("1 valid XY", self.player._live_intensity_status_var.get())
        self.assertEqual(self.player._live_analyser_timing_var.get(), "Actual FPS: 800.0")

    def test_analyser_histogram_is_current_roi_before_display_stretch(self):
        self.start_analyser()
        self.player._live_hist_visible_var.set(True)
        self.player._live_display_stretch_enabled = True
        self.player._live_display_stretch_lo_var.set(30)
        self.player._live_display_stretch_hi_var.set(60)
        pixels = np.full((14, 14), 50, dtype=np.uint8)
        self.player._live_update_intensity_preview(pixels)
        np.testing.assert_array_equal(self.player._live_hist_pixels, pixels)
        self.assertEqual(self.player._live_hist_scope_var.get(), "Analysed ROI")
        self.assertIsNotNone(self.player._live_hist_ref)

    def test_analyser_fps_apply_only_restarts_running_analyser(self):
        button = self.player._live_analyser_apply_btn
        self.assertTrue(button.instate(["disabled"]))
        self.player._live_capture_fps_var.set("500")
        button.invoke()
        self.assertEqual(self.controllers, [])
        first = self.start_analyser()
        first.set_timing.assert_called_with(500.0, 1.2)
        self.assertTrue(button.instate(["!disabled"]))
        self.player._live_capture_fps_var.set("600")
        button.invoke()
        first.close.assert_called_once()
        self.controllers[-1].set_timing.assert_called_with(600.0, 1.2)
        self.player._stop_live_intensity_analysis()
        self.assertTrue(button.instate(["disabled"]))

    def test_spot_preview_click_moves_shared_centre_but_cannot_move_active_capture(self):
        self.player._set_selected_center_override((32.0, 32.0), source="manual live")
        self.player._live_running = True
        self.player._spotrec_update_preview()
        origin = self.player._spotrec_preview_origin
        scale = self.player._spotrec_preview_display_scale
        self.player._on_spotrec_preview_click(SimpleNamespace(x=(36-origin[0])*scale, y=(29-origin[1])*scale))
        self.assertEqual(self.player._get_selected_spot_center(False), (36.0, 29.0))
        self.assertEqual(self.player._live_zoom_center, (36.0, 29.0))
        self.assertEqual(self.player._spotrec_center_offset, (0, 0))
        self.player._spotrec_running = True
        self.player._on_spotrec_preview_click(SimpleNamespace(x=0, y=0))
        self.assertEqual(self.player._live_zoom_center, (36.0, 29.0))
        self.assertIn("Stop recording", self.player._spotrec_status_var.get())
        self.player._spotrec_running = False

    def test_recording_preview_readback_and_crop_follow_actual_hardware_roi(self):
        self.player._set_selected_center_override((32.0, 32.0), source="manual live")
        self.player._spotrec_roi_meta = dict(x=24, y=24, cx=32.0, cy=32.0, w=14, h=14, win_raw=14)
        self.player._spotrec_running = True
        self.addCleanup(setattr, self.player, "_spotrec_running", False)
        self.player._spotrec_preview_path = Path.cwd() / "preview.npy"
        native = np.arange(14*256, dtype=np.uint16).reshape(14, 256)
        np.save(self.player._spotrec_preview_path, native)
        self.player._spotrec_preview_path.with_suffix(".json").write_text(json.dumps({
            "actual_fps": 798.79, "count": 100,
            "roi": {"OffsetX": 22, "OffsetY": 26, "Width": 256, "Height": 14},
        }))
        # Avoid a real tab-change callback; test just the preview's recorder IPC.
        with patch.object(self.player._notebook, "select", return_value=str(self.player._spotrec_tab)):
            with patch.object(live_gui.detect_spinners, "to_u8_preview", wraps=live_gui.detect_spinners.to_u8_preview) as preview:
                self.player._spotrec_preview_tick()
        self.assertAlmostEqual(self.player._spotrec_actual_fps, 798.79)
        self.assertIn("798.8", self.player._spotrec_timing_var.get())
        self.assertEqual(self.player._spotrec_fps_var.get(), "2000")
        self.assertIn("256 × 14", self.player._spotrec_roi_info_var.get())
        self.assertIn("frames=100", self.player._spotrec_status_var.get())
        self.assertIsNone(self.player._spotrec_preview_origin)
        self.assertEqual(self.player._spotrec_preview_label.image.width(), 300)
        # Analysis uses cx-x=10, cy-y=6: x=3..17, y=0..13 (edge-clipped).
        np.testing.assert_array_equal(preview.call_args.args[0], native[:13, 3:17])
        expected = self.player._xy_phi_stats_from_raw_window(native[:13, 3:17], origin_x=3, origin_y=0)
        actual = self.player._spotrec_compute_xy_phi(native)
        np.testing.assert_allclose(actual, expected[:3])
        # Editing the next ROI must not redraw the current recording from a full frame.
        with patch.object(self.player, "_spotrec_update_preview") as redraw:
            self.player._spotrec_size_var.set("26")
        redraw.assert_not_called()

    def test_stopping_recording_keeps_camera_guard_until_child_exits(self):
        self.player._spotrec_running = True
        self.player._spotrec_proc = Mock()
        stop_flag = Path.cwd() / "recording.stop"
        self.player._spotrec_stop_flag = stop_flag
        self.player._spotrec_proc.returncode = 1
        def finish_child():
            self.assertEqual(stop_flag.read_text(), "stop")
            return "", "Recorder failed"
        self.player._spotrec_proc.communicate.side_effect = finish_child
        self.addCleanup(setattr, self.player, "_spotrec_proc", None)
        with patch.object(live_gui.threading, "Thread") as thread:
            self.player._stop_spotrec()
            self.assertTrue(stop_flag.exists())
            self.assertFalse(self.player._spotrec_running)
            self.assertIsNotNone(self.player._spotrec_proc)
            self.player._start_live_feed()
            self.player._start_spotrec()
            self.player._stop_spotrec()
        self.assertEqual(self.controllers, [])
        thread.assert_called_once()
        thread.call_args.kwargs["target"]()
        self.assertFalse(stop_flag.exists())
        self.assertIsNone(self.player._spotrec_stop_flag)

    def test_recording_intensity_uses_analysis_roi_and_dark_frames_have_no_angle(self):
        self.player._spotrec_roi_meta = dict(x=22, y=26, cx=32., cy=32., w=256, h=14, win_raw=14)
        frame = np.full((14, 256), 4095, dtype=np.uint16)
        frame[:13, 3:17] = 1000
        x, y, phi, intensity = self.player._spotrec_measure_frame(frame)
        self.assertEqual(intensity, 1000)
        self.assertEqual((x, y), (0, 0))
        dark = self.player._spotrec_measure_frame(np.zeros_like(frame))
        self.assertTrue(np.isnan(dark[:3]).all())
        self.assertEqual(dark[3], 0)

    def test_recording_plot_grid_has_nine_labelled_panels_and_clears_on_close(self):
        self.player._spotrec_xy_series = [(.2, .3)]*100
        self.player._spotrec_intensity_series = [1000]*100
        self.player._spotrec_actual_fps = 800
        self.player._spotrec_tmp_path = Path('saved.npy')
        self.player._spotrec_refresh_plots()
        self.assertEqual(len(self.player._spotrec_plot_refs), 9)
        self.assertIn('800.000 FPS', self.player._spotrec_plot_info_var.get())
        self.assertIn('water', self.player._spotrec_plot_info_var.get())
        self.player._spotrec_discard()
        self.assertEqual(self.player._spotrec_plot_refs, {})
        self.assertTrue(all(not label.cget('image') for label in self.player._spotrec_plot_labels.values()))

    def test_paused_full_view_cannot_move_analyser_selection_and_record_keeps_roi(self):
        self.player._live_capture_roi_var.set("26")
        self.start_analyser()
        self.player._live_disp_offset = (0, 0)
        self.player._live_disp_scale = 1
        self.player._on_live_click(SimpleNamespace(x=10, y=12))
        self.assertEqual(self.player._live_zoom_center, (32.0, 32.0))
        self.assertIn("Stop the analyser", self.player.bottom_var.get())
        self.player._use_live_spot()
        self.player._on_tab_changed()
        self.assertEqual(self.player._spotrec_size_var.get(), "26")
        self.assertEqual(self.player._get_selected_spot_center(tracked=False), (32.0, 32.0))
        self.assertFalse(self.player._live_intensity_running)
        self.assertFalse(self.player._spotrec_running)

    def emit_tuning_trial(self, analyser, kind, amplitude, start):
        self.player._intensity_tuning_duration_var.set("6")
        self.player._intensity_tuning_label_var.set(kind)
        self.player._intensity_tuning_confirm_var.set(True)
        with patch.object(live_gui.time, "perf_counter", return_value=start):
            analyser.cam.frame_timed.emit(np.full((14, 14), 1000, dtype=np.uint16), start)
            self.player._begin_intensity_trial(kind)
        self.assertIsNotNone(self.player._intensity_tuner.active)
        for index in range(4800):
            stamp = start + 0.5 + index / 800.0
            value = int(round(1000.0 + amplitude * np.sin(2.0 * np.pi * index / 200.0)))
            with patch.object(live_gui.time, "perf_counter", return_value=stamp):
                modulation = amplitude / 1000 * np.sin(2 * np.pi * index / 200)
                mosaic = value * np.array([[1.2 + modulation, 1.1], [0.9, 0.8 - modulation]])
                analyser.cam.frame_timed.emit(np.tile(mosaic.astype(np.uint16), (7, 7)), stamp)
        with patch.object(live_gui.time, "perf_counter", return_value=start + 6.5):
            self.player._update_intensity_tuning()

    def test_tuning_window_reports_target_and_exports_native_trials(self):
        analyser = self.start_analyser()
        self.player._open_intensity_tuning()
        self.emit_tuning_trial(analyser, "reference", 200.0, 100.0)
        self.assertIsNotNone(self.player._intensity_tuner.reference)
        self.emit_tuning_trial(analyser, "test", 10.0, 107.0)
        result = self.player._intensity_tuner.last
        self.assertTrue(result["comparison"]["target_reached"])
        self.assertIn("10x observed target", self.player._intensity_tuning_status_var.get())
        self.assertEqual(len(self.player._intensity_tuning_tree.get_children()), 2)
        path = Path.cwd() / "trial_export.json"
        with patch.object(live_gui.filedialog, "asksaveasfilename", return_value=str(path)):
            self.player._save_intensity_trials()
        payload = json.loads(path.read_text())
        self.assertEqual(len(payload["trials"]), 2)
        self.assertEqual(len(payload["trials"][1]["intensity_dn"]), 4800)
        self.assertEqual(payload["trials"][0]["context"]["exposure_us"], 1200.0)

    def test_settings_change_invalidates_tuning_reference(self):
        analyser = self.start_analyser()
        self.emit_tuning_trial(analyser, "reference", 100.0, 100.0)
        analyser.cam.timing.emit({"resulting_fps": 800.0, "exposure_us": 900.0})
        with patch.object(live_gui.time, "perf_counter", return_value=106.5):
            self.player._update_intensity_tuning()
        self.assertIsNone(self.player._intensity_tuner.reference)
        self.assertIn("changed", self.player._intensity_tuning_status_var.get())

    def test_tuning_requires_sweep_confirmation_and_background_off(self):
        self.start_analyser()
        self.player._begin_intensity_trial("reference")
        self.assertIsNone(self.player._intensity_tuner.active)
        self.assertIn("Confirm", self.player._intensity_tuning_status_var.get())
        self.player._intensity_tuning_confirm_var.set(True)
        self.player._live_background_subtract_enabled = True
        self.player._begin_intensity_trial("reference")
        self.assertIsNone(self.player._intensity_tuner.active)
        self.assertIn("subtraction off", self.player._intensity_tuning_status_var.get())

    def test_stop_clears_comparison_and_disables_tuning_capture_buttons(self):
        analyser = self.start_analyser()
        self.player._open_intensity_tuning()
        self.emit_tuning_trial(analyser, "reference", 100.0, 100.0)
        self.player._stop_live_intensity_analysis()
        self.assertIsNone(self.player._intensity_tuner.reference)
        self.assertEqual(len(self.player._intensity_tuner.trials), 1)
        self.assertIn("disabled", self.player._intensity_tuning_buttons["reference"].state())
        self.assertIn("disabled", self.player._intensity_tuning_buttons["test"].state())
        self.assertNotIn("disabled", self.player._intensity_tuning_buttons["save"].state())
        self.assertEqual(self.player._intensity_tuning_reference_var.get(), "Reference: -")

    def test_live_sidebar_can_scroll_to_analyser_controls(self):
        self.root.geometry("1360x800")
        self.root.deiconify()
        self.root.update()
        canvas = self.player._live_controls_canvas
        canvas.yview_moveto(0.0)
        self.player._live_zoom_label.event_generate("<MouseWheel>", delta=-120)
        self.root.update()
        self.assertGreater(canvas.yview()[0], 0.0)
        before = canvas.yview()
        self.player._live_img_label.event_generate("<MouseWheel>", delta=-120)
        self.root.update()
        self.assertEqual(canvas.yview(), before)
        canvas.yview_moveto(1.0)
        self.root.update()
        button = self.player._live_intensity_start_btn
        self.assertTrue(button.winfo_ismapped())
        self.assertGreaterEqual(button.winfo_rooty(), canvas.winfo_rooty())
        self.assertLessEqual(button.winfo_rooty() + button.winfo_height(), canvas.winfo_rooty() + canvas.winfo_height())

    def begin_diagnostic(self, start=100.0):
        self.player._intensity_diagnostic_duration_var.set("10")
        path = Path.cwd() / "diagnostic.npz"
        with patch.object(live_gui.filedialog, "asksaveasfilename", return_value=str(path)):
            with patch.object(live_gui.time, "perf_counter", return_value=start):
                self.player._begin_intensity_diagnostic()
        self.assertTrue(self.player._intensity_diagnostic.active)
        return path

    def test_diagnostic_records_bad_timing_and_raw_corrected_values_without_reference(self):
        self.player._live_background_subtract_enabled = True
        with patch.object(self.player, "_load_background_profile", return_value=np.full((64, 64), 32.0)):
            analyser = self.start_analyser()
        self.player._open_intensity_tuning()
        path = self.begin_diagnostic()
        self.assertIsNone(self.player._intensity_tuner.reference)
        self.assertFalse(self.player._intensity_tuning_confirm_var.get())
        raw = np.tile(np.array([[100, 700], [300, 900]], dtype=np.uint16), (7, 7))
        with patch.object(live_gui.time, "perf_counter", return_value=101.8):
            analyser.cam.frame_timed.emit(raw, 101.0)
            self.player._intensity_tuning_label_var.set("Z held still")
            self.player._mark_intensity_diagnostic()
        with patch.object(live_gui.time, "perf_counter", return_value=102.0):
            self.player._finish_intensity_diagnostic()
        with np.load(path, allow_pickle=False) as saved:
            row = dict(zip(saved["columns"], saved["samples"][0]))
            self.assertEqual(row["raw_mean_dn"], 500.0)
            self.assertEqual(row["analysed_mean_dn"], 468.0)
            self.assertEqual(row["i0_mean_dn"], 900.0)
            self.assertAlmostEqual(row["processed_s"] - row["received_s"], 0.8)
            metadata = json.loads(str(saved["metadata_json"]))
            self.assertTrue(any(event["label"] == "Z held still" for event in metadata["events"]))
            self.assertTrue(metadata["initial_settings"]["background_requested"])
        self.assertTrue(self.player._live_intensity_running)

    def test_diagnostic_saves_empty_stalled_stream_and_missing_readbacks(self):
        self.start_analyser()
        self.player._live_intensity_timing_snapshot = None
        self.player._live_intensity_gains_snapshot = None
        path = self.begin_diagnostic()
        with patch.object(live_gui.time, "perf_counter", return_value=110.3):
            self.player._update_intensity_tuning()
        self.assertFalse(self.player._intensity_diagnostic.active)
        with np.load(path, allow_pickle=False) as saved:
            self.assertEqual(saved["samples"].shape, (0, 13))
            metadata = json.loads(str(saved["metadata_json"]))
            self.assertEqual(metadata["stop_reason"], "duration")
            self.assertIsNone(metadata["initial_settings"]["timing_readback"])

    def test_stopping_analyser_saves_diagnostic_before_returning_to_live(self):
        analyser = self.start_analyser()
        path = self.begin_diagnostic()
        with patch.object(live_gui.time, "perf_counter", return_value=101.0):
            analyser.cam.frame_timed.emit(np.full((14, 14), 1000, dtype=np.uint16), 101.0)
            self.player._on_stop_live_intensity_analysis()
        self.assertTrue(self.player._live_running)
        with np.load(path, allow_pickle=False) as saved:
            self.assertEqual(len(saved["samples"]), 1)
            self.assertEqual(json.loads(str(saved["metadata_json"]))["stop_reason"], "analyser_stopped")

    def test_diagnostic_save_failure_keeps_data_and_blocks_replacement(self):
        self.start_analyser()
        path = self.begin_diagnostic()
        with patch.object(self.player._intensity_diagnostic, "save", side_effect=OSError("disk full")):
            self.player._finish_intensity_diagnostic()
        self.assertFalse(self.player._intensity_diagnostic_saved)
        self.errors.assert_called_once()
        self.player._begin_intensity_diagnostic()
        self.assertFalse(self.player._intensity_diagnostic.active)
        self.assertIn("previous", self.player._intensity_diagnostic_status_var.get())
        self.player._save_intensity_diagnostic()
        self.assertTrue(path.is_file())
        self.assertTrue(self.player._intensity_diagnostic_saved)

    def test_unsaved_diagnostic_prevents_window_teardown(self):
        self.start_analyser()
        self.player._open_intensity_tuning()
        self.begin_diagnostic()
        with patch.object(self.player._intensity_diagnostic, "save", side_effect=OSError("disk full")):
            with patch.object(self.player, "_show_error"):
                with patch.object(self.player._intensity_tuning_window, "destroy") as destroy_tuning:
                    self.player._close_intensity_tuning()
                destroy_tuning.assert_not_called()
                with patch.object(self.root, "destroy") as destroy:
                    self.player.on_close()
                destroy.assert_not_called()
        self.assertIsNotNone(self.player._intensity_diagnostic.data)
        self.assertFalse(self.player._live_intensity_running)
        self.player._save_intensity_diagnostic()


class FrameTimingTests(unittest.TestCase):
    def test_worker_timestamp_survives_queued_delivery(self):
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication

        application = QApplication.instance() or QApplication([])
        worker = _StreamWorker(None, None)
        camera = IDSCamera()
        worker.frame_timed.connect(camera._publish_frame, Qt.QueuedConnection)
        original = []
        timed = []
        camera.frame.connect(original.append)
        camera.frame_timed.connect(lambda frame, stamp: timed.append((frame, stamp, threading.get_ident())))
        frame = np.full((14, 14), 1000, dtype=np.uint16)
        producer = threading.Thread(target=lambda: worker.frame_timed.emit(frame, 123.456))
        producer.start()
        producer.join(1.0)
        self.assertFalse(producer.is_alive())
        self.assertEqual(timed, [])
        application.processEvents()
        self.assertEqual(len(timed), 1)
        self.assertIs(original[0], frame)
        self.assertIs(timed[0][0], frame)
        self.assertEqual(timed[0][1], 123.456)
        self.assertEqual(timed[0][2], threading.get_ident())

    def test_timestamp_relay_preserves_the_original_frame_signal(self):
        camera = IDSCamera()
        original = []
        timed = []
        camera.frame.connect(original.append)
        camera.frame_timed.connect(lambda frame, received_at: timed.append((frame, received_at)))
        frame = np.full((14, 14), 1000, dtype=np.uint16)
        camera._publish_frame(frame, 123.456)
        self.assertEqual(len(original), 1)
        self.assertEqual(len(timed), 1)
        self.assertIs(original[0], frame)
        self.assertIs(timed[0][0], frame)
        self.assertEqual(timed[0][1], 123.456)


class BackgroundProfileProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.active = Path(self.directory.name) / "background_profile.npy"

    def test_switching_profiles_keeps_name_but_changes_pixels_source_and_hash(self):
        player = live_gui.BasicVideoPlayer.__new__(live_gui.BasicVideoPlayer)
        player._analysis_lock = threading.Lock()
        player._background_profile_storage_path = lambda: self.active
        player._background_profiles_dir = lambda: Path(self.directory.name) / "backgrounds"
        player._find_background_profile_path = lambda base_dir=None: self.active
        for name, value in (("wide.npy", 32), ("narrow.npy", 5)):
            source = self.active.with_name(name)
            player._set_active_background_profile(np.full((8, 8), value), source, refresh_ui=False)
            profile, metadata = read_background_profile(self.active)
            np.testing.assert_array_equal(profile, np.full((8, 8), value))
            np.testing.assert_array_equal(player._load_background_profile(), profile)
            self.assertEqual(metadata["background_profile_source_path"], str(source))
            self.assertEqual(metadata["background_profile_sha256"], hashlib.sha256(self.active.read_bytes()).hexdigest())
            args = player._background_capture_args()
            pinned = Path(args[args.index("--background-profile") + 1])
            self.assertNotEqual(pinned, self.active)
            self.assertEqual(pinned.read_bytes(), self.active.read_bytes())
            self.assertEqual(read_background_profile(pinned)[1]["background_profile_source_path"], str(source))
            self.assertEqual(args[args.index("--background-profile-sha256") + 1], metadata["background_profile_sha256"])
            if name == "wide.npy":
                first_hash = metadata["background_profile_sha256"]
        self.assertNotEqual(metadata["background_profile_sha256"], first_hash)

    def test_external_overwrite_does_not_reuse_stale_source(self):
        save_active_background(np.ones((8, 8)), self.active, self.active.with_name("wide.npy"))
        np.save(self.active, np.full((8, 8), 9, dtype=np.float32))
        profile, metadata = read_background_profile(self.active)
        self.assertTrue(np.all(profile == 9))
        self.assertIsNone(metadata["background_profile_source_path"])

    def test_legacy_profile_remains_usable_without_inventing_a_source(self):
        np.save(self.active, np.ones((8, 8)))
        self.active.with_suffix(".json").write_text(json.dumps({"source_profile": "unverified.npy"}))
        _, metadata = read_background_profile(self.active)
        self.assertIsNone(metadata["background_profile_source_path"])
        self.assertEqual(len(metadata["background_profile_sha256"]), 64)

    def test_saved_capture_metadata_is_not_replaced_by_current_gui_profile(self):
        player = live_gui.BasicVideoPlayer.__new__(live_gui.BasicVideoPlayer)
        player._find_background_profile_path = Mock(side_effect=AssertionError("Current profile consulted"))
        info = {"background_profile_source_path": "wide.npy", "background_profile_sha256": "captured-hash"}
        metadata = player._background_metadata(True, actual=True, profile_path=self.active, profile_info=info)
        self.assertEqual(metadata["background_profile_source_path"], "wide.npy")
        self.assertEqual(metadata["background_profile_sha256"], "captured-hash")
        self.assertIsNone(player._background_metadata(True, actual=False)["background_profile_path"])


class CaptureReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.now = 0.0
        self.polls = 0
        self.started = False
        self.frames = deque()
        self.on_poll = None
        self.camera = SimpleNamespace(
            **{name: SignalStub() for name in ("frame", "roi", "timing", "gains", "error")}
        )
        self.controller = Mock(cam=self.camera)
        self.controller.start.side_effect = lambda: setattr(self, "started", True)
        self.controller.stop.side_effect = lambda: setattr(self, "started", False)
        self.controller.full_sensor.side_effect = lambda: self.camera.roi.emit(
            {"OffsetX": 0, "OffsetY": 0, "Width": 8, "Height": 8}
        )
        self.controller.set_timing.side_effect = lambda *_: self.camera.timing.emit(
            {"resulting_fps": 77.0, "exposure_us": 600.0}
        )
        application = SimpleNamespace(processEvents=self.process_events)
        self.enterContext(patch.object(fetch_frames, "Controller", return_value=self.controller))
        self.enterContext(patch.object(fetch_frames, "QApplication", SimpleNamespace(instance=lambda: application)))
        self.enterContext(patch.object(fetch_frames, "monotonic", side_effect=lambda: self.now))
        self.enterContext(patch.object(fetch_frames, "sleep", return_value=None))

    def process_events(self):
        self.polls += 1
        self.assertLess(self.polls, 100, "Capture did not exit before the test watchdog.")
        self.now += 0.1
        if self.started and self.frames:
            self.camera.frame.emit(self.frames.popleft())
        if self.on_poll is not None:
            self.on_poll()

    def capture(self, **kwargs):
        options = {"n_frames": 2, "stop_after": 2, "frame_timeout_s": 0.5}
        options.update(kwargs)
        return fetch_frames.fetch_frames(Path(self.directory.name), **options)

    def assert_cleaned_up(self):
        self.controller.stop.assert_called()
        self.controller.close.assert_called_once()
        for signal in vars(self.camera).values():
            self.assertEqual(signal.callbacks, [])

    def test_open_error_fails_without_starting_acquisition(self):
        self.camera.frame.disconnect = Mock(wraps=self.camera.frame.disconnect)
        self.controller.open.side_effect = lambda: self.camera.error.emit("No device found!")
        with self.assertRaisesRegex(RuntimeError, "No device found"):
            self.capture()
        self.controller.start.assert_not_called()
        self.camera.frame.disconnect.assert_not_called()
        self.assert_cleaned_up()

    def test_no_frames_times_out(self):
        with self.assertRaisesRegex(RuntimeError, "No camera frames"):
            self.capture()
        self.assertLess(self.now, 1.0)
        self.assert_cleaned_up()

    def test_stalled_stream_times_out_without_reporting_success(self):
        self.frames.extend(np.full((8, 8), value, dtype=np.uint16) for value in (100, 101))
        with self.assertRaisesRegex(RuntimeError, "No camera frames"):
            self.capture()
        self.assertEqual(list(Path(self.directory.name).glob("*.npy")), [])
        self.assert_cleaned_up()

    def test_camera_error_during_acquisition_is_reported(self):
        self.on_poll = lambda: self.camera.error.emit("Stream disconnected") if self.started else None
        with self.assertRaisesRegex(RuntimeError, "Stream disconnected"):
            self.capture()
        self.assert_cleaned_up()

    def test_success_preserves_depth_marker_and_actual_fps(self):
        self.frames.extend(np.full((8, 8), value, dtype=np.uint16) for value in (999, 1000, 1001))
        preview_path = Path(self.directory.name) / "preview.npy"
        path, actual_fps, count, metadata = self.capture(fps=1600.0, preview_path=preview_path, preview_every=1)
        stack = np.load(path, allow_pickle=False)
        preview = np.load(preview_path, allow_pickle=False)
        self.assertEqual(preview.dtype, np.uint16)
        np.testing.assert_array_equal(preview, np.full((8, 8), 1001, dtype=np.uint16))
        readback = json.loads(preview_path.with_suffix(".json").read_text())
        self.assertEqual(readback["actual_fps"], 77.0)
        self.assertEqual(readback["count"], 2)
        self.assertEqual(readback["roi"]["Width"], 8)
        self.assertEqual(stack.dtype, np.uint16)
        self.assertEqual(stack.shape, (3, 8, 8))
        np.testing.assert_array_equal(stack[:, 0, 0], [1000, 1001, 1])
        self.assertEqual(int(stack[-1].sum()), 1)
        self.assertEqual(count, 2)
        self.assertEqual(actual_fps, 77.0)
        self.assertTrue(metadata["phase_marker_appended"])
        self.assert_cleaned_up()

    def test_timeout_is_inactivity_not_total_recording_duration(self):
        self.frames.extend(np.full((8, 8), value, dtype=np.uint16) for value in range(8))
        _, _, count, _ = self.capture(n_frames=7, stop_after=7, frame_timeout_s=0.25)
        self.assertEqual(count, 7)
        self.assertGreater(self.now, 0.25)
        self.assert_cleaned_up()

    def test_explicit_background_and_provenance_are_frozen_at_capture_start(self):
        active = Path(self.directory.name) / "background_profile.npy"
        source = active.with_name("wide.npy")
        expected = save_active_background(np.full((8, 8), 32), active, source)
        self.frames.extend(np.full((8, 8), value, dtype=np.uint16) for value in (999, 1000, 1001))
        switched = False

        def switch_after_start():
            nonlocal switched
            if self.started and not switched:
                save_active_background(np.full((8, 8), 5), active, active.with_name("narrow.npy"))
                switched = True

        self.on_poll = switch_after_start
        with patch.object(fetch_frames, "_find_background_profile_path", side_effect=AssertionError("Fallback used")):
            path, _, _, metadata = self.capture(
                subtract_background=True, background_profile_path=active,
                background_profile_sha256=expected["background_profile_sha256"],
            )
        np.testing.assert_array_equal(np.load(path)[:2, 0, 0], [968, 969])
        raw_peak = np.load(path.parent / metadata["raw_peak"]["path"])
        np.testing.assert_array_equal(raw_peak, np.full((8, 8), 1001, dtype=np.uint16))
        self.assertEqual(metadata["raw_peak"]["frames"], 2)
        self.assertTrue(switched)
        self.assertTrue(metadata["background_subtracted"])
        self.assertEqual(metadata["background_profile_source_path"], str(source))
        self.assertEqual(metadata["background_profile_sha256"], expected["background_profile_sha256"])
        self.assert_cleaned_up()

    def test_missing_or_changed_requested_background_fails_before_camera_open(self):
        active = Path(self.directory.name) / "background_profile.npy"
        with self.assertRaises(FileNotFoundError):
            self.capture(subtract_background=True, background_profile_path=active)
        save_active_background(np.ones((8, 8)), active)
        with self.assertRaisesRegex(RuntimeError, "Background changed"):
            self.capture(subtract_background=True, background_profile_path=active, background_profile_sha256="old")
        self.controller.open.assert_not_called()

    def test_background_roi_mismatch_fails_without_saving_uncorrected_frames(self):
        active = Path(self.directory.name) / "background_profile.npy"
        save_active_background(np.ones((2, 2)), active)
        self.frames.extend(np.full((8, 8), 1000, dtype=np.uint16) for _ in range(3))
        with self.assertRaisesRegex(RuntimeError, "does not cover the camera ROI"):
            self.capture(subtract_background=True, background_profile_path=active)
        self.assertEqual(list(Path(self.directory.name).glob("frame_stack*.npy")), [])
        self.assert_cleaned_up()

    def test_stop_flag_finishes_a_partial_recording(self):
        self.frames.extend(np.full((8, 8), value, dtype=np.uint16) for value in (100, 101))
        stop_flag = Path(self.directory.name) / "recording.stop"
        def request_stop():
            if self.started and not self.frames:
                stop_flag.write_text("stop")
        self.on_poll = request_stop
        path, _, count, _ = self.capture(stop_flag=stop_flag)
        self.assertEqual(count, 1)
        self.assertTrue(path.exists())
        self.assertFalse(stop_flag.exists())
        self.assert_cleaned_up()

    def test_invalid_timeout_is_rejected_before_opening_camera(self):
        for timeout in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(ValueError, "Frame timeout"):
                    self.capture(frame_timeout_s=timeout)
        self.controller.open.assert_not_called()


class RecordingReloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "capture.npy"
        self.frame = np.tile(np.array([[10, 70], [30, 90]], dtype=np.uint16), (4, 4))
        self.marker = np.zeros_like(self.frame)
        self.marker[0, 1] = 1
        self.stack = np.stack([self.frame, self.frame, self.marker])
        np.save(self.path, self.stack)
        self.player = live_gui.BasicVideoPlayer.__new__(live_gui.BasicVideoPlayer)
        self.player.root = Mock()
        self.player.npy_frames = None
        self.player._start_after_load = Mock()
        self.angle_app = angle_distribution_analysis.AngleDistributionApp.__new__(
            angle_distribution_analysis.AngleDistributionApp
        )
        self.angle_app._fps_mode_var = SimpleNamespace(get=lambda: "Auto")
        self.loaded_arrays = []
        self.addCleanup(self.close_mappings)
        self.prompt = self.enterContext(patch.object(live_gui.simpledialog, "askfloat", return_value=77.0))
        self.errors = self.enterContext(patch.object(live_gui.messagebox, "showerror"))

    def close_mappings(self):
        for array in [self.player.npy_frames, *self.loaded_arrays]:
            while array is not None:
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    mapping.close()
                    break
                array = getattr(array, "base", None)
        self.player.npy_frames = None

    def write_metadata(self, payload):
        self.path.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")

    def test_live_reload_uses_actual_fps_and_excludes_marker(self):
        self.write_metadata({"requested": {"fps": 2000.0}, "actual": {"fps": 1640.0, "phase_marker_appended": True}})
        self.assertTrue(self.player._load_npy_source(str(self.path)))
        self.assertEqual(self.player.source_fps, 1640.0)
        self.assertEqual(self.player.frame_count, 2)
        np.testing.assert_array_equal(self.player.npy_frames, self.stack[:2])
        self.prompt.assert_not_called()
        self.errors.assert_not_called()

    def test_angle_reload_excludes_marker_and_preserves_native_values(self):
        self.write_metadata({"actual": {"fps": 1640.0, "phase_marker_appended": True}})
        frames, has_frames, count, _ = self.angle_app._load_npy(self.path)
        self.loaded_arrays.append(frames)
        self.assertTrue(has_frames)
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(frames, self.stack[:2])
        self.assertEqual(self.angle_app._resolve_fps(self.path, self.frame.shape, False), 1640.0)

    def test_old_stack_uses_explicit_fps_and_legacy_marker_detection(self):
        self.assertTrue(self.player._load_npy_source(str(self.path)))
        self.assertEqual(self.player.frame_count, 2)
        self.assertEqual(self.player.source_fps, 77.0)
        self.prompt.assert_called_once()

    def test_requested_fps_is_not_treated_as_measured_fps(self):
        self.write_metadata({"requested": {"fps": 2000.0}})
        self.assertTrue(self.player._load_npy_source(str(self.path)))
        self.prompt.assert_called_once()
        self.assertEqual(self.player.source_fps, 77.0)

    def test_cancel_fps_prompt_does_not_start_analysis(self):
        self.prompt.return_value = None
        self.assertFalse(self.player._load_npy_source(str(self.path)))
        self.player._start_after_load.assert_not_called()

    def test_angle_auto_mode_does_not_guess_missing_fps(self):
        with self.assertRaisesRegex(RuntimeError, "No recorded FPS"):
            self.angle_app._resolve_fps(self.path, (14, 256), True)
        self.angle_app._fps_mode_var = SimpleNamespace(get=lambda: "Manual")
        self.angle_app._fps_manual_var = SimpleNamespace(get=lambda: "78")
        self.assertEqual(self.angle_app._resolve_fps(self.path, self.frame.shape, False), 78.0)

    def test_explicit_no_marker_preserves_one_hot_measurement(self):
        self.write_metadata({"actual": {"fps": 77.0, "phase_marker_appended": False}})
        self.assertTrue(self.player._load_npy_source(str(self.path)))
        self.assertEqual(self.player.frame_count, 3)

    def test_declared_marker_must_match_the_last_frame(self):
        with self.assertRaisesRegex(ValueError, "last frame"):
            recording_io.strip_phase_marker(self.stack[:2], marker_appended=True)

    def test_marker_removal_is_a_view_and_preserves_phase(self):
        roi = {}
        frames = recording_io.strip_phase_marker(self.stack, roi_meta=roi)
        self.assertTrue(np.shares_memory(frames, self.stack))
        self.assertEqual(roi, {"phase_x": 1, "phase_y": 0})

    def test_fps_metadata_variants_and_invalid_values(self):
        for payload in (
            {"actual_fps": 123.0},
            {"actual": {"timing_snapshot": {"resulting_fps": 123.0}}},
            {"fetch_frames_output": {"actual_fps": 123.0}},
            {"timing": {"fps": 123.0}},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(recording_io.recording_fps([payload]), 123.0)
        for value in (None, True, 0, -1, "nan", "inf"):
            with self.subTest(value=value):
                self.assertIsNone(recording_io.recording_fps([{"actual": {"fps": value}}]))


class WorkerShutdownTests(unittest.TestCase):
    def setUp(self):
        self.player = live_gui.BasicVideoPlayer.__new__(live_gui.BasicVideoPlayer)
        self.player.stop_event = threading.Event()
        self.player.frame_q = queue.Queue()
        self.player.bottom_var = Mock()
        self.player.root = Mock()
        self.player.decode_thread = None
        self.player.recon_thread = None

    def test_unfinished_worker_retains_stop_signal_resources_and_reference(self):
        worker = Mock()
        worker.is_alive.return_value = True
        self.player.decode_thread = worker
        frame = object()
        self.player.frame_q.put(frame)
        self.assertFalse(self.player._stop_workers())
        self.assertTrue(self.player.stop_event.is_set())
        self.assertIs(self.player.decode_thread, worker)
        self.assertIs(self.player.frame_q.get_nowait(), frame)
        worker.is_alive.return_value = False
        self.assertTrue(self.player._stop_workers())
        self.assertIsNone(self.player.decode_thread)

    def test_cooperative_workers_exit_and_queue_is_drained(self):
        workers = [threading.Thread(target=self.player.stop_event.wait, args=(1.0,)) for _ in range(2)]
        for worker in workers:
            worker.start()
            self.addCleanup(worker.join, 1.0)
        self.addCleanup(self.player.stop_event.set)
        self.player.decode_thread, self.player.recon_thread = workers
        self.player.frame_q.put(object())
        self.assertTrue(self.player._stop_workers())
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.assertTrue(self.player.stop_event.is_set())
        self.assertTrue(self.player.frame_q.empty())
        self.assertIsNone(self.player.decode_thread)
        self.assertIsNone(self.player.recon_thread)

    def test_close_does_not_reset_or_release_a_source_still_in_use(self):
        self.player._stop_workers = Mock(return_value=False)
        self.player._clear_all_caches = Mock()
        self.player.cap = Mock()
        frames = np.ones((2, 8, 8), dtype=np.uint16)
        self.player.npy_frames = frames
        self.assertFalse(self.player._close_video())
        self.player._clear_all_caches.assert_not_called()
        self.player.cap.release.assert_not_called()
        self.assertIs(self.player.npy_frames, frames)

    def test_open_does_not_replace_source_until_workers_stop(self):
        self.player._close_video = Mock(return_value=False)
        self.player._load_source = Mock(return_value=True)
        with patch.object(live_gui.filedialog, "askopenfilename", return_value="next.npy"):
            self.player.open_video()
            self.player._load_source.assert_not_called()
            self.player._close_video.return_value = True
            self.player.open_video()
        self.player._load_source.assert_called_once_with("next.npy")

    def test_window_stays_alive_if_analysis_has_not_stopped(self):
        self.player._stop_live_intensity_analysis = Mock()
        self.player._stop_live_feed = Mock()
        self.player._stop_spotrec = Mock()
        self.player._stop_spotrec_preview_loop = Mock()
        self.player._close_video = Mock(return_value=False)
        self.player.on_close()
        self.player.root.destroy.assert_not_called()
        self.player._close_video.return_value = True
        self.player.on_close()
        self.player.root.destroy.assert_called_once()

    def test_cancelled_analysis_does_not_publish_completion(self):
        self.player.stop_event.set()
        self.player._ui_call = Mock()
        self.player._init_spot_analysis = Mock()
        self.player._recon_worker((8, 8))
        self.player._ui_call.assert_not_called()
        self.player._init_spot_analysis.assert_not_called()


if __name__ == "__main__":
    unittest.main()
