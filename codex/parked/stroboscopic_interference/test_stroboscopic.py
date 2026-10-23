"""Equivalent-time sampling checks, with no camera or Qt required."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from codex.parked.stroboscopic_interference.stroboscopic import StrobeRecording, analyse


def simulated_recording(frequency=830., fps=810., seconds=.2, exposure_us=20.):
    record = StrobeRecording({"drive_hz_manual": frequency}, seconds + 1)
    # Deliberately enormous timestamp epoch; host arrivals are batched/jittered.
    times = np.arange(int(seconds * fps)) / fps
    for i, t in enumerate(times):
        brightness = 800 + 250 * np.sinc(frequency * exposure_us * 1e-6) * np.cos(2 * np.pi * frequency * t)
        frame = np.full((4, 4), round(brightness), dtype=np.uint16)
        packet = {"timestamp_ns": 10**18 + round(t * 1e9), "frame_id": 500 + i,
                  "received_at": 100 + (i // 10) * .02, "incomplete": False}
        record.add(frame, packet, (2, 4), {"timing": {"exposure_us": exposure_us}})
    record.finish("Simulation complete")
    return record


class StroboscopicTests(unittest.TestCase):
    def test_fold_recovers_exposure_integrated_signal_despite_batched_delivery(self):
        recording = simulated_recording()
        r = analyse(recording.arrays(), recording.origin, 830, .3)
        self.assertIsNone(r["fold_error"])
        self.assertAlmostEqual(r["timestamp_fps"], 810, places=3)
        phase = np.deg2rad(r["phase_deg"][r["valid"]])
        expected = 800 + 250 * np.sinc(830 * 20e-6) * np.cos(phase)
        np.testing.assert_allclose(r["signal"][r["valid"], 0], expected, atol=.51)
        self.assertAlmostEqual(r["drift_bound_deg"], 5.4)
        self.assertLess(r["largest_phase_gap_deg"], 15)
        self.assertGreater(np.count_nonzero(r["bin_counts"]), 20)

    def test_synchronous_sampling_has_no_coverage_not_a_flat_waveform(self):
        recording = simulated_recording(fps=830)
        r = analyse(recording.arrays(), recording.origin, 830, .3)
        self.assertGreater(r["largest_phase_gap_deg"], 359)
        self.assertLessEqual(np.count_nonzero(r["bin_counts"]), 2)

    def test_missing_duplicate_or_reversed_device_times_disable_fold(self):
        for case in ("missing", "duplicate", "reverse"):
            data = simulated_recording().arrays()
            if case == "missing":
                data["timestamp_valid"][4] = False
            else:
                data["timestamp_ns"][4] = data["timestamp_ns"][3] - (0 if case == "duplicate" else 100)
            r = analyse(data, (2, 4), 830, .3)
            self.assertIn("disabled", r["fold_error"])
            self.assertNotIn("phase_deg", r)

    def test_saturated_and_incomplete_excluded_but_original_data_retained(self):
        data = simulated_recording().arrays()
        data["raw_roi"][3, 0, 0] = 4095
        data["incomplete"][4] = 1
        data["frame_id"][5:] += 2
        before = data["raw_roi"].copy()
        r = analyse(data, (2, 4), 830, .3)
        self.assertEqual(r["id_jumps"], 1)
        self.assertEqual(int(r["saturated"].sum()), 1)
        self.assertEqual(int(r["incomplete"].sum()), 1)
        self.assertFalse(r["valid"][3])
        self.assertFalse(r["valid"][4])
        np.testing.assert_array_equal(data["raw_roi"], before)
        self.assertAlmostEqual(r["time_s"][5], 5 / 810, places=8)

    def test_block_does_not_pool_long_recording_and_parity_is_preserved(self):
        data = simulated_recording().arrays()
        data["raw_roi"][:, 1::2, 1::2] = 1234
        r = analyse(data, (2, 4), 830, .3, .05, 2)
        self.assertTrue(np.all(r["time_s"][r["selected"]] >= .1))
        self.assertTrue(np.all(r["time_s"][r["selected"]] < .15))
        np.testing.assert_allclose(r["signal"][:, 1], 1234)
        # Change sensor-origin parity: the same physical subgrid becomes I90.
        shifted = analyse(data, (3, 5), 830, .3)
        np.testing.assert_allclose(shifted["signal"][:, 2], 1234)

    def test_setting_change_stops_before_mixing_and_save_roundtrips_without_pickle(self):
        recording = simulated_recording()
        recording.active = True
        count = len(recording.frames)
        recording.add(np.ones((4, 4), dtype=np.uint16), recording.packets[-1], (2, 4), {"timing": {"exposure_us": 200}})
        self.assertFalse(recording.active)
        self.assertEqual(len(recording.frames), count)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.npz"
            recording.save(path)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(saved["timestamp_ns"][0], 10**18)
                self.assertEqual(saved["timestamp_ns"].dtype, np.uint64)
                np.testing.assert_array_equal(saved["raw_roi"], np.stack(recording.frames))
                self.assertIn("changed", json.loads(str(saved["metadata_json"]))["stop_reason"])

    def test_sdk_metadata_missing_methods_do_not_fake_a_timestamp(self):
        from polarcam.live.backend.ids_backend import buffer_metadata
        packet = buffer_metadata(object(), 42.)
        self.assertIsNone(packet["timestamp_ns"])
        self.assertIsNone(packet["frame_id"])
        self.assertEqual(packet["received_at"], 42.)


if __name__ == "__main__":
    unittest.main()
