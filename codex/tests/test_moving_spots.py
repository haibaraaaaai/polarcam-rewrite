import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from polarcam.live import moving_spots as moving, intensity_spots
from polarcam.live.acquisition_helpers import moving_clipping_source, save_raw_peak


def movie(count=16, moving_sample=True):
    """Polarizer mosaic with translated sample spots and fixed optical texture."""
    rng = np.random.default_rng(19)
    h, w = 256, 320
    yy, xx = np.indices((h, w))
    centers = np.array([(x, y) for y in (42, 86, 130, 174) for x in (40, 85, 130, 175, 220)])
    centers = centers+rng.uniform(-5, 5, centers.shape)
    strengths = rng.uniform(500, 1100, len(centers))
    factors = np.array([[.7, 1.15], [.85, 1.3]])
    mosaic = np.tile(factors, (h//2, w//2))
    bg = 60+20*np.sin(xx/13)*np.cos(yy/17)
    bg += 450*np.exp(-((xx-283)**2+(yy-200)**2)/12)
    pose = np.column_stack((np.arange(count)*1.8, np.arange(count)*.9)) if moving_sample else np.zeros((count, 2))
    frames = []
    for shift in pose:
        signal = np.zeros((h, w))
        for (x, y), strength in zip(centers+shift, strengths):
            signal += strength*np.exp(-((xx-x)**2+(yy-y)**2)/(2*2.1**2))
        frames.append(np.rint(np.maximum(0, signal*mosaic+bg+rng.normal(0, .4, (h, w)))).astype(np.uint16))
    return np.asarray(frames), centers, pose


class MovingSpotTests(unittest.TestCase):
    def test_translation_tracks_and_original_pixel_extraction(self):
        frames, centers, truth = movie()
        result = moving.analyze(lambda i: frames[i], len(frames), frames.shape[1:],
                                raw_at=lambda i: frames[i], raw_verified=True, origin=(1, 3))
        self.assertTrue(result['reliable'], result['message'])
        np.testing.assert_allclose(result['pose'], truth, atol=3.)
        self.assertGreaterEqual(len(result['selected_indices']), 16)
        recovered = result['centers'][result['selected_indices']]
        distance = np.linalg.norm(recovered[:, None]-centers[None], axis=-1).min(axis=1)
        self.assertLess(distance.max(), 4)
        # The stationary bright optical feature must not become a sample track.
        self.assertTrue((np.linalg.norm(recovered-[283, 200], axis=1) > 15).all())
        for fi in (0, 7, 15):
            bounds, ok = moving.tracked_bounds(result['centers'], result['pose'][fi], 18, frames.shape[1:])
            expected = intensity_spots.channel_means(frames[fi], bounds[ok], origin=(1, 3))
            np.testing.assert_array_equal(result['channels'][fi, ok], expected)
        np.testing.assert_array_equal(frames, movie()[0])  # Input untouched.

    def test_fixed_movie_and_blank_movie_do_not_produce_population_statistics(self):
        for frames in (movie(moving_sample=False)[0], np.zeros((6, 64, 64), np.uint16)):
            result = moving.analyze(lambda i: frames[i], len(frames), frames.shape[1:])
            self.assertFalse(result['reliable'])
            self.assertEqual(len(result['selected_indices']), 0)
            self.assertIn('No orientation statistics', result['message'])

    def test_wrong_stage_path_loses_recurrence(self):
        frames, _, _ = movie()
        detections = [moving.peaks(moving.dog(moving.cells(f)), 1) for f in frames]
        pose = np.column_stack((np.arange(len(frames))*1.8, np.arange(len(frames))*.9))
        _, good, _ = moving.link(detections, pose, frames.shape[1:], moving.Settings())
        wrong = pose.copy()
        wrong[::2] += [100, -70]
        _, bad, _ = moving.link(detections, wrong, frames.shape[1:], moving.Settings())
        self.assertGreater(np.sum(np.isfinite(good).sum(axis=0) >= 12),
                           np.sum(np.isfinite(bad).sum(axis=0) >= 12))

    def test_one_detection_cannot_support_two_tracks(self):
        pairs = moving.matches(np.array([[1., 1.], [2., 1.]]), np.array([[1.4, 1.]]), np.zeros(2), 6)
        self.assertEqual(len(pairs), 1)

    def test_saturation_uses_the_tracked_aperture_at_the_correct_frame(self):
        frames, _, _ = movie()
        result = moving.analyze(lambda i: frames[i], len(frames), frames.shape[1:], raw_at=lambda i: frames[i], raw_verified=True)
        index = result['selected_indices'][0]
        raw = frames.copy()
        x, y = np.rint(result['centers'][index]+result['pose'][8]).astype(int)
        raw[8, y, x] = 4095
        rerun = moving.analyze(lambda i: frames[i], len(frames), frames.shape[1:], raw_at=lambda i: raw[i], raw_verified=True)
        self.assertTrue(rerun['tracks'][index]['clipped'])
        self.assertNotIn(index, rerun['selected_indices'])
        # A raw saturation elsewhere in time/space must not veto this track.
        raw = frames.copy()
        raw[0, y+10, x+10] = 4095
        rerun = moving.analyze(lambda i: frames[i], len(frames), frames.shape[1:], raw_at=lambda i: raw[i], raw_verified=True)
        self.assertFalse(rerun['tracks'][index]['clipped'])

    def test_cancel_and_bad_input(self):
        with self.assertRaises(moving.Cancelled):
            moving.analyze(lambda i: np.ones((64, 64)), 8, (64, 64), stopped=lambda: True)
        with self.assertRaisesRegex(ValueError, 'at least'):
            moving.analyze(lambda i: np.ones((64, 64)), 1, (64, 64))
        with self.assertRaises(ValueError):
            moving.Settings(k=np.nan).validate()

    def test_optional_missed_frame_contrast_rejects_a_track_with_a_dark_gap(self):
        frames, centers, pose = movie()
        x, y = np.rint(centers[0]+pose[8]).astype(int)
        frames[8, y-6:y+7, x-6:x+7] = 0
        loose = moving.analyze(lambda i: frames[i], len(frames), frames.shape[1:])
        strict = moving.analyze(lambda i: frames[i], len(frames), frames.shape[1:],
                                moving.Settings(require_positive=True))
        self.assertTrue(strict['reliable'])
        j = np.argmin(np.linalg.norm(loose['centers']-centers[0], axis=1))
        self.assertIn(j, loose['selected_indices'])
        self.assertLess(loose['tracks'][j]['positive_fraction'], 1.)
        self.assertNotIn(j, strict['selected_indices'])
        self.assertIn('missed-frame contrast', strict['tracks'][j]['reasons'])

    def test_clipping_evidence_uses_exact_background_then_conservative_raw_map(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'movie.npy'
            bg_path = Path(directory)/'background.npy'
            background = np.full((8, 8), 150, np.uint16)
            np.save(bg_path, background)
            saved = np.full((3, 8, 8), 10, np.uint16)
            saved[1, 4, 4] = 3945  # Saturated raw value 4095 after adding BG.
            saved[2, 4, 4] = 0
            raw = saved.astype(float)+background
            peak = saved.max(axis=0)
            diagnostic = save_raw_peak(path, raw.max(axis=0).astype(np.uint16), 3)
            metadata = {'background': {'background_subtracted': True,
                'background_profile_path': str(bg_path),
                'background_profile_sha256': hashlib.sha256(bg_path.read_bytes()).hexdigest()},
                'actual': {'raw_peak': diagnostic}}
            at, raw_peak, scale, verified, label = moving_clipping_source(
                path, metadata, lambda i: saved[i], peak, 3)
            self.assertTrue(verified)
            self.assertIsNone(raw_peak)
            self.assertEqual(at(1)[4, 4], scale)
            self.assertEqual(at(0)[4, 4], 160)
            self.assertEqual(at(2)[4, 4], 150)  # Upper bound at zero-clipped pixel.
            np.testing.assert_array_equal(at(1), raw[1])
            self.assertIn('per frame', label)
            metadata['background']['background_profile_sha256'] = '0'*64
            at, raw_peak, _, verified, label = moving_clipping_source(
                path, metadata, lambda i: saved[i], peak, 3)
            self.assertTrue(verified)
            self.assertIsNone(at)
            self.assertEqual(raw_peak[4, 4], 4095)
            self.assertIn('may over-exclude', label)
            at, raw_peak, _, verified, label = moving_clipping_source(
                path, {}, lambda i: saved[i], peak, 3)
            self.assertFalse(verified)
            self.assertIsNone(at)
            self.assertIsNone(raw_peak)
            self.assertIn('raw clipping unknown', label)


if __name__ == '__main__':
    unittest.main()
