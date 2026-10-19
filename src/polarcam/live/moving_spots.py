"""Experimental common-translation detection; original mosaic pixels for angles.

No camera or GUI dependencies. Repeated file passes keep image memory bounded.
The temporal minimum is used ONLY to suppress fixed features for registration.
Detection and extraction use the supplied saved frames without further BG changes.
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from .intensity_spots import channel_means

MODE_NAME = 'Moving sample (experimental)'


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    k: float = 1.0
    min_frames: int = 5
    tolerance: float = 6.0
    require_positive: bool = False
    window: int = 18

    def validate(self):
        if not np.isfinite(self.k) or self.k < 0:
            raise ValueError('DoG k must be finite and nonnegative.')
        if self.min_frames < 2:
            raise ValueError('Require detections in at least two frames.')
        if not np.isfinite(self.tolerance) or not 1 <= self.tolerance <= 10:
            raise ValueError('Matching tolerance must be 1–10 sensor pixels.')
        if self.window < 2 or self.window % 2:
            raise ValueError('Extraction window must be positive and even.')


def cells(frame):
    a = np.asarray(frame, dtype=np.float32)
    if a.ndim != 2 or min(a.shape) < 32 or any(d % 2 for d in a.shape):
        raise ValueError('Moving sample requires even-sized grayscale frames at least 32×32.')
    if not np.isfinite(a).all():
        raise ValueError('Moving-sample images must contain only finite pixels.')
    return (a[::2, ::2]+a[1::2, ::2]+a[::2, 1::2]+a[1::2, 1::2])*.25


def dog(image):
    return (cv2.GaussianBlur(image, (0, 0), .5, borderType=cv2.BORDER_REPLICATE)
            - cv2.GaussianBlur(image, (0, 0), 3., borderType=cv2.BORDER_REPLICATE))


def peaks(filtered, k):
    mean, sd = float(filtered.mean()), float(filtered.std())
    if sd <= 1e-10:
        return np.empty((0, 3))
    above = (filtered > max(0., mean+k*sd)).astype(np.float32)
    count = cv2.boxFilter(above, -1, (3, 3), normalize=False)
    maxima = filtered == maximum_filter(filtered, size=7, mode='nearest')
    y, x = np.where(maxima & (above > 0) & (count >= 3))
    ok = (x >= 6) & (y >= 6) & (x < filtered.shape[1]-6) & (y < filtered.shape[0]-6)
    y, x = y[ok], x[ok]
    if len(x) > 20000:
        raise ValueError('Over 20,000 peaks in a frame. Increase DoG k or crop the input.')
    return np.column_stack((2*x+.5, 2*y+.5, (filtered[y, x]-mean)/sd))


def matches(a, b, shift, radius):
    """Mutual nearest neighbours: each detection can support only one match."""
    if not len(a) or not len(b):
        return np.empty((0, 2), dtype=int)
    distance, j = cKDTree(b).query(a+shift)
    _, reverse = cKDTree(a+shift).query(b)
    keep = (distance <= radius) & (reverse[j] == np.arange(len(a)))
    return np.column_stack((np.flatnonzero(keep), j[keep]))


def translation(a, b, pa, pb, radius):
    # Independent strong peaks verify the image-registration hypothesis.
    aa, bb = np.maximum(a, 0), np.maximum(b, 0)
    aa = np.minimum(aa, max(1., float(np.percentile(aa, 99.9))))
    bb = np.minimum(bb, max(1., float(np.percentile(bb, 99.9))))
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(aa, bb, window)
    shift = 2*np.asarray(shift)
    pairs = matches(pa, pb, shift, radius)
    for _ in range(2):
        if len(pairs) < 3:
            break
        offsets = pb[pairs[:, 1]]-pa[pairs[:, 0]]
        median = np.median(offsets, axis=0)
        inliers = np.linalg.norm(offsets-median, axis=1) <= min(4., radius)
        shift = np.mean(offsets[inliers], axis=0) if inliers.any() else median
        pairs = matches(pa, pb, shift, radius)
    errors = np.linalg.norm(pb[pairs[:, 1]]-pa[pairs[:, 0]]-shift, axis=1)
    residual = float(np.median(errors)) if len(errors) else None
    fraction = len(pairs)/max(1, min(len(pa), len(pb)))
    supported = (np.isfinite(shift).all() and np.isfinite(response) and response >= .03
                 and len(pairs) >= 8 and fraction >= .12
                 and residual is not None and residual <= min(4., radius))
    return dict(dx=float(shift[0]) if np.isfinite(shift[0]) else 0.,
                dy=float(shift[1]) if np.isfinite(shift[1]) else 0.,
                response=float(response) if np.isfinite(response) else 0.,
                matches=len(pairs), fraction=fraction, error=residual, supported=bool(supported))


def link(detections, pose, shape, cfg, check=lambda: None):
    """Locate repeated sample-coordinate peaks, then assign mutually unique hits."""
    h, w = shape
    references = [d[:, :2]-p for d, p in zip(detections, pose)]
    votes = np.zeros((h//2, w//2), np.float32)
    for points in references:
        check()
        grid = np.rint((points-.5)/2).astype(int)
        ok = ((grid >= 0).all(axis=1) & (grid[:, 0] < w//2) & (grid[:, 1] < h//2))
        np.add.at(votes, (grid[ok, 1], grid[ok, 0]), 1)
    votes = cv2.GaussianBlur(votes, (0, 0), max(.5, cfg.tolerance/4))
    y, x = np.where((votes == maximum_filter(votes, size=7)) & (votes > 0))
    centers = np.column_stack((2*x+.5, 2*y+.5))
    if len(centers) > 20000:
        raise ValueError('Too many track candidates. Increase DoG k or shorten the stack.')
    trees = [cKDTree(a) if len(a) else None for a in references]
    for _ in range(2):
        if len(centers)*len(pose)*16 > 256*1024**2:
            raise ValueError('Track matching exceeds 256 MiB. Increase DoG k or shorten the stack.')
        matched = np.full((len(centers), len(pose), 2), np.nan)
        for fi, (points, tree) in enumerate(zip(references, trees)):
            check()
            if tree is None or not len(centers):
                continue
            distance, j = tree.query(centers)
            ok = distance <= cfg.tolerance
            matched[ok, fi] = points[j[ok]]
        counts = np.isfinite(matched[..., 0]).sum(axis=1)
        enough = counts >= 2
        centers = np.nanmedian(matched[enough], axis=1)
    # Suppress duplicate hypotheses before enforcing one detection per track/frame.
    kept = []
    for i in np.argsort(-counts[enough], kind='stable'):
        center = centers[i]
        if not kept or np.min(np.linalg.norm(np.asarray(kept)-center, axis=1)) >= 2*cfg.tolerance:
            kept.append(center)
    centers = np.asarray(kept).reshape(-1, 2)
    errors = np.full((len(pose), len(centers)), np.nan)
    observed = np.full((len(pose), len(centers), 2), np.nan)
    for fi, points in enumerate(references):
        check()
        pairs = matches(centers, points, np.zeros(2), cfg.tolerance)
        if len(pairs):
            errors[fi, pairs[:, 0]] = np.linalg.norm(points[pairs[:, 1]]-centers[pairs[:, 0]], axis=1)
            observed[fi, pairs[:, 0]] = points[pairs[:, 1]]+pose[fi]
    return centers, errors, observed


def tracked_bounds(centers, shift, window, shape):
    xy = np.rint(centers+shift).astype(int)-window//2
    bounds = np.column_stack((xy[:, 0], xy[:, 0]+window, xy[:, 1], xy[:, 1]+window))
    ok = ((bounds[:, 0] >= 0) & (bounds[:, 2] >= 0)
          & (bounds[:, 1] <= shape[1]) & (bounds[:, 3] <= shape[0]))
    return bounds, ok


def analyze(frame_at, count, shape, cfg=Settings(), *, origin=(0, 0),
            raw_at=None, raw_peak=None, full_scale=4095., raw_verified=False,
            clipping_source='Saved pixels only; raw clipping unknown',
            progress=lambda text: None, stopped=lambda: False):
    cfg.validate()
    if count < cfg.min_frames:
        raise ValueError(f'Need at least {cfg.min_frames} frames; this stack has {count}.')

    def check():
        if stopped():
            raise Cancelled()

    floor = None
    for fi in range(count):
        check()
        cell = cells(frame_at(fi))
        floor = cell.copy() if floor is None else np.minimum(floor, cell)
        progress(f'Registration reference: {fi+1}/{count}')
    pose = np.zeros((count, 2))
    pairs, detections, previous, previous_peaks = [], [], None, None
    anchor_image, anchor_peaks = None, None
    for fi in range(count):
        check()
        cell = cells(frame_at(fi))
        detections.append(peaks(dog(cell), cfg.k))
        moving = dog(np.maximum(cell-floor, 0))
        strong = peaks(moving, max(3., cfg.k))[:, :2]
        if fi:
            pair = translation(previous, moving, previous_peaks, strong, cfg.tolerance)
            pairs.append(pair)
            pose[fi] = pose[fi-1]+[pair['dx'], pair['dy']]
            # Direct checks against frame 1 bound accumulated rounding/drift.
            anchor = translation(anchor_image, moving, anchor_peaks, strong, cfg.tolerance)
            pair['anchor_supported'] = anchor['supported']
            pair['anchor_disagreement'] = None
            if anchor['supported']:
                anchored = np.array([anchor['dx'], anchor['dy']])
                disagreement = float(np.linalg.norm(anchored-pose[fi]))
                pair['anchor_disagreement'] = disagreement
                if disagreement > 2*cfg.tolerance:
                    pair['supported'] = False
                else:
                    pose[fi] = anchored
        else:
            anchor_image, anchor_peaks = moving.copy(), strong.copy()
        previous, previous_peaks = moving, strong
        progress(f'Stage motion / detections: {fi+1}/{count}')
    span = float(np.linalg.norm(np.ptp(pose, axis=0)))
    reliable = all(p['supported'] for p in pairs) and span >= max(12., 2*cfg.tolerance)
    reason = ('Stage path supported.' if reliable else
              f'Unreliable stage motion: {sum(p["supported"] for p in pairs)}/{count-1} supported steps; '
              f'path span {span:.1f} px. Need ≥8 matched peaks per step and ≥{max(12., 2*cfg.tolerance):g} px span. '
              'No orientation statistics produced. Try a clearer, slower-moving or longer capture.')
    result = dict(settings=asdict(cfg), pose=pose, pairs=pairs, reliable=reliable, message=reason,
                  count=count, origin=origin, clipping_source=clipping_source, full_scale=float(full_scale),
                  raw_verified=raw_verified, tracks=[], frame_detections=detections,
                  selected_indices=np.empty(0, dtype=int), centers=np.empty((0, 2)),
                  channels=np.empty((count, 0, 4)), match_errors=np.empty((count, 0)))
    if not reliable:
        return result
    progress('Linking repeated detections…')
    centers, errors, observed = link(detections, pose, shape, cfg, check)
    n = len(centers)
    if count*n*64 > 256*1024**2:
        raise ValueError('Track data exceed 256 MiB. Increase DoG k or use a shorter stack.')
    channels = np.full((count, n, 4), np.nan)
    support = np.zeros((count, n), dtype=bool)
    inside = np.zeros((count, n), dtype=bool)
    peak_values = np.zeros(n)
    for fi in range(count):
        check()
        frame = np.asarray(frame_at(fi))
        bounds, ok = tracked_bounds(centers, pose[fi], cfg.window, shape)
        inside[fi] = ok
        channels[fi, ok] = channel_means(frame, bounds[ok], origin)
        dg = dog(cells(frame))
        for j in np.flatnonzero(ok):
            x, y = (centers[j]+pose[fi]-.5)/2
            support[fi, j] = cv2.getRectSubPix(dg, (1, 1), (float(x), float(y)))[0, 0] > 0
        raw = np.asarray(raw_at(fi)) if raw_at is not None else raw_peak if raw_peak is not None else frame
        for j in np.flatnonzero(ok):
            l, r, t, b = bounds[j]
            peak_values[j] = max(peak_values[j], float(np.max(raw[t:b, l:r])))
        progress(f'Original-pixel extraction: {fi+1}/{count}')
    tracks = []
    for j, center in enumerate(centers):
        hits = np.isfinite(errors[:, j])
        missed = ~hits & inside[:, j]
        positive = float(np.mean(support[missed, j])) if missed.any() else 1.
        matched_span = float(np.linalg.norm(np.ptp(pose[hits], axis=0))) if hits.any() else 0.
        moving_rms = float(np.sqrt(np.mean(errors[hits, j]**2))) if hits.any() else None
        fixed_rms = (float(np.sqrt(np.mean(np.sum((observed[hits, j]-np.mean(observed[hits, j], axis=0))**2, axis=1))))
                     if hits.any() else None)
        reasons = []
        if hits.sum() < cfg.min_frames:
            reasons.append('too few detections')
        if not inside[:, j].all():
            reasons.append('aperture leaves image')
        if matched_span < max(12., 2*cfg.tolerance):
            reasons.append('insufficient matched motion')
        if moving_rms is None or not moving_rms < .75*fixed_rms:
            reasons.append('fixed-position alternative')
        if cfg.require_positive and positive < 1:
            reasons.append('missed-frame contrast')
        if peak_values[j] >= full_scale:
            reasons.append('saturation' if raw_verified else 'saved pixels at limit')
        tracks.append(dict(id=j+1, center=center.tolist(), detections=int(hits.sum()),
                           error=float(np.median(errors[hits, j])) if hits.any() else None,
                           moving_rms=moving_rms, fixed_rms=fixed_rms, matched_span=matched_span,
                           positive_fraction=positive, peak=float(peak_values[j]),
                           clipped=bool(peak_values[j] >= full_scale), reasons=reasons))
    # Avoid counting overlapping extraction apertures twice. Rank eligible tracks
    # by recurrence, then peak brightness; rejected tracks cannot suppress others.
    selected = []
    for j in sorted(range(n), key=lambda j: (-tracks[j]['detections'], -tracks[j]['peak'])):
        track = tracks[j]
        if track['reasons']:
            continue
        if any((np.abs(centers[j]-centers[k]) < cfg.window).all() for k in selected):
            track['reasons'].append('overlapping stronger track')
        else:
            selected.append(j)
    result.update(tracks=tracks, centers=centers, channels=channels, match_errors=errors,
                  observed=observed,
                  selected_indices=np.asarray(selected, dtype=int), inside=inside, positive=support)
    result['message'] = (f'{len(selected)} accepted / {n} candidate tracks; {count-1}/{count-1} supported stage steps. '
                         'Experimental: stage-following features can include debris; dim rods can be missed.')
    return result
