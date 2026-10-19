# Retired Stationary rods workflow

Reference preserved on 17 October 2026. The hidden GUI tab, automatic candidate
refreshes and separate selected/batch capture routes have been removed. No
experimental recordings were removed or rewritten.

## What to use now

1. Use **Spot detection → Intensity** to find bright structures, including rods
   with little measured anisotropy variation. Time variation can miss such rods.
2. Inspect the crop, X/Y scatter and individual-frame angle traces. The small
   summary beside X/Y gives mean r, r SD and the X/Y percentile spans.
3. Use **Spot recording** for acquisition and its time traces, spectra and MSD
   diagnostics. New recordings save under `spots/`.
4. Use offline analysis for comparing populations, selecting stable candidates
   or testing thresholds. Do not treat a narrow X/Y cloud as proof of a rod,
   a locked hinge, or a particular physical orientation.

The old crop, X/Y and phi plots duplicate existing inspection. Its separate
one-second/batch acquisition controls add another camera-ownership path without
providing a new measurement. Neither is carried into Spot detection.
The manual-rotation prototype's magnifier-capture button also called this retired
path and has been removed; its separate box/protractor tools were not migrated
or validated as part of this cleanup.

## Historical selection rule (not a recommended detector)

The final hidden implementation used existing detected centres and X/Y time
series when available, before the later motion/shape filters. Otherwise it used
brightness seeds: Gaussian sigma 1 pixel, the 92nd image percentile, 3×3 opening,
connected components of at least 2 pixels, and a brightest-pixel fallback with
minimum separation half the spot-window width. Fallback seeds excluded the edge
and were capped at 300. The existing-series path was not capped by that limit.

Candidates had to satisfy all of these defaults:

| Quantity | Old criterion |
| --- | --- |
| Local brightness | Mean of a 7×7 patch at least 20 on the working 0–255 grayscale frame |
| Time-series length | At least 8 samples |
| Mean radius | Mean of `sqrt(X² + Y²)` at least 0.35 |
| Anisotropy spread | `max(p86(X) − p14(X), p86(Y) − p14(Y))` at most 0.12 |

Survivors were sorted by decreasing brightness, then decreasing mean radius,
then increasing spread. Brightness came from the available reference frame,
with that path's background/display conversion; it was not a calibrated photon
threshold. The fallback reduction also used grayscale frames. These are reasons
to preserve this as historical documentation rather than another live detector.

The radius cutoff preferentially removes low-r/low-recovered-theta candidates.
It therefore cannot be used to investigate their prevalence without introducing
selection bias. A small X/Y spread measures anisotropy stability, not positional
stability: the old code did not independently verify that a rod stayed still.
Background dilution can make a trajectory small; constant-radius azimuthal
rotation can make it large. None of these criteria identifies hinge attachment.

## Reusable statistic

`polarcam.live.recording_diagnostics.xy_summary(xy)` accepts an N×2 array of
individual X/Y samples and returns mean/SD/min/max of radius, full coordinate
ranges, and the same 14th–86th percentile spans. It imposes no r threshold and
does not recover or average theta. Nonfinite pairs are omitted, with both total
and finite counts reported; an empty valid set returns null metrics. Radius SD
uses the population convention (`ddof=0`). Noise is not subtracted.

This helper supplies the Spot detection summary and the `xy_series_summary`
metadata in new spot recordings. Historical field names remain, including
`motion_max_axis_range`, which actually stores the largest **percentile span**.
New metadata adds `n_valid`; missing metrics serialize as JSON null. Ordinary
finite-series calculations retain the old definitions.

Legacy `stationary/rod_x…_y…/` folders and their `capture_maxfps_15x15.npy`, JSON,
and other companion files are retained. The old filename alone does not establish
the actual ROI size or FPS: use its acquisition metadata. The shared ROI/parity,
background, saturation and angle-recovery code remains in the active workflows.
