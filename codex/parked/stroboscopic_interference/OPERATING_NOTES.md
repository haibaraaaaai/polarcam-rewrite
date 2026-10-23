# Archived operating notes

**Parked on 22 October 2026. These describe the GUI in commit `d4c7b39`; the stroboscopic button/window are no longer part of the active application.**

See [README](README.md) for offline reuse and restoration, and [LAB_HANDOVER](LAB_HANDOVER.md) for the proposed fitting model.

## Short-exposure stroboscopic test (22 October)

This is a separate experiment from averaging interference within a long exposure.
It samples the repeatable intensity waveform with short exposures and a camera
frame rate different from the drive frequency.

1. In **Live view**, select a rod or background patch with the magnifier.
2. Under **High-speed ROI analyser**, open **Stroboscopic interference test…**.
3. Enter the NI frequency manually. A readout spanning 829.7–830.3 Hz is
   approximately 830 ±0.3 Hz (0.6 Hz peak-to-peak). That range alone cannot
   distinguish counter measurement noise from true drive-frequency variation.
4. Start with **20 µs**, **810 requested FPS** for a drive near 830 Hz. Click
   **Apply / start ROI analyser**. This updates the shared exposure and ROI
   analyser FPS, retaining the selected ROI and gains. Check the actual exposure
   and FPS readback: the camera may clamp either request. Applying these settings
   also changes the exposure used by the other acquisition tabs.
5. Choose **Record test…**, a save location and a short recording (default 2 s).
   Keep the stage, generator, sample and acquisition settings fixed. The file
   saves all recorded raw ROI pixels, without background subtraction or temporal
   averaging, along with camera timestamps, frame IDs, saturation limits,
   integrity flags and settings. Stop test ends only the test; the ROI analyser
   continues running. Stopping the analyser also finalizes the test.
6. Inspect the **0.05 s** blocks using Previous/Next and Replot. Choose the ROI
   mean or the four analyser channels. The left plot shows the full trace; the
   right shows individual exposures and 24 phase-bin means from one block.
   Saturated/incomplete frames remain saved and in the full trace, but are
   excluded from the folded view. Save failures retain the data for retry.
7. Use **Open test…** to inspect the saved NPZ again without a camera. Changing
   the frequency, uncertainty or block controls and pressing Replot affects only
   the displayed reconstruction; the saved acquisition metadata stays unchanged.

The folded coordinate is `360 * frac(f_drive * (t_camera - block_start))`.
Zero phase is arbitrary, and blocks are not aligned or pooled. With a constant
frequency error of ±0.3 Hz, phase error can accumulate by 5.4° across 0.05 s,
10.8° across 0.1 s, and 216° across 2 s. This calculation is an illustrative
drift bound if ±0.3 Hz bounds the actual error; it is not a measured jitter model.
At 830 Hz, a 20 µs exposure itself spans about 6° of drive phase. Temporal
resolution also depends on phase coverage and noise; short exposures collect
far fewer photons than the normal millisecond exposures.

The test uses **IDS `Buffer.Timestamp_ns()`**, copied before the buffer is
returned. SDK timing semantics and timestamp precision still need confirmation
for the lab camera; these are not measured exposure-start or NI-edge times.
Host receipt times are also saved for diagnostics, but are never substituted
for camera timestamps in phase folding. Missing/non-increasing camera timestamps
disable that view. Frame-ID gaps and phase coverage are reported explicitly.
If phase coverage is sparse, change FPS; an integer relation to the drive can
repeatedly sample the same phases even with a high frame rate.

This first version reconstructs **intensity versus estimated drive phase**.
It does not fit optical phase amplitude, infer nanometres of stage travel,
identify the mechanical waveform uniquely, or demonstrate cancellation. Those
require further modelling and sufficiently stable, informative measurements.
Changing timing, gain or ROI during a test stops it before mixing those settings.
The saved NPZ is readable with `numpy.load(path, allow_pickle=False)`;
`metadata_json` describes the acquisition, and `raw_roi` contains each exposure.

