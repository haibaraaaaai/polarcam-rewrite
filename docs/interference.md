# Interference tuning: physics, metrics, and workflow

For the next lab session and the proposed offline fitting work, see the
[lab Codex handover](../INTERFERENCE_LAB_HANDOVER.md).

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

## Live-camera crash follow-up (21 October)

Both crashes recorded in `log.md` are native `PyEval_RestoreThread` failures,
once during gain setup and once during acquisition startup. Live view and the
ROI analyser now run Qt and IDS in a separate process from Tk; the earlier
restricted Qt event pump was insufficient. A camera-process failure stops the
affected view/analyser and shows the diagnostic log path in the status/terminal.
Logs are in `%TEMP%/polarcam-camera/`. Restarting starts a fresh camera process.
The camera-free regression tests pass; retest live view, ROI analyser, gain and
exposure changes, and Stop/Start on the lab camera before relying on the fix.
Existing analyser/diagnostic time traces retain worker receipt times. The newer
stroboscopic test additionally uses the SDK camera timestamps described above.

## 21 October update: match exposure to the drive before tuning amplitude

The first target is **one complete drive cycle per actual exposure**:
`f_drive * T_exposure = 1`. Match the generator to the camera's hardware
`ExposureTime` readback, not to the requested exposure or the frame rate.
The camera backend already reads exposure and its supported increment; its
setter rounds/clamps a request to supported values.

| Actual exposure | One-cycle drive frequency |
| --- | --- |
| 1200.000 us | 833.333333 Hz |
| 1204.819277 us | 830.000000 Hz |
| 1250.000 us | 800.000000 Hz |
| 600.000 us | 1666.666667 Hz |

The last row is arithmetic, not a recommendation to drive the existing stage
at 1667 Hz. Hugh's handover identifies a useful loaded-stage resonance near
830 Hz. Start with the full-cycle, roughly 1.2 ms case.

In **Live view > High-speed ROI analyser > Exposure / drive timing**, enter the
generator frequency manually. The panel shows actual camera exposure, the
one-cycle target frequency, cycles/exposure, signed percent mismatch and
exposure-minus-period in microseconds. Positive error means the exposure is
longer than one cycle. The panel is passive: it neither measures nor controls
the generator, and its decimal places do not establish hardware accuracy.
No cancellation pass/fail is inferred. It withholds the calculation without
recent analyser frames or a valid exposure readback, and clears it on Stop.
The entered frequency is in-session only and is not recording metadata.

### Hardware identified from the 21 October photographs

The generator is a **Thurlby Thandar Instruments TG120**. Its front-panel
**AUX OUT** supplies TTL pulses at the same frequency as **MAIN OUT**, which
drives the PI stage controller. Use a TTL-compatible frequency counter or
oscilloscope frequency/period measurement on AUX OUT, leaving the MAIN OUT
connection in place. Use a high-impedance measurement input appropriate for
TTL; the MAIN OUT's 50-ohm specification is not a requirement to terminate
AUX OUT in 50 ohms. The TG120 frequency dial is specified only to typically
5% of full scale, so its markings cannot establish an accurate frequency.
The external instrument supplies the readout and determines its uncertainty.
Monitor stability across the intended acquisition, not just one reading.

The left PI module is labelled **E-509.C3** and has a **SENSOR MONITOR** socket.
That is the candidate for measuring sensor-reported stage displacement and
its waveform. The E-509 manual explicitly distinguishes the older Cx connector
from the CxA connector; do not assume the current C3A breakout/pinout fits it.
Verify the old-model cable, channel mapping, calibration and monitor bandwidth
before use. The generator's AUX signal measures electrical timing; the sensor
monitor measures the sensor location's motion and does not by itself establish
the slide's optical displacement. PZT amplifier outputs are not monitor outputs.

Sources: [TG120 manual, specification and operation](https://resources.aimtti.com/manuals/TG120_Instruction_Manual-Iss10.pdf),
and [PI E-509 manual, front-panel versions and sensor monitor](https://www.artisantg.com/info/Physik_Instrumente_E_509_K039_Manual_2015715112654.pdf).

### Actual exposure in the available lab files

All four sidecars in `data/test_data_10.12` (two frame stacks and two backgrounds)
request 1.2 ms but report **1194.270270 us**. Their exposure minimum is
20.216216 us and increment is 6.486486 us. The existing backend's floor-to-grid
operation reproduces this readback from a 1200 us request. This is a known
software quantization effect, not evidence of unexplained camera drift.

For that particular readback, the one-cycle frequency is **837.331402 Hz**.
At an assumed 830 Hz it would span 0.991244324 cycles (0.875568% short); the
generator frequency was not recorded, so this is a conditional calculation.
These are historical full-field settings, not a prediction for the current ROI
mode. Re-read exposure in each mode and after setting changes. The acquisition
rounding policy is unchanged; use measured/read-back values for matching.

### Choice of calibration sample

Electrical frequency measurement at AUX OUT does not require a particular
sample. For stage response and optical cancellation, begin with a clean test
sample containing sparse immobilized rods, prepared and mounted like the
intended experiment: same slide/coverslip arrangement, holder and clamping,
liquid and immersion conditions. This is a controlled way to identify the
rod/background interference while retaining representative mechanical loading.
A bare coverslip without rods is not a direct test of rod-background interference.

A reused dirty surface can support a preliminary check if isolated fixed rods
remain visible, but debris and additional scattering make the interpretation
less specific. Once a working setting is found, recheck cancellation on the
actual experimental sample, with the same acquisition mode, before recording
its background. Changing the sample or mounting can change the loaded response;
the clean calibration does not certify a later mounting. Do not infer that all
residual structure on a dirty sample must be an exposure-frequency error.

### First lab test

1. Use immobilized rods, background subtraction off, fixed gain and illumination,
   and an unclipped ROI on a rod with visible interference when mean Z is moved.
   Keep the mounted slide and stage screws unchanged during the test.
2. Start near the previously usable drive frequency (~830 Hz), using a modest
   fixed drive amplitude. Set exposure near `1000 / f_drive` ms, apply it, then
   read the actual exposure. Either fine-adjust the generator to the panel's
   `1e6 / exposure_us` target or choose the closest supported exposure and
   adjust the generator afterwards. Leave frequency fixed for amplitude trials.
3. Use a frame rate comfortably below the exposure limit, for example request
   700 fps if the camera supports it. Frame spacing need not equal the drive
   period. Recheck the actual exposure after changes to acquisition mode or ROI.
4. If an oscilloscope is available, compare the generator sync/drive period
   with a camera exposure-active output on the same scope timebase, where
   the camera model supports this. Confirm the output represents the sensor
   exposure (global/rolling shutter semantics and I/O delays are model dependent).
   Measure the exposure width and drive period, not the interval between frames.
   Check their ratio and stability over the intended recording duration. A
   practical initial target is mismatch below 0.1% (~1.2 us at 1.2 ms); this is
   an engineering target, not a guarantee of a particular optical suppression.
5. Without a scope, the arithmetic is a nominal match. For an optical cross-check,
   hold generator frequency and amplitude fixed and bracket one period by
   exposures of about 0.9, 1.0 and 1.1 periods. Repeat at several fixed mean-Z
   positions and two noncommensurate frame rates (e.g. actual rates near 700 and
   730 fps for an 830 Hz drive). At the full-period point the drive-related
   variation between frames should decrease even before amplitude is optimal.
   Inspect individual polarization channels as well as intensity/X/Y: channel
   interference can cancel in the total. Compare relative fluctuations and
   drive-off noise controls, since changing exposure changes photon counts.
   A quiet trace at one phase or one frame rate is inconclusive. No clear
   minimum means this test has not established timing; use electrical timing
   or a better resolved optical measurement rather than declaring a match.
6. Then keep the timing fixed and tune amplitude while slowly varying mean Z.
   Check several rods and positions. A constant intensity at fixed Z only
   establishes temporal stability; a residual static interference bias can remain.

### Why this separates timing from amplitude

For a periodic phase modulation `psi(t)`, the complex residual in one exposure
is `C = (1/T) integral exp(i*psi(t)) dt`. The interference in channel j is
proportional to `Re(exp(i*phi_j) * C)`. A whole-period exposure makes C independent
of exposure start time, for any repeatable periodic waveform. Amplitude and
waveform determine whether that constant C is zero. The phase-averaging model
assumes rod/background amplitudes remain approximately constant during a cycle.

At a true full-cycle null, a small duration mismatch alone leaves a residual
bounded by `abs(f*T - 1)/(f*T)` of the unsuppressed cross-term amplitude.
Thus exactly 830 Hz with exactly 1200 us gives 0.996 cycles and a bound of
about 0.402%. It is worth correcting, but this rounded pair alone would not
explain a large residual under the ideal model. At 600 us and 830 Hz the
exposure spans only 0.498 cycles: start-phase dependence is a much larger issue.

A forced periodic stage normally follows the drive frequency. A shifted
mechanical resonance changes displacement gain, phase lag and possibly waveform;
it does not by itself change the generator frequency. Find a usable mechanical
response, match exposure to the chosen drive, and recalibrate amplitude if the
loading changes. Triangle **voltage** does not prove triangle **displacement**,
especially near resonance. The ideal triangle null is therefore a guide to
an optical amplitude calibration, not a displacement calibration.

Evidence: Hugh Bowman handover 9 September (full cycle; ~20-fold reported
suppression, weaker at short exposures), supplied manuscript/SI outline (also
describe the half-cycle method), and the current camera backend. The SI's
claim that doubling excursion guarantees cancellation needs the exposure-start
condition: a half-cycle crossing a turning point need not sample phase uniformly.
Numerical integration tests cover both full-cycle averaging and this counterexample.
Hardware timing and optical cancellation remain to be verified on the setup.

Manufacturer references: [IDS exposure setting and sensor-specific increments](https://www.1stvision.com/cameras/IDS/IDS-manuals/en/exposure-time.html),
[IDS global-shutter exposure signals](https://www.1stvision.com/cameras/IDS/IDS-manuals/en/basics-signal-event-global-shutter-sensor.html),
[IDS output-line configuration](https://www.1stvision.com/cameras/IDS/IDS-manuals/en/operate-configure-flash.html),
and [PI waveform bandwidth discussion, printed p. 59](https://www.physikinstrumente.com/fileadmin/user_upload/pi_ceramic/files/catalog_CAT/PI_CAT128E_R3_Piezoelectric_Actuators.pdf).

## 12 October update: use live traces for manual checks

The experimental fixed-Z spectrum panel has been removed from the GUI. It could
measure temporal fluctuations, but could not establish interference cancellation:
a constant interference bias can produce a quiet spectrum. Existing recordings
and offline analyses are retained. Use live intensity and X/Y traces on an
immobilized rod while varying mean Z slightly to inspect residual fringes.

The SI outline describes an approximately 830 Hz triangle drive with doubled
**excursion amplitude**, not doubled frequency, for 0.6 ms exposures. Hugh's
handover recommends one full drive cycle per exposure (~1.2 ms) and explicitly
reports weaker suppression at 0.6 ms. The manuscript contains both descriptions.
Full-cycle integration of an ideal triangle sweep through an integer number of
fringes removes the interference term. Half-cycle exposures crossing a turning
point need not sample phase uniformly: doubling excursion alone does not ensure
zero interference for every camera start time. A real resonant stage may also
depart from the generator's triangle waveform.

Use several mean Z positions for a stronger calibration. The older manual-sweep
method below is retained as historical context, not exposed as a GUI check; its
reduction number is not proof of optical cancellation or immunity to focus and
background changes.

Background add-back for saturation checks restores the static intensity term;
it neither removes the coherent interference cross term nor repairs sensor clipping.

This is the technical reference for the interference metric. For the physical
stage setup and daily operating sequence, use the root
[Polarcam User Manual](../Polarcam%20User%20Manual.docx). The metric's synthetic
checks do not validate suppression on the lab stage. The 10 October camera
control changes have software checks, but are still awaiting lab validation.

This document explains the interference-cancellation step of the APD/Polarcam
nanorod system, why the original span-only tuning number misleads, and how to
interpret the historical sweep-based tuning panel and offline analyser.

---

## 1. What the cancellation does

The excitation laser scatters off a nanorod and also reaches the detector
coherently from parasitic reflections (dominantly objective back-reflection).
The per-channel measured intensity is

    I_j = I_rod,j + b_j + 2 sqrt(I_rod,j * b_j) * cos(delta)

with delta the rod-versus-background optical phase difference. Vibrating the
stage Z with a triangle wave at the stage resonance f0 (~830 Hz) while setting
the camera exposure to one drive cycle (1/f0) turns every recorded frame into
a cycle average. For an ideal triangle sweep with peak-to-peak interference
phase excursion phi0, the cycle average of the interference term is

    2 sqrt(I_rod,j b_j) * sinc(phi0 / 2) * cos(delta_centre),   sinc(x) = sin(x)/x

so:

- sweep **less than one fringe** (peak-to-peak Z excursion below
  lambda / 2n ≈ 240 nm for the He-Ne line in water): a residual remains;
  whether the signal is above or below its interference-free value depends
  on the mean optical phase;
- sweep **exactly one fringe** (phi0 = 2 pi): sinc(π) = 0 — the interference
  term vanishes **for any** delta_centre. This is the null. At the null the
  static Z position stops mattering;
- sweep **between one and two fringes**: sinc changes sign, reversing the
  residual at a given mean phase. A signal dip alone cannot establish that
  the amplitude has passed the null.

Two practical limits:

- The mechanical resonance changes with loading and screw tightness. At fixed
  generator frequency this changes the motion amplitude and waveform. If the
  drive frequency is retuned, the exposure must also be rematched to it.
- Larger amplitude is not better: the rod samples its axial intensity profile
  during the sweep, changing the cycle-averaged rod signal and phase weighting.
  Find the first reproducible optical null; do not assume that an amplitude
  just beyond the ideal one-fringe excursion is optimal.

## 2. Why the raw P98-P2 span is not enough

The panel's original metric is the P98-P2 span of the ROI mean intensity over
the trial window, compared between an oscillation-off reference and a test
amplitude. Two problems, both visible in real recordings
(`intensity_diagnostic_20261001-190946.npz`, 60 s at ~800 fps, medium drive):

1. **Slow drift dominates.** The mean intensity crawled by ~30 DN over the
   minute (all spectral power below ~0.3 Hz), while the span grew from 25 DN
   to 39 DN. A span number therefore mixes the interference residual with
   whatever the focus and illumination were doing during that window. Unless
   the manual Z sweep is repeated identically between reference and test
   windows — the "Comparable Z sweeps" checkbox — the reduction factor is not
   meaningful. The saved schema said as much: "not proof of optical
   cancellation".
2. **No picture.** A span cannot distinguish a genuinely suppressed residual
   from a window where the wobble happened to be small.

## 3. The XY residual metric (new)

The diagnostic recorder already stores the four mosaic channel means
(i0, i90, i45, i135) per frame. From these the anisotropy of the ROI is

    ax = (i0 - i90) / (i0 + i90),   ay = (i45 - i135) / (i45 + i135)

For a static dipole this anisotropy is intensity-independent — drift moves the
background-to-signal ratio only weakly — while the interference cross term
moves it along a residual locus whose size is the residual interference
amplitude. Subtracting a moving average (the detrend) removes the slow drift
and keeps the hand-wobble traversal of the locus. The metrics:

- **XY extent**: P98-P2 box diagonal of the detrended (ax, ay) locus — the
  size of the residual interference arc/loop, in anisotropy units.
- **XY reduction**: reference extent / test extent — the drift-immune
  suppression factor.

Validated on synthetic data with known physics
(`tests/test_interference_metrics.py`):

- the extent traces the sinc curve and vanishes exactly at the one-fringe
  amplitude (phi0 = 2 pi);
- with a 20% slow illumination crawl in the test window, the span reduction
  reads ~5x while the true suppression is >10x — the extent metric holds;
- an under-covered Z sweep produces a shorter arc even at full residual
  amplitude, which is why the locus must be **closed** before the extent is
  read as a suppression number (next section).

## 4. How to run a tuning session

1. Focus the rod, start magnifier analysis (Mode 2), background subtraction
   OFF, oscillation off.
2. Open Interference tuning. Set Window (s) — 5 s is a good default.
3. **Record reference**: while it runs, wobble the stage Z by hand
   back-and-forth through **at least one full fringe** (~240 nm peak-to-peak;
   you can watch the fringes in the live intensity plot). The reference is
   your "oscillation off" baseline; its XY locus is the full-strength
   interference loop.
4. Switch on the signal generator at some amplitude. **Test amplitude** while
   wobbling Z the same way.
5. Read the panel:
   - **Open arc** in the XY plot → the wobble did not cover a full fringe.
     Wiggle Z further; the extent number is not trustworthy yet.
   - **Closed loop, large** → amplitude still far from the null; turn Vp-p up.
   - **Closed loop, small / collapsing to a blob** → close to the null. The
     XY reduction column tells you how many times better than the reference.
   - The extent-per-trial bar chart builds up the measured sinc null curve as
     you sweep amplitudes; the dashed line is the target.
6. The best trial is the smallest closed loop, not merely the largest
   reduction: a tiny arc can look like a tiny extent (see 5 in the plot
   legend note).

Reading the reduction honestly: report it as a ratio against your own
reference, recorded in the same session with the same wobble discipline. The
extents from different sessions are not comparable.

## 5. Offline analysis of diagnostic recordings

The panel's **Record diagnostic** saves a 60-120 s npz with per-frame channel
means. Analyse it without the GUI:

    python -m polarcam.live.interference_npz_analysis RECORDING.npz

or several at once, with `--out DIR`, `--window S`, `--step S`. Outputs
(next to the file unless `--out`): a PNG with the intensity trace (events
marked), the raw and detrended XY loci, sliding span and extent, and a JSON
summary with per-segment statistics and reduction factors. Events marked in
the panel (Record reference / Test amplitude / Mark event) split the recording
into segments automatically — mark an event whenever you change the amplitude.

The offline analyser needs the package importable: run from the repo root with
`PYTHONPATH=src` or with the package installed.

## 6. What changed in the code

- `src/polarcam/live/intensity_tuning.py`
  - `roi_channel_means`: shared mosaic de-multiplexing (matches the
    diagnostic's channel mapping).
  - `anisotropy_series`, `moving_average_residual`, `xy_residual_stats`,
    `compare_xy`: the new metric stack.
  - `IntensityTuner`: trials now record per-sample channel means; completed
    trials carry an `xy` block; test-trial comparisons carry
    `extent_reduction` / `extent_relative_reduction` / `xy_target_reached`.
    A trial recorded without any channel feed stays valid (span-only
    workflow), so this is backwards compatible.
- `src/polarcam/live/Spinners_gui_live.py`
  - the live intensity callback feeds channel means into the tuner;
  - the Interference tuning window shows the detrended residual locus
    (reference grey, latest trial colour) and the per-trial extent bar chart;
  - the trials table has XY extent and XY reduction columns; the status line
    reports the XY reduction; trial JSON saves are schema_version 2.
- `src/polarcam/live/interference_npz_analysis.py`: new offline analyser.
- `tests/test_interference_metrics.py`: synthetic validation (sinc null,
  drift immunity, closure caveat, end-to-end tuner reduction).

## 7. Lab checklist for the first run

- [ ] Pull this branch on the lab machine; `python -m
      polarcam.live.interference_npz_analysis intensity_diagnostic_*.npz`
      reproduces yesterday's recording as a sanity check.
- [ ] Start the GUI normally; the tuning window now shows the XY plot frame
      (placeholder until the first trial completes).
- [ ] Record a reference with a deliberate full-fringe wobble; confirm the
      reference locus is a closed loop before recording any test.
- [ ] Sweep amplitudes: one test per Vp-p setting, same wobble. Watch the
      bar chart for the extent minimum.
- [ ] Confirm the exposure is still 1/f0 (the settings line shows the actual
      exposure and fps readback) — re-check after any stage screw adjustment.
- [ ] Save trials (JSON) and a diagnostic around the best amplitude; the
      before/after XY plot of reference vs best trial is the record figure.
