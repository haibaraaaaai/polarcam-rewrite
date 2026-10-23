# Archived interference experiment: lab handover and fitting proposal

Parked on 22 October 2026, Europe/London. Daping reports that interference was
fixed after discussion with Hugh, so this experiment is no longer an active
lab task. Do not resume it just because this document contains next-step plans.
The successful adjustment itself has not been documented in this handover.

## Start here if the experiment is needed again

Read [README](README.md) for the archive layout and restoration notes. The
stroboscopic GUI button, callbacks and lifecycle hooks have been removed from
the active application. The remaining sections preserve the experiment design
and proposed fitting work, and describe the old UI unless stated otherwise.

**Implemented and preserved:** raw-ROI capture, timing/quality diagnostics,
NPZ saving and intensity-versus-estimated-drive-phase display.
**Not implemented:** waveform fitting, amplitude estimates, displacement
calibration or a cancellation pass/fail decision. These remain proposals.

The intended experiment takes short exposures at a frame rate slightly
different from the stage-drive frequency. Successive frames sample different
parts of a repeatable drive cycle. The intended inference is whether the optical
phase excursion is below/near/above the first cancellation amplitude, and
whether a triangle or sine mechanical response explains the data.

## 1. Source and files

The original implementation and crash fixes were committed as `d4c7b39`
(`new test for interference`). Earlier notes saying they were uncommitted are
obsolete. The archive preserves the experimental modules and an inverse patch
for their GUI integration without reverting the camera-process fixes.

| File | Role |
| --- | --- |
| [stroboscopic.py](stroboscopic.py) | Recording container, NPZ saving and phase folding; no fitter |
| [stroboscopic_window.py](stroboscopic_window.py) | Archived Tk window; needs the old owner hooks to run |
| [test_stroboscopic.py](test_stroboscopic.py) | Runnable synthetic and file-integrity checks |
| [gui_integration.patch](gui_integration.patch) | Removed GUI wiring and two GUI tests, preserved for review/restoration |
| [OPERATING_NOTES.md](OPERATING_NOTES.md) | Old UI workflow and NPZ behaviour |
| [original_idea.md](original_idea.md) | Historical discussion; geometry assumptions need the qualifications below |
| [Spinners_gui_live.py](../../../src/polarcam/live/Spinners_gui_live.py) | Current GUI; no stroboscopic integration |
| [camera_process.py](../../../src/polarcam/live/camera_process.py) | Retained Qt/IDS subprocess and crash reporting |
| [backend/base.py](../../../src/polarcam/live/backend/base.py), [backend/ids_backend.py](../../../src/polarcam/live/backend/ids_backend.py) | Retained timestamp/frame-ID packet support and shutdown fix |
| [intensity_tuning.py](../../../src/polarcam/live/intensity_tuning.py) | Existing diagnostics and shared channel mapping |
| [interference.md](../../notes/history/interference_investigation.md), [changelog.md](../../notes/history/changelog.md) | Current documentation and history |
| [test_camera_process.py](../../tests/test_camera_process.py), [camera_process_probe.py](../../tests/fixtures/camera_process_probe.py) | Retained camera-free transport and crash tests |
| [test_live_reliability.py](../../tests/test_live_reliability.py) | Current GUI lifecycle tests |

The development tests used Python 3.12.10, PySide6 6.11.2, ids_peak 1.17.0 and
ids_peak_ipl 1.18.0. Reported lab crashes involved Python 3.13. These versions
are provenance, not instructions to upgrade the lab environment.

From the repository root, using its configured environment:

```powershell
.venv\Scripts\python.exe -m unittest discover -s codex/parked/stroboscopic_interference -p test_stroboscopic.py -v
.venv\Scripts\python.exe -m unittest discover -s codex/tests -p test_camera_process.py -v
.venv\Scripts\python.exe -m unittest discover -s codex/tests -p test_live_reliability.py
```

Camera-free tests cover synthetic waveform recovery, transport and save/load
handling. They do not establish hardware timing accuracy or cancellation.
The original GUI tests are preserved in the integration patch. Existing
synthetic stroboscopic data are an exposure-integrated brightness sinusoid,
not a full phase-modulated interference simulation; add that for fitting.

## 2. Hardware and known uncertainties

- TG120 function generator drives the PI piezo/stage controller through its
  external Z input. Daping has an NI frequency readout, but no usable sensor
  monitor cable for direct Z-displacement measurement at present.
- The observed readout is approximately **829.7–830.3 Hz**: centre 830 Hz,
  ±0.3 Hz, 0.6 Hz peak-to-peak. The observation does not separate counter noise,
  averaging, timebase error and true drive jitter. It is not a calibrated error
  bar or a confidence interval. NI frequency methods have different averaging
  and quantization behaviour; identify the device and measurement configuration
  before treating the number as phase information. See
  [NI's counter-method documentation](https://www.ni.com/en/support/documentation/supplemental/21/choosing-a-counter-frequency-measurement-method0.html).
- NI values are **entered manually** in this GUI. No NI connection, edge capture,
  trigger synchronization, generator control or amplitude readout was added.
- Do not assume a triangular generator voltage produces triangular stage motion,
  particularly near the loaded-stage resonance discussed in the existing notes.
  Controller dynamics, load and feedback mode may change the response.
- Generator amplitude, optical phase excursion and mechanical displacement are
  different quantities. Initially report the fitted excursion in **optical phase
  radians**. Converting it to nm needs the actual optical geometry and wavelength.

## 3. If resumed: validate capture before fitting

1. Restart the updated GUI. Confirm ordinary live view, ROI analyser, gain and
   exposure changes, and Stop/Start work. Previous native `PyEval_RestoreThread`
   failures occurred during gain setup and acquisition start. Qt/IDS now run in
   a child process; this removes the old mixed Tk/Qt event-pump path but is not
   proof of the native crash's root cause. Failure logs are in
   `%TEMP%/polarcam-camera/`. Capture the actual error/log if a failure remains.
2. Select a stable rod or a small stable patch with visible interference. Avoid
   clipping. Keep focus, illumination, ROI and gains fixed during a recording.
   For the first fit, use a stationary object; rod rotation would introduce an
   additional source of modulation.
3. Open **Live view → High-speed ROI analyser → Stroboscopic interference test…**.
   Start with drive `830 Hz`, uncertainty `0.3 Hz`, exposure `20 µs`, requested
   FPS `810`, duration `2 s`, viewing block `0.05 s`.
4. Click **Apply / start ROI analyser**. Confirm actual exposure and FPS from the
   camera, not just the requested values. This updates the shared exposure used
   by other acquisition tabs too. Record a test and reopen its NPZ to check it.
5. Check camera timestamps, frame-ID continuity, incomplete frames, saturation,
   actual timestamp span and phase coverage. Zero-valued pixels are retained;
   examine low-end clipping and the detector offset when signals are very faint.
   Unknown integrity flags/IDs are unknown, not proof that all frames were valid.
6. Inspect several short blocks and the four channels separately. The GUI's
   24-bin line is a visualization; the individual exposures are the data.
   Do not pool all 2 s at a fixed nominal frequency just to make a smooth curve.
7. Repeat at a different detuning, for example requested `800` or `820 FPS`,
   checking the achieved FPS. Agreement between reconstructions is more useful
   than apparent smoothness at one rate. An unfortunate rational frequency
   relation can repeatedly sample a few phases.
8. If the signal is too weak at 20 µs, try a modestly longer exposure and record
   its actual value. The fitter must account for the extra averaging. Increasing
   ROI size collects more pixels but can mix different optical responses; do not
   automatically enlarge it until every fluctuation disappears.

At 830 Hz, 20 µs spans about **6° of drive phase**. That is not necessarily 6°
of *optical* phase: optical phase can change faster, depending on excursion and
waveform. A constant frequency error of 0.3 Hz accumulates 5.4° over 0.05 s,
10.8° over 0.1 s and 216° over 2 s. These are conditional drift calculations,
not an estimate of the measured jitter spectrum.

After the first usable run, record a small set with the **same ROI**: repeated
runs at one amplitude, two camera detunings, then several nearby generator
amplitude settings. A drive-off reference is useful if operationally convenient.
Keep illumination and gain unchanged, and record the NI reading range, generator
waveform/knob setting, controller mode and any focus changes alongside each file.
The current window has no dedicated amplitude/drive-label field, so use clear
filenames and a small sidecar note; do not imply those settings were measured.

### Timing limitation to resolve

The stream now carries `IDS Buffer.Timestamp_ns()`, `FrameID()` and
`IsIncomplete()` before returning each SDK buffer. Legacy `frame_timed` and the
older analyser/diagnostic traces still carry host receipt time. The new
`frame_packet` includes both. Do not accidentally use the legacy timestamp in
the fitter.

Check the camera model, sensor shutter mode, timestamp event and timestamp
resolution. A nanosecond *unit* does not prove nanosecond accuracy. IDS describes
image-timestamp timing as model/mode dependent:
[IDS camera timestamps](https://en.ids-imaging.com/manuals/ids-peak/ids-peak-user-manual/2.16.0/en/basics-camera-timestamp.html).
If rows have different exposure timing, account for it or establish that the
selected ROI makes the effect negligible. A constant timestamp-to-exposure delay
can be absorbed into a fitted phase offset; a varying delay cannot.

If device timestamps are absent or non-increasing, the GUI saves the raw data
but disables folding. Do not replace them with host arrival times or `i / FPS`.
Frame gaps must retain their true elapsed time. Camera and NI clocks are not
synchronized; a fitted effective frequency can also absorb their relative scale
error. If this becomes limiting, investigate timestamped drive edges and a common
timing reference once the NI hardware capabilities are known.

## 4. Saved data: use this as the fitter's input

NPZ schema: `polarcam-strobe-1`. Load with `allow_pickle=False`.

| Key | Meaning |
| --- | --- |
| `raw_roi` | `(frame, row, column)` uint16 raw crop; no background subtraction or temporal averaging |
| `timestamp_ns`, `timestamp_valid` | uint64 device timestamps and availability flags |
| `received_at_s` | Host SDK receipt times, for delivery diagnostics only |
| `frame_id`, `frame_id_valid` | Device frame identifiers and availability flags |
| `incomplete` | `1` incomplete, `0` complete, `-1` unavailable |
| `saturation_level` | Per-frame clipping threshold (normally 4095; 4080 for converted 8-bit frames) |
| `metadata_json` | JSON text containing acquisition settings, origin, provenance and stop reason |

Important metadata paths:

- `settings.drive_hz_manual`, `settings.frequency_uncertainty_hz`: manual inputs.
- `capture_context.timing.exposure_us`: hardware exposure readback; convert to s.
- `capture_context.timing.resulting_fps` / `fps`: camera readback.
- `capture_context.gains`, `capture_context.roi`, `sensor_origin_xy`: fixed
  acquisition/crop context. Requested settings are separate from readbacks.

Subtract device timestamps as integers **before** conversion to floating seconds:

```python
with np.load(path, allow_pickle=False) as saved:
    arrays = {k: saved[k] for k in saved.files if k != "metadata_json"}
    metadata = json.loads(str(saved["metadata_json"]))
ns = arrays["timestamp_ns"]
t = np.array([int(v) - int(ns[0]) for v in ns], dtype=float) * 1e-9
```

Check the validity flags before using that time vector. Use
`roi_channel_means(frame, origin_x % 2, origin_y % 2)` from `intensity_tuning.py`
to split the sensor mosaic; despite its name it returns four sub-grids, which
must then be averaged. Order: **I0, I90, I45, I135**, from mosaic `[90,45;135,0]`.
Do not guess channel parity from the cropped array alone.

The ROI mean is a useful diagnostic, but it is derived from the same pixels as
the four channel means. **Do not fit the ROI mean plus all four means as five
independent observations.** Fit the four channels, or just one scalar initially.
The current display excludes an entire exposure from its folded view if any ROI
pixel saturates or the frame is marked incomplete; retain/reproduce that policy
initially and record any later change to it.

The GUI resets the phase reference to each selected block's start. Curves from
different blocks therefore do not have a common displayed phase zero. For
coherence testing/fitting, use the original timestamps and an explicit shared
reference; do not interpret this plotting reset as measured phase drift.

## 5. Proposed fit: start with a minimal physical forward model

### Separate the three phases/amplitudes

Use these definitions consistently:

- `psi(t)`: **mechanical drive phase**, advancing roughly `2*pi*f*t`.
- `g(psi)`: normalized mechanical waveform, with minimum -1 and maximum +1.
- `beta >= 0`: **half the peak-to-peak optical phase excursion**, in radians.
  Full optical excursion is `2*beta`; it is not a voltage or a length.
- `delta_c`: static optical phase for channel `c`, distinct from the drive phase.

For one effective interfering field pair with stable amplitudes, the rate in
channel `c` can be modelled as

$$
R_c(t)=S_c+C_c\cos\!\left[\delta_c+\beta g\!\left(\psi(t)\right)\right].
$$

This follows from adding two fields and squaring their sum. `S_c` includes the
non-interfering signal/background rate, and `C_c` is the interference contrast
in rate units. It assumes the stage mostly changes phase over the sampled Z
range, not focus, collected amplitude or the rod orientation. It is a starting
model; multiple interfering paths or spatially different phase slopes can break
the assumption of one common `beta` across an ROI/channel set.

**The measured DN is integrated over an exposure.** With detector offset `d_c`,
exposure start `s_i` and actual exposure duration `T_i`, fit

$$
\mu_{ic}=d_c+\int_{s_i}^{s_i+T_i} R_c(t)\,dt.
$$

For fixed exposure, fold the static optical phase into two linear coefficients:

$$
U_i=\frac{1}{T}\int_{s_i}^{s_i+T}\cos[\beta g(\psi(t))]dt,
\qquad
V_i=\frac{1}{T}\int_{s_i}^{s_i+T}\sin[\beta g(\psi(t))]dt,
$$

$$
\mu_{ic}=D_c+a_c U_i+b_c V_i.
$$

Here `D_c=d_c+T*S_c`, `a_c=T*C_c*cos(delta_c)` and
`b_c=-T*C_c*sin(delta_c)`. Thus baselines and channel-specific optical phases
can be fitted without independently solving the current background-subtraction
problem. This does not correct time-varying background or identify signal and
background separately. At a single exposure `d_c` and `S_c` are not separable.

If fitting multiple exposure durations jointly, use
`d_c + S_c*T_i + A_c*T_i*U_i + B_c*T_i*V_i`, with suitably shared coefficients
only when gain/illumination/ROI are unchanged. Do not divide raw DN by exposure
and assume detector offset has disappeared. Until timestamp semantics are
verified, choose an explicit centre/start convention and state it; changing
exposure can change the required timing offset between those conventions.

### Compare triangle and sine, not arbitrary unconstrained curves first

For `q = frac(psi / (2*pi))`, candidates are:

$$
g_{\rm triangle}(q)=1-4|q-1/2|,\qquad
g_{\rm sine}(\psi)=\sin\psi.
$$

Initially use `psi(t)=2*pi*f*(t-t_ref)+psi0`, fitting `psi0` and profiling a
plausible range of `f` around the measured value. Do not fix `f` to exactly 830
for a long record. Do not automatically interpret ±0.3 Hz as a Gaussian prior
or a strict bound on true frequency; the counter configuration is unresolved.

An unknown static timing delay is absorbed by `psi0`. Start with independent
short-block fits to check consistency, then a whole-run fit if phase coherence
supports it. For a block-specific phase model, expose the extra freedom and
compare against a shared-frequency model; do not silently align every block to
make a desired waveform appear. Include any drift terms in model complexity.

### Suggested fitting algorithm

1. Fit original, valid per-exposure channel means versus device timestamps;
   use phase-bin means only for plotting. Keep an exclusion mask and reasons.
2. For each candidate waveform and trial `(beta, f, psi0)`, calculate `U_i,V_i`
   by exposure integration. For triangle motion, split intervals at turning
   points or use converged quadrature. Test quadrature accuracy by refinement.
3. Solve `[1, U, V]` for each channel's `(D,a,b)` by weighted linear least squares.
   Optimize the remaining nonlinear parameters outside that solve. This is
   variable projection. Check design-matrix conditioning: near `beta=0` or
   with poor phase coverage, coefficients can be unidentifiable.
4. Use a coarse search/multiple starts in `beta`, drive phase and a justified
   frequency interval, followed by local refinement. Save competing minima,
   parameter bounds and objective profiles, not just one optimizer result.
   A modest initial excursion search around the first null can be expanded if
   residuals/alternative minima require it; a minimum at a bound is not success.
5. Start with transparent noise weights. Raw DN are not automatically Poisson
   photon counts. Use repeated-cycle/residual variance or a measured read-noise
   model if available. Check sensitivity to robust fitting; ordinary linear
   projection is exact for fixed quadratic weights, not arbitrary robust losses.
6. Compare the models on the same frames with consistent noise assumptions,
   residual plots, and predictions on held-out time blocks / another detuning.
   Account for extra parameters if adding waveform harmonics. A lower training
   residual alone is not evidence for the actual mechanical waveform.
7. Estimate uncertainty with parameter profiles and resampling whole time blocks
   or repeated acquisitions. Preserve cross-channel correlation. Report distinct
   plausible branches and sensitivity to frequency/ROI/exposure choices; a
   narrow local covariance estimate can miss aliases completely.

If both models fit equally well, say **waveform unresolved**. An intensity
sinusoid does not by itself prove sinusoidal displacement: intensity is a cosine
of optical phase, which is itself a function of displacement. Avoid `arccos`
inversion of brightness followed by differentiation; baseline, visibility,
branch and sign ambiguities make that unreliable here.

## 6. From a fit to a cancellation prediction

For the fitted phase waveform, the factor multiplying the complex interference
term in an exposure is

$$
K(s,T)=\frac{1}{T}\int_s^{s+T} e^{i\beta g(\psi(t))}\,dt.
$$

`|K|` is a residual interference-amplitude fraction under the model, not an
intensity-noise ratio. For a full mechanical period (or an integer number),
with the ideal waveforms and steady frequency:

| Motion | Full-period factor K | First null |
| --- | --- | --- |
| Triangle | `sin(beta)/beta`, limit 1 at beta=0 | `beta = pi`, full optical excursion `2*pi` |
| Sine | `J0(beta)` | `beta ≈ 2.4048255577`, full excursion `≈ 4.8096511154` |

The triangle expression follows by integrating `exp(i*beta*u)` uniformly over
`u` from -1 to +1. The sine expression follows from the
[Bessel integral representation, NIST DLMF 10.9.1](https://dlmf.nist.gov/10.9.E1).
In NumPy the triangle factor is **`np.sinc(beta / np.pi)`**, not `np.sinc(beta)`.

A full-period exposure removes dependence on start phase for a stationary
periodic waveform, but does **not** guarantee `K=0`. Conversely, a small measured
brightness fluctuation may just mean weak interference, low SNR or poor phase
coverage, not successful cancellation. Higher amplitude is not monotonically
better: ideal factors have lobes and multiple zeros.

For a validated triangle model, `beta/pi` compares the excursion with the first
null; for a validated sine model use `beta/2.4048255577`. Report an ambiguous
range if plausible fits straddle the null. For a distorted waveform calculate
`K` numerically; do not reuse the triangle threshold by assumption.

Predict `K(s,T)` across start phase at the **actual long exposure**, including
frequency uncertainty or supported drift. At 830 Hz a full period is about
1.204819 ms. After a candidate amplitude is found, return to approximately
one-period exposures and experimentally check residual sensitivity to a gentle
change in static optical phase, using the existing interference-tuning workflow
as a diagnostic. Do not mistake focus/illumination changes during a manual Z
sweep for pure phase changes. Validate on more than one patch where possible;
different optical paths may not share one optimal amplitude.

Only convert `2*beta` to stage travel after establishing `k_eff = d(optical phase)/dz`:
`z_peak_to_peak = 2*beta / |k_eff|`. The familiar `4*pi*n/lambda` belongs to
specific round-trip geometries; do not assume it for this scattering setup.
Likewise, scale a generator knob by the fitted amplitude ratio only after
checking locally proportional, reproducible stage response at fixed frequency.

## 7. What to implement after the first usable recording

Build an **offline fitter first**, using the existing NPZ files, so model tests
and diagnostics do not depend on camera access or risk the capture path. A
reasonable proposed home is `stroboscopic_fit.py` in this parked folder; it does not
exist yet. Add GUI fitting only after offline behaviour is understood.

Minimum outputs:

- Data/fit versus time and drive phase, separately for the four channels.
- Residuals versus time/phase and frame/phase coverage with exclusion counts.
- Triangle and sine estimates, profiles/alternative minima and held-out errors.
- `beta`, full optical excursion, effective frequency, assumptions and
  uncertainty; explicitly mark an unidentifiable amplitude or waveform.
- Predicted `|K|` versus actual exposure/start phase, with a model-specific
  comparison to the first null. Label this as a prediction until validated.
- A result JSON with input path/hash, code version, settings, valid-frame mask,
  parameter bounds, units and alternatives. Preserve the original NPZ unchanged.

Before trusting it, simulate **phase-modulated interference** for triangle and
sine displacement with finite exposure, several static optical phases,
channel contrasts, noise, timing errors, gaps and saturation. Cover excursions
below/near/above the first null; weak/zero contrast; synchronous sampling;
multiple alias solutions; and deliberately nonstationary/defocus-contaminated
signals that should fail the simple model. Verify full-period cancellation
against the analytic factors above and recovery on another camera detuning.

Do not proceed to a confident amplitude recommendation when there is no stable
contrast, timestamp semantics remain inadequate, alternative amplitudes predict
different cancellation, or held-out predictions fail. First improve timing,
photons, phase coverage or the physical model as indicated by the residuals.

**If explicitly resumed, the first deliverable:** one real saved test with a short assessment of
timing, saturation, phase coverage and repeatability, then a decision on whether
the minimal fit is supported. Keep that decision separate from the much stronger
claim that interference has been cancelled.
