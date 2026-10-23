# Polarcam: controls and plot reference

Companion notes for the short recording guide (17 October 2026).
The short guide covers acquisition; this reference explains optional analysis controls.

## Exposure and interference-drive timing

Open **Live view > High-speed ROI analyser > Exposure / drive timing** while
the analyser runs. Enter the signal generator's frequency in Hz. The readout
uses the actual camera exposure to calculate the one-cycle target `1/T`,
cycles per exposure, percent mismatch and duration mismatch. It does not use
FPS as the exposure duration. An entry of 830 Hz with actual exposure 1200 us
shows 0.996 cycles; the one-cycle target is 833.333333 Hz.

This is a passive calculation using a manually entered frequency, not a
measurement or control of the generator. It makes no claim about cancellation
or hardware accuracy. The entered frequency is not saved as recording metadata.
With missing readback, stale frames or a stopped analyser it withholds the
calculation. See the [optics guide](Polarcam%20Optics%20Guide%20v2%20%28originally%20Hugh%20Bowman%20handover%209.9.26%29.docx).

## Files and navigation

- **Spot detection** replaces the tab name **Frame stacks**. It still opens or
  records whole-field frame stacks; changing the label does not change the files.
- **Open AVI/NPY…** opens an existing recording for detection. **No frame stack or
  video loaded** describes this analysis tab, not whether a live camera is connected.
- New spot recordings save automatically in **spots/**. The obsolete **Stationary
  rods** tab and its duplicate capture workflow have been removed; startup does
  not create a **stationary/** folder. Existing recordings remain untouched.
  The [old method reference](../../codex/parked/stationary_rods/README.md) records its criteria.
- **Save copy** has been removed. It previously duplicated an already saved
  recording and its companion metadata; it was not required to save a recording.
- **Clear plots (keep file)** replaces **Close recording**. Use it to dismiss a
  finished spot recording's plots. It neither deletes the recording nor releases
  a running camera; **Stop recording** finishes acquisition.
- **Replay spot crop** replaces **Play spot**. It replays a small region from the
  loaded stack, alongside an autoscaled per-frame polarization-contrast image
  (smoothed squared channel differences, not a theta map). It does not acquire new data.
  The saved-pixels panel displays the loaded sensor mosaic: a file saved with
  background subtraction still contains background-subtracted pixels.
- **Add spot: click map** arms a one-click manual selection on the detection map.
  Click the candidate's centre. Analysis is rebuilt using that fixed location and
  the current Spot window; there is no separate manual-spot size or frame-by-frame
  tracking. Click Add again to cancel. Manual additions bypass Time variation's
  ring/range filters, but not the orientation distribution's clipping veto.
  Edits are remembered for that source during the current GUI session, not saved
  back into the recording. A saved intensity-analysis export includes its centres.

## Detection controls

Select a mode, edit settings, then click **Update analysis**.

| Control | What it changes | Applies to |
| --- | --- | --- |
| Detection: Intensity | Finds bright structures in the time-mean image, averaging the four analyser pixels in each 2×2 cell. It can find stationary rods. Per-frame extraction remains separate. | Intensity |
| Detection: Time variation | Finds structures in a map of temporal polarization variation over the initial frames (up to 80), with spatial smoothing. Static rods can be missed. | Time variation |
| DoG threshold (k × SD) | Subtracts a broad Gaussian blur (σ=6 sensor pixels) from a narrow blur (σ=1); keeps positive pixels above the filtered map's mean + k standard deviations. Lower k admits weaker features and more noise/background. | Intensity / Time variation; Moving sample has a separate per-frame k |
| Spot window (sensor px) | Sets the region around each centre for extraction and inspection. The input is odd: 19 gives a 19×19 display crop and an 18×18 raw-pixel region for X/Y extraction, keeping whole analyser-cell counts. Moving sample translates this window with the stage. | All modes; manual spots too |
| Min XY ring score (0 = off) | Tests whether the X/Y trajectory is ring-like after centring and covariance scaling. The score is the 25th/75th percentile ratio of these scaled radii. Larger values favour a thin ring; 0 disables it. This is not image hollowness or a probability of a rod. | Time variation only |
| Filter max(range(X), range(Y)) > 0.50 | Requires a sufficiently large excursion in at least one anisotropy coordinate. It can reject genuinely stationary rods. | Time variation only |

The Intensity and Time variation detectors retain connected components of 10–250 sensor pixels and crop
a 10-pixel image border before thresholding. The mean and SD are computed over
that cropped filtered map, not estimated per spot. Changing Spot window does not
change those component-size limits. Filters are disabled in the Intensity path;
they are not an extra stationary-rod validation.

The **X/Y scatter** summary shows mean r, r SD, and the 86th-minus-14th percentile
span of X and Y separately, for the selected spot's individual samples. This is
available in all detection modes and does not filter or reorder spots. Small
spans mean little measured anisotropy variation during this recording; noise,
background dilution, exposure averaging and genuine movement all affect them.
Constant r can still accompany large X/Y changes if the rod rotates in azimuth.
Only nonfinite pairs are omitted from this summary; saturation and the physical
r limit are not additional summary filters. The population angle plots retain
their separate saturation and model-validity handling.

## Moving sample (experimental)

Use this for a stack recorded while deliberately translating the sample laterally.
It looks for recurring features that follow the same stage path. A stationary
sample, sample rotation, focus motion or independently swimming particles do not
satisfy that model.

1. In **Spot detection**, choose **Moving sample (experimental)** before opening
   a native grayscale NPY stack. AVI and colour images are not supported here.
2. Start with **Per-frame DoG k = 1**, **Minimum detected frames = 5** and
   **Match tolerance = 6 sensor pixels**. Use Spot window = 19 for an 18×18 aperture.
   These are experimental starting values, not validated detection probabilities.
3. Click **Update analysis** after changing settings. The main map shows accepted
   tracks at their frame-1 positions; **Replay spot crop** follows the stage.
4. Open **Inspect stage / accepted and rejected tracks…**. Check the stage path,
   match errors, accepted/rejected table, frame slider, saved-pixel crop, X/Y,
   r(t) and intensity(t). Rejections have explicit reasons.
5. Optionally enable **Require positive contrast in every missed frame** and
   rerun. This adds a stricter DoG-positive test where an independent peak was
   missed; it can also reject real dim or rotating rods.
6. For accepted tracks, use **Each frame (1)** and **Show orientation distributions…**.
   **Save all tracks and stage diagnostics…** exports accepted and rejected
   candidates, original-pixel channels, matched positions, stage path and settings.

There is no additional background subtraction during detection or extraction:
the loaded stack's saved values are used. To compare background choices, load the
corresponding prepared stacks. A temporal minimum is removed **only from the
registration images** to suppress fixed optical features; it is not a new saved
background or an angle correction. This mode does not build a background or pick
each rod's dimmest frame.

Registration averages each aligned 2×2 analyser cell into one intensity value,
uses phase correlation, and checks strong-peak matches between adjacent frames.
Each step needs at least 8 matches, a matched fraction of at least 12%, phase
correlation response ≥0.03, and median match error ≤min(4, tolerance) sensor pixels.
Available direct checks against frame 1 constrain drift. Any unsupported step,
or a path span below max(12, twice tolerance) pixels, blocks orientation statistics;
the diagnostic inspector remains available. These thresholds are quality gates,
not a confidence level or proof that the trajectory is correct.

Per-frame detection uses local DoG maxima with at least three thresholded 2×2
cells in a 3×3 neighbourhood. It excludes a 12-sensor-pixel border, suppresses
nearby peak/track hypotheses, and has no connected-component upper-size limit.
Matches are mutually unique: one peak cannot support two tracks in a frame.
Candidates must recur in at least the requested number of frames, span at least
max(12, twice tolerance) pixels across those matches, and fit the stage model with
RMS residual <75% of the best fixed-position residual. The whole extraction window
must remain inside the image in every frame. Overlapping windows are excluded,
prioritising more detections, then greater brightness. Manual fixed-position
add/remove controls are disabled in this mode.

Polarization channels come from the **original sensor pixels** inside each
translated aperture, with the recorded mosaic origin respected. Polarization
images are never warped or interpolated for angle recovery. Any clipping along a
track excludes that whole track. Raw frames or exact hash-verified integer BG
add-back provide frame-specific evidence. A raw maximum-projection companion is
a conservative fallback: saturation at an unrelated time along the same path can
over-exclude a track. Missing raw evidence remains explicitly provisional.

Moving features can still be debris, and dim rods can still be missed. Inspect
the tracks before interpreting a population. The population export stores
`reference_frame` (frame 1), not `mean_frame`; exported bounds refer to frame 1,
and `stage_pose` supplies the translations. Recorded stage coordinates are not
used to target a new live recording: reselect the spot in Live view first.

## Orientation distributions

1. Run **Intensity** or **Moving sample** detection and inspect the selected spots.
2. Choose the actual **Sample medium**: water or the provided 50% glycerol model.
   This changes the optical θ–r relation. It is not a fitted correction or a way
   to choose whichever answer looks preferable.
3. **Each frame (1)** is selected by default: it recovers each frame separately.
   **All frames** produces one mean direction per spot and enables **Averaging step**.
   The averaging selector is disabled and ignored in Each frame mode.
4. Click **Show orientation distributions…** (formerly **Theta / projection**).
   This opens a separate window for all detected spots, not just the selected one:
   theta counts and spherical-area-corrected density, plus a sphere, stereographic
   scatter and projected density. Click the button again after changing settings
   to rebuild that window; an already open plot does not update automatically.
   The sidebar's selected-spot X/Y, φ(t), θ(t) and spectrum keep their individual
   frames. Changing Sample medium does also update the sidebar's θ(t) conversion.

The recovery sequence is **four intensities → normalized X/Y → recovered 3D
direction**. **Averaging step** chooses where to combine frames in that sequence.
After combining, the remaining recovery steps are performed once. This is why
the choices can give different answers even though they use the same frames.

| Averaging step | Operation | Interpretation |
| --- | --- | --- |
| Four intensities | Average I0/I90/I45/I135 first, then compute X/Y and angles. | Brighter frames contribute more strongly. |
| Anisotropy X/Y | Average normalized X/Y values, then recover θ and φ. | Equal frame weighting in anisotropy space. Rotation can cancel X/Y and produce low apparent θ. |
| 3D Cartesian | Recover a unit direction in each valid frame, average its components, then normalize. | Mean direction, not an arithmetic average of θ and φ; continuous azimuth-branch assumptions matter. Motion can reduce the apparent mean tilt. |

With one frame per window the three methods agree for valid data; the GUI simply
uses that frame's X/Y and bypasses the chosen averaging method. Their
differences when averaging are meaningful: they estimate different summaries.
They are not interchangeable estimates of the angular states visited by a rod.
Multiple windows from one spot are correlated observations, not independent rods.

This panel uses the **saved pixel values**, with no additional live-background
subtraction or display stretch. It uses the shared Fresnel/BFP/annular-hole camera
model and channel ordering. It excludes a whole candidate from the population
plots if any extraction pixel reaches the raw limit in any frame. Missing raw
clipping evidence is explicitly marked provisional. Out-of-model radii do not
become 90° angles.

The theta count histogram, sphere, stereographic scatter and projected density
are different views of the same recovered values. The spherical-area-corrected
histogram removes geometric bin-area differences only. The projected-plane
density uses a different area measure and is not flat for isotropic orientations.
Neither corrects detection bias, background errors, saturation or exposure blur.

### What the sphere and stereographic plots show

The **Sphere / projection** tab contains both a 3D sphere scatter and a flat
stereographic scatter, followed by a projected-density image. Currently the 3D
view is a rendered picture, not a mouse-rotatable plot. All three show the same
model-recovered directions. The GUI chooses +z and folds φ modulo 180°; it does
not resolve the rod's full polarity or tilt-sign ambiguity.

Stereographic projection is a way to flatten directions on a sphere. In this GUI:

- The centre is θ=0° (along the optical axis / surface normal).
- The curved outer edge is θ=90° (in the coverslip plane).
- Distance from the centre is ρ=tan(θ/2); the angle around the centre is φ.
  This projected radius ρ is **not** the measured anisotropy radius r.
- Only a half-disk is shown because φ is folded into 0–180°.

It is useful for viewing **θ and φ together** without perspective or hiding
points behind the sphere. A narrow arc represents directions with similar tilt
but different azimuths; a radial spread represents different tilts at a similar
azimuth; a compact cluster represents similar directions. A scatter alone does
not show the time order of those directions.

Projection does not add information or correct solid-angle statistics. It
distorts area, so apparent crowding / projected density must not be read as a
direct excess relative to isotropy. See the [Stanford map-projection notes](https://math.stanford.edu/~conrad/diffgeomPage/handouts/mapmaking.pdf).
Use the theta histogram and its geometric correction to assess tilt populations;
the sphere and projection are optional views for understanding joint orientation.

## Recording plots

**Individual frames** means one measurement for each saved camera exposure,
without averaging multiple frames for the time traces. Each frame still measures
light integrated over its exposure time, and the analysis averages sensor pixels
inside the ROI. Those are different kinds of averaging.

- **X/Y**: normalized differences between paired polarization channels.
- **φ versus time**: azimuth in degrees, with the rod-axis 180° ambiguity.
  φ becomes unreliable near r=0. Unwrapping assumes less than 90° change between
  consecutive valid samples.
- **θ versus time**: model-inverted tilt from the surface normal; invalid angles
  remain gaps. This is not automatically the hinge opening angle.
- **r versus time**: distance from the origin of X/Y, with the model limit marked.
- **Intensity versus time**: mean saved pixel value in the ROI, displayed on a
  0–255 equivalent scale. It follows the recording's background subtraction.
- **Fluctuation spectrum**: how the selected signal's variance is distributed
  over frequency. The GUI uses Welch's method: split into overlapping segments,
  calculate their spectra and average them. A **Hann window** gently tapers the
  segment ends to reduce artificial spectral spreading from abrupt edges. This
  changes spectral resolution/variance, not the saved data or the time traces.
  The displayed segment count and frequency spacing help assess the result.
  See [SciPy's Hann definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.hann.html)
  and [Welch documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html).
- **Signed XY PSD**: power in the complex signal X+iY. Positive frequency means
  counterclockwise circulation in the plotted XY axes; negative means clockwise.
  The balance B=(P+−P−)/(P++P−) is a signed power imbalance, not a confidence score.
  Ideal XY circulation frequency is twice the rod's azimuth rotation frequency.
- **Handedness**: the imaginary cross-spectrum of X and Y measures their phase
  relationship. With the displayed SciPy convention, negative values at positive
  frequency correspond to counterclockwise XY circulation. Back-and-forth motion
  may have spectral power with little handedness. Instrumental phase delays can
  also contribute; physical rotation direction requires known channel conventions.
- **Angular MSD**: mean [φ(t+τ)−φ(t)]² as a function of time lag τ. In simple
  idealized models, free angular diffusion grows proportionally to τ, drift can
  add a τ² term, confinement can cause a plateau, and measurement noise adds an
  offset. Confined Brownian motion therefore need not have slope 1 at all lags.
  The displayed fit is descriptive, not a Brownian/not-Brownian verdict. This
  φ-only plot does not directly test hinge opening in θ or full 3D diffusion.

Spectra use 50% overlap. φ segments are linearly detrended; other signals have
their segment mean removed. Use signed XY PSD to inspect steady circulation that
would be removed by detrending φ. Gaps are preserved; different valid stretches
are not joined as adjacent exposures. Noise, finite exposure and undersampling
affect these diagnostics. The spot-recording inspection plots show the data even
if saturated; the Intensity orientation population panel has a separate veto.

## Try the synthetic orientation demo

From the repository folder:

```powershell
.venv/Scripts/python.exe analysis/examples/simulate_intensity_orientation.py
```

Open `data/simulations/intensity_orientation_demo/index.html` for the labelled
map, known trajectories, numeric comparisons and load instructions. Begin with
`01_ideal.npy`, Intensity detection, DoG k=2, Spot window=19, water and **Each frame (1)**
selected. The demo also includes noisy data with polarized background, its
exact-background-subtracted counterpart, and raw-peak companions for saturation.
These are controlled software examples, not realistic experimental calibration.
