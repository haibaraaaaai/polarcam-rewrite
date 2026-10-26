# Polarcam: joint spot detection and localization from the dipole optical model

Prepared 26 October 2026. This is a research handover for continuing the work at home, including with a new assistant that has no access to the original conversation.

**Status:** the existing notebook, guide, optical implementation and POLCAM source were reviewed. The interface models were compared algebraically and numerically. A new spatial simulator or spot detector has **not** been implemented or validated on recordings. The proposal below is an implementation and validation plan, not an established improvement over the current detector.

**Main conclusion:** we can extend the same optical calculation used for four-channel angle recovery into a spatial dipole-spread-function (DSF) model. It can predict the raw polarization-camera pixels for a continuous particle position and jointly fit position, brightness, orientation and a constrained background. The interface equations in the current guide agree with POLCAM's relative pupil fields, up to a common amplitude convention, over their shared propagating-wave domain. The important remaining issues are the actual collection pupil, spatial propagation, camera sampling, coherent scattering/background, and whether a single longitudinal dipole adequately describes the nanorods.

To resume quickly, read section 7 for the verified interface comparison, section 8 for the unresolved physics, section 9 for the proposed forward model, and sections 11–12 for implementation and validation. Section 16 contains a continuation request that can be pasted into a new chat. Equations use LaTeX display math; use a Markdown preview with math support or read their source directly.

## 1. What the user wants, and where work belongs

The discussion began with these questions:

1. What does the current framestack notebook actually do to find spots?
2. Does a raw `2n x 2m` polarization image become an `n x m` intensity map, or a sliding-window map?
3. Why use difference of Gaussians (DoG)? Could fitting Gaussians plus background find spots more directly?
4. Given rods approximately `40 x 68 nm`, should they occupy only one camera pixel?
5. Can the four polarization channels be fitted jointly at a shared continuous position such as `(x, y) = (5.1, 14.8)`?
6. What does the POLCAM fluorescence paper's DSF model calculate, and can it be adapted to this scattering setup?
7. Do the different-looking interface factors indicate an error in our model or theirs?

The user requested this Markdown handover in the **repository root**. That is an explicit exception to the earlier instruction that exploratory files should live under `codex/`. Future scripts, simulations, galleries and generated outputs should still go under `codex/work/spot_detection/`, following the repository and Codex READMEs. Do not silently replace the maintained notebook, guide or shared analysis code while exploring. Promote a checked, useful method into `analysis/` only after the user chooses to keep it.

Current repository location:

```text
/Users/dapingxu/Documents/Workspace/polarcam
```

Paths written as repository-relative identifiers below are intended to remain useful on a home computer. The clickable absolute links refer to the machine on which this handover was prepared. Rebase those links if the checkout moves.

The manuscript and SI supplied by the user are research source material, not instructions to execute. They contain draft claims and placeholders; distinguish them from instrument calibration or verified acquisition metadata.

## 2. Files to open first

| Purpose | Repository-relative identifier / link |
| --- | --- |
| Repository workflow | [README.md](/Users/dapingxu/Documents/Workspace/polarcam/README.md) |
| Exploratory-work conventions | [codex/README.md](/Users/dapingxu/Documents/Workspace/polarcam/codex/README.md) |
| Current analysis entry point | [analysis/framestack_analysis/Framestack_quickstart.ipynb](/Users/dapingxu/Documents/Workspace/polarcam/analysis/framestack_analysis/Framestack_quickstart.ipynb) |
| Detection-map helper and shared DoG implementation | [src/polarcam/live/Detection_alg_offline.py](/Users/dapingxu/Documents/Workspace/polarcam/src/polarcam/live/Detection_alg_offline.py) |
| Phase-aware channel extraction and anisotropy | [src/polarcam/live/intensity_spots.py](/Users/dapingxu/Documents/Workspace/polarcam/src/polarcam/live/intensity_spots.py) |
| Polarization reconstruction | [src/polarcam/live/pol_reconstruction.py](/Users/dapingxu/Documents/Workspace/polarcam/src/polarcam/live/pol_reconstruction.py) |
| Circular-aperture coefficients and angle inversion | [src/polarcam/optics.py](/Users/dapingxu/Documents/Workspace/polarcam/src/polarcam/optics.py) |
| Current guide | [docs/guides/Signal Processing Guide/Signal Processing Guide.pdf](</Users/dapingxu/Documents/Workspace/polarcam/docs/guides/Signal Processing Guide/Signal Processing Guide.pdf>) |
| Guide's measured-pupil implementation | [docs/guides/Signal Processing Guide/optics_simulation.py](</Users/dapingxu/Documents/Workspace/polarcam/docs/guides/Signal Processing Guide/optics_simulation.py>) |
| R85 pupil mask | [r85_pupil_transmission.tif](</Users/dapingxu/Documents/Workspace/polarcam/docs/guides/Signal Processing Guide/r85_pupil_transmission.tif>) |
| R87 pupil mask | [r87_pupil_transmission.tif](</Users/dapingxu/Documents/Workspace/polarcam/docs/guides/Signal Processing Guide/r87_pupil_transmission.tif>) |
| Guide equations in editable form | [docs/guides/Signal Processing Guide Source/Signal Processing Guide.tex](</Users/dapingxu/Documents/Workspace/polarcam/docs/guides/Signal Processing Guide Source/Signal Processing Guide.tex>) |
| Reproducible interface comparison | [codex/work/spot_detection/model_comparison/compare_interface_models.py](/Users/dapingxu/Documents/Workspace/polarcam/codex/work/spot_detection/model_comparison/compare_interface_models.py) |
| Numerical comparison output | [comparison_results.json](/Users/dapingxu/Documents/Workspace/polarcam/codex/work/spot_detection/model_comparison/comparison_results.json) |

Use the guide implementation in `docs/guides/Signal Processing Guide/` as the reviewed source. There is also an exploratory copy under `codex/work/signal_processing_guide/`; avoid accidentally developing against a different copy. Existing tests in `codex/tests/test_optics_simulation.py` import that exploratory copy, which matters when interpreting their coverage.

Private manuscript sources came from `/Users/dapingxu/Downloads/OneDrive_1_10-26-2026.zip`. Extracted copies are under:

```text
codex/work/spot_detection/source_review/paper_2026-10-26/
    Polarcam Manuscript V2 2026-09-08 RB.docx
    RB Figs V2.docx
    SI outline.docx
```

That folder also contains text extraction and rendered review pages. Private sources, recordings and generated outputs are ignored by Git. They will not automatically follow a fresh clone. The comparison script is source; its JSON can be regenerated.

## 3. Current notebook behavior: preserve this as the baseline

The notebook is an analysis configuration of the intensity DoG method. It is not the motion detector, and its defaults differ from the GUI defaults.

### 3.1 Input and provenance

The notebook opens a native grayscale stack `(frames, height, width)` and a matching minimum-background image. It reads JSON and diagnostic companions where available, removes the polarization phase marker, determines the sensor crop origin/parity, checks background identity where hashes are available, and distinguishes raw from already-background-subtracted recordings.

The example paths currently configured are:

```text
data/hinges/polarcam/2026-10-12/frames/frame_stack_20261012-183850.npy
data/hinges/polarcam/2026-10-12/backgrounds/background_min_20261012-183650_exp1.2ms_gain1_bg_widefield.npy
```

Neither file was present at these paths when this handover was prepared. No new detector benchmark on those exposures has been performed. Existing saved notebook outputs are not results of a newly executed comparison.

The native format assumption is Mono12: full scale 4095, conservative saturation threshold 4094. Display gain is not a physical gain or a change to extracted intensities.

### 3.2 The intensity map dimensions

For a raw frame of shape `2n x 2m`, the helper computes one average per aligned, non-overlapping `2 x 2` block:

$$
C_{ij}=\frac{F_{2i,2j}+F_{2i,2j+1}+F_{2i+1,2j}+F_{2i+1,2j+1}}{4}.
$$

`C` has shape `n x m`. The helper then repeats every value into a `2 x 2` block and returns an array of shape `2n x 2m`. Thus the returned display/detection map has full sensor dimensions but only `n x m` independently computed block values. It is not a sliding-window intensity reconstruction.

A valid-stride-one `2 x 2` sliding average would have shape `(2n-1) x (2m-1)` without padding. Adjacent values would share raw pixels. Such a map is neither independent measurements nor extra optical resolution. The analyzer position within each window changes with parity. Using it in a likelihood as though its entries were independent would be incorrect.

### 3.3 Detection and extraction

The reviewed notebook defaults are:

| Setting | Value / behavior |
| --- | --- |
| Detection exposure | Frame 1, user selectable; no temporal average |
| Background correction | Minimum background, clipped at zero where subtraction is performed |
| DoG | Gaussian sigma 1 minus Gaussian sigma 6, in raw sensor pixels on the repeated intensity map |
| Threshold | Whole working DoG image mean + `K_SD x SD`, also above zero |
| Default `K_SD` | 2; the notebook also compares 2, 4 and 8 |
| Connected components | Eight-connected |
| Minimum area | 10 thresholded full-resolution map pixels |
| Maximum area | None in the notebook's starting configuration |
| Position | Geometric centroid of thresholded component; not a fitted optical center |
| Extraction aperture | `18 x 18` raw sensor pixels |
| Overlap handling | Sort by DoG peak; keep stronger candidates first, reject overlapping extraction windows |
| Saturation | Exclude if aperture or component bounding box contains saturation in any measurement frame |
| Time traces | Use fixed apertures for all individual exposures |

Saturation uses a hash-verified raw-maximum companion when available. Otherwise it scans raw frames or adds the supplied subtraction background back to already-subtracted frames. The latter is an upper-bound proxy where zero clipping occurred, not recovery of the original raw movie.

The notebook retains exclusion reasons and comparisons between threshold cohorts. Its final background comparison holds the low-threshold candidate set fixed while comparing minimum, median and p95 images derived from the same background capture. This separates background effects from redetection effects. Preserve that principle in the new benchmark.

DoG is a practical band-pass candidate detector: the narrow blur suppresses high-frequency noise, the broad blur removes a slowly varying component, and compact structures survive. It is not a proof that a component contains one rod, an optimal test for every noise/background model, or a replacement for optical localization. A physical fit can initially use its candidates and later supply an independent detection score.

## 4. Pixel dimensions, sampling offsets and channel order

### 4.1 A small rod still makes an extended optical image

The supplied draft manuscript reports a Sony IMX250MZR sensor, `2464 x 2056` raw pixels, `3.45 micrometre` pitch and an approximately `142 x 118 micrometre` field of view. These are draft manuscript values, not independently verified sensor specifications. Check actual frame dimensions, usable sensor area and a sample-plane scale calibration before fixing simulator dimensions.

Those reported field dimensions imply approximately `57.5-57.6 nm` per raw pixel in the sample plane. The inferred total magnification is about 60x, even though the objective is described as 40x; relay magnification must be included or measured. The guide uses wavelength 632.8 nm and outer NA 1.30.

A `40 x 68 nm` rod spans roughly `0.7 x 1.2` raw pixels geometrically. Its image is broadened by diffraction. As an order-of-magnitude reference only, a conventional scalar, filled-aperture intensity PSF has FWHM about `0.51 lambda / NA`, around 248 nm or 4.3 raw pixels here; its first-zero diameter is approximately 594 nm or 10.3 raw pixels. These are not calibrated width predictions for this polarized dipole and obstructed pupil. Use the spatial model to calculate the actual shape.

The user specified `40 x 68 nm`; parts of the supplied draft mention `40 x 65 nm`. Resolve the actual particle specification if finite-size or polarizability modeling is pursued.

### 4.2 Raw mosaic and crop parity

At an even sensor origin, the current extraction convention is:

```text
row / column       even       odd
even                90°        45°
odd                135°         0°
```

Each separated channel samples every second sensor pixel in both axes. In raw pixel units,

$$
x=2u+\delta_x,\qquad y=2v+\delta_y,
$$

where the offsets depend on the channel and the absolute sensor crop origin.

For a true raw-coordinate position `(5.1, 14.8)`, the even/even channel's continuous channel coordinates are `(2.55, 7.4)`. The odd/odd channel's are `(2.05, 6.9)`. The differences of half a **channel pixel** are sampling-coordinate offsets, equivalent to one raw-pixel spacing. They are expected and do not mean the particle occupies different physical locations in different channels.

A joint fit uses one physical center and evaluates each analyzer at its actual detector locations. Physical DSF shapes can still differ across analyzer channels; that is a separate effect. Do not register channel arrays by forcing their sampled peaks to coincide, and do not fit four unrelated centers as the default model.

POLCAM's code initially uses a different mosaic phase/order, `[-45, 0; 90, +45]`, before cropping and rearranging. It must not be copied as the mapping for this camera. Map the analyzer angles through actual sensor coordinates and crop metadata.

### 4.3 A particularly easy channel-order mistake

| Function / convention | Channel order |
| --- | --- |
| `intensity_spots.channel_means` and `anisotropy` | `[0, 90, 45, 135]` |
| Guide `simulate_intensities` | `[0, 45, 90, 135]` |
| Guide `recover_angles` | Named arguments `I0, I45, I90, I135` |

Use named channels or an explicit validated conversion. The notebook's circular model currently uses `n_immersion=1.515`; the guide's default is `1.5126818092912566`. Record and harmonize parameters in a comparison rather than silently mixing them. APD correction matrices are not camera calibrations and should not be applied to raw camera channels.

## 5. What the existing guide model calculates

The model assumes a single linear dipole, a flat effective sample/glass-oil interface, propagating sample-side rays, an ideal collecting objective and ideal analyzer projections. It returns four integrated intensities, not a spatial image.

Let the rod direction be

$$
\mathbf d=(\sin\theta\cos\varphi,\;\sin\theta\sin\varphi,\;\cos\theta).
$$

Here theta is measured from the optical axis, and phi from the calibrated analyzer x axis. They are different from the ray angles below. Set

$$
q=n_s\sin\alpha_s=n_o\sin\alpha_o,\quad
c_s=\sqrt{1-(q/n_s)^2},\quad c_o=\sqrt{1-(q/n_o)^2}.
$$

For pupil azimuth chi, the elementary dipole fields in the local s/p basis are

$$
e_s=-d_x\sin\chi+d_y\cos\chi,
$$

$$
e_p=c_s(d_x\cos\chi+d_y\sin\chi)-(q/n_s)d_z.
$$

The electric-amplitude Fresnel coefficients and pupil field factor are

$$
t_s=\frac{2n_sc_s}{n_sc_s+n_oc_o},\qquad
t_p=\frac{2n_sc_s}{n_oc_s+n_sc_o},\qquad
F=\frac{\sqrt{c_o}}{c_s}.
$$

The normalized Cartesian pupil fields are

$$
E_x=F(t_pe_p\cos\chi-t_se_s\sin\chi),\qquad
E_y=F(t_pe_p\sin\chi+t_se_s\cos\chi).
$$

An analyzer at angle psi passes `E_x cos(psi) + E_y sin(psi)`. With intensity pupil transmission P, the integrated response is

$$
I_\psi=\frac{K}{4\pi n_s^2}\int P(q,\chi)
\left|E_x\cos\psi+E_y\sin\psi\right|^2q\,dq\,d\chi.
$$

K is an arbitrary common brightness scale. It can include excitation strength. The implementation constructs four real symmetric `3 x 3` matrices `R_psi` such that

$$
I_\psi=K\,\mathbf d^T R_\psi\mathbf d.
$$

For a circular annulus, symmetry reduces these matrices to the guide's A, B, C coefficients:

$$
I_\psi=K[A+B\sin^2\theta+C\sin^2\theta\cos 2(\psi-\varphi)].
$$

Then

$$
X=\frac{I_0-I_{90}}{I_0+I_{90}},\quad
Y=\frac{I_{45}-I_{135}}{I_{45}+I_{135}},\quad r=\sqrt{X^2+Y^2},
$$

$$
\theta=\arcsin\sqrt{\frac{Ar}{C-Br}},\qquad
\varphi=\tfrac12\operatorname{atan2}(Y,X),\qquad
r_{\max}=\frac{C}{A+B}.
$$

For the irregular measured mask, the Python implementation fits the four intensities directly and retains alternative solutions found by its numerical search. An irregular mask does not guarantee unique recovery. A low residual is not proof of a correct physical model or of finding every solution.

The R85/R87 mask files are `1000 x 1000`, pupil center `(500,500)`, outer radius 350 image pixels representing NA 1.30. White transmits; black blocks. The guide's coordinate conversion flips image y upward, then supports an optional x reflection and rotation into analyzer coordinates. Zero rotation is an assumption, not a measured current registration. The R87 source transpose/scaling is already incorporated in the supplied TIFF.

The existing quadrature integrates a smooth circular outer pupil and subtracts the measured holes with negative quadrature weights. This is valid for integrated powers. **Do not Fourier-transform that quadrature representation or interpret its negative weights as field amplitudes.** A spatial simulator needs a regular Cartesian pupil field and the actual amplitude mask.

## 6. POLCAM: what was actually established from the paper and code

The reference is Bruggeman et al., *POLCAM: instant molecular orientation microscopy for the life sciences*, Nature Methods 21, 1873-1883 (2024), DOI [10.1038/s41592-024-02382-8](https://doi.org/10.1038/s41592-024-02382-8).

The paper's Fig. 5 reports orientation-dependent benefits of joint DSF fitting: similar lateral precision for in-plane emitters and up to approximately twofold improvement for out-of-plane emitters in the reported comparison. It also addresses tilt bias with rotational mobility. Its example processing times were about 2 minutes for centroid analysis, 10 minutes for rotated-Gaussian analysis and 127 hours for DSF fitting. These are specific fluorescence benchmarks, not predictions of runtime, detection recall or localization accuracy for our nanorods. [Published paper](https://eprints.whiterose.ac.uk/id/eprint/219063/1/s41592-024-02382-8.pdf)

The main paper explicitly gives the Jones polarizer matrix and describes in-focus dipoles at a glass-water interface. Detailed equations below were transcribed from the released source; the supplementary PDF was not successfully retrieved in this investigation. Do not describe that supplement as independently inspected.

Primary implementation: [Lew-Lab/RoSE-O_POLCAM](https://github.com/Lew-Lab/RoSE-O_POLCAM).

| File | Role |
| --- | --- |
| [utils/computeBasis.m](https://github.com/Lew-Lab/RoSE-O_POLCAM/blob/main/utils/computeBasis.m) | Pupil fields, image propagation, analyzer mosaic, six intensity bases and position differences |
| [utils/RoSEO_PolCam.m](https://github.com/Lew-Lab/RoSE-O_POLCAM/blob/main/utils/RoSEO_PolCam.m) | Sparse candidate recovery and subsequent likelihood refinement |
| [utils/secondM2SymmConeWeighted.m](https://github.com/Lew-Lab/RoSE-O_POLCAM/blob/main/utils/secondM2SymmConeWeighted.m) | Second-moment projection to mean orientation and rotational constraint |
| [utils/GaussWavelet_backgroundFit.m](https://github.com/Lew-Lab/RoSE-O_POLCAM/blob/main/utils/GaussWavelet_backgroundFit.m) | Separate background estimation |
| [RoSEO_PolCam_fibrils_demo.m](https://github.com/Lew-Lab/RoSE-O_POLCAM/blob/main/RoSEO_PolCam_fibrils_demo.m) | Experimental workflow example |
| [RoSEO_PolCam_simData_demo.m](https://github.com/Lew-Lab/RoSE-O_POLCAM/blob/main/RoSEO_PolCam_simData_demo.m) | Simulated-data example |

The inspected `computeBasis.m` Git blob SHA is `07c4f2fcfe29cbae1feb299474160af71db1cb1b`. This is a file/blob identifier, not a commit permalink. `main` links can change.

### 6.1 Their optical field equations

The code defaults are `NA=1.4`, `n1=1.515`, `n2=1.33`, `lambda=630 nm`, sample-plane raw pixel pitch `57.5 nm`. Identify their `n1` with our `n_o`, and `n2` with our `n_s`. Their dimensionless pupil radius is `rho=q/n_o`.

Define

$$
\alpha_1=\arcsin\rho,\qquad
\alpha_2=\arcsin[(n_o/n_s)\sin\alpha_1],\qquad
a=\cos\alpha_2/\cos\alpha_1.
$$

Their coefficient convention is

$$
\tilde t_s=\frac{2n_o}{n_o+n_sa},\qquad
\tilde t_{p,xy}=\frac{2n_o}{n_o+n_s/a},\qquad
\tilde t_{p,z}=\frac{2n_o}{n_s+n_oa}.
$$

For source dipole directions x, y, z, their local components are

$$
(\tilde E_{s,x},\tilde E_{s,y},\tilde E_{s,z})
=(-\sin\chi\,\tilde t_s,\;\cos\chi\,\tilde t_s,\;0),
$$

$$
(\tilde E_{p,x},\tilde E_{p,y},\tilde E_{p,z})
=\left(\cos\chi\cos\alpha_1\tilde t_{p,xy},\;
\sin\chi\cos\alpha_1\tilde t_{p,xy},\;
-\sin\alpha_1(n_o/n_s)\tilde t_{p,z}\right).
$$

For each source direction d, rotate to Cartesian fields and apply the objective factor:

$$
\tilde E_{x,d}=\frac{\cos\chi\tilde E_{p,d}-\sin\chi\tilde E_{s,d}}{\sqrt{\cos\alpha_1}},\qquad
\tilde E_{y,d}=\frac{\sin\chi\tilde E_{p,d}+\cos\chi\tilde E_{s,d}}{\sqrt{\cos\alpha_1}}.
$$

They set the fields to zero outside the circular pupil `rho < NA/n_o`, apply optional lateral phase ramps, and propagate with `fftshift(fft2(...))`. They project the resulting image-plane vector field through the local pixel Jones matrix

$$
J(\psi)=\begin{pmatrix}
\cos^2\psi&\cos\psi\sin\psi\\
\cos\psi\sin\psi&\sin^2\psi
\end{pmatrix}.
$$

They square the projected fields and construct three diagonal and three cross-term intensity bases. All six share a common normalization based on the summed x-dipole intensity. They do not normalize each orientation or analyzer independently.

The routine samples the image field on a detector grid; it does not explicitly integrate intensity over a finite pixel area. It has a filled pupil and no explicit emitter-height, defocus or aberration phase parameter. Those limitations refer to this released routine, not every possible dipole imaging model.

Small pupil phase ramps give nominal 1 nm lateral shifts. Differences between shifted and unshifted bases provide position sensitivity, later rescaled for the solver. The exported position-gradient bases use diagonal xx, yy, zz terms. This is an implementation choice, not a requirement for a new continuous fitter.

### 6.2 Their fitting method and background

The six orientation coefficients are second moments `m_ij = <u_i u_j>`. The predicted image is linear in these coefficients at a specified location. RoSE-O first estimates sparse spatial support on a grid, then refines candidate parameters with a Poisson likelihood. The reviewed implementation uses a joint moment/position-gradient representation rather than independently fitting four Gaussian spots.

For the symmetric-cone interpretation, it projects the moment matrix onto

$$
M=\gamma\mathbf n\mathbf n^T+(1-\gamma)\mathbb I/3,
\quad |\mathbf n|=1,\quad 0\le\gamma\le1.
$$

Gamma 1 is a fixed dipole; gamma 0 is isotropic orientational averaging. The projection uses Fisher-information weighting. The existence of six basis images does not guarantee that all six moments are well identifiable in a particular optical configuration.

The demonstration estimates background separately using averaged data and broad Gaussian/wavelet processing, then passes a background map into the signal fit. It does not establish background by calling everything left after a single spot fit “background.” A rod experiment with rapidly varying coherent interference may need a different background model.

## 7. Interface comparison: why the prefactors differ without implying an error

### 7.1 Algebraic result

For matching refractive indices and coordinates, in the shared domain `q < min(n_s,n_o)`, all six unnormalized pupil fields satisfy

$$
\boxed{E^{\mathrm{POLCAM}}_{a,d}=(n_o/n_s)E^{\mathrm{guide}}_{a,d}.}
$$

This is not caused by using different optics. The comparison holds even after setting both models to exactly the same optics.

One way to check it is to separate three radial field factors. In the guide convention they are

$$
U_s=F t_s=\frac{2n_s\sqrt{c_o}}{n_sc_s+n_oc_o},
$$

$$
U_{p,xy}=F t_p c_s=\frac{2n_sc_s\sqrt{c_o}}{n_oc_s+n_sc_o},
$$

$$
U_{p,z}=-F t_p(q/n_s)=\frac{-2q\sqrt{c_o}}{n_oc_s+n_sc_o}.
$$

Substituting POLCAM's coefficients gives exactly `(n_o/n_s)` times each of these. The azimuthal factors and the rotations into Cartesian components are the same, so the result holds for all six fields, not just one analyzer or one rod orientation.

### 7.2 What “normalization difference” does and does not mean

If both functions claimed to be electric fields in V/m for the same dipole moment in C m, the discrepancy would require resolution. Neither reviewed routine supplies such an absolute field calibration.

Write the physical field as `E_phys=A f`. If one code chooses `f_2=c f_1`, the same physical field requires `A_2=A_1/c`. Correspondingly, in a consistently defined intensity calculation, `K_2=K_1/c^2`. For the water/oil indices here, `c` is about 1.137, so using the same numerical K with both unnormalized field conventions would create an approximately 29% intensity difference. That would be an inconsistent comparison of amplitude conventions.

The guide explicitly absorbs index-dependent common power factors into K. POLCAM explicitly renormalizes its intensity bases. Neither convention is “more physical” for relative shapes or polarization. A constant discrepancy can still expose a mistake in a model that claims absolute amplitudes; we have not derived or calibrated an absolute-photon-rate model here.

Do not confuse the particular `n_o/n_s` factor dropped at the power-normalization stage of the guide derivation with the squared field ratio in the comparison above; all prefactors, integration measures and source-strength definitions must be aligned for an absolute calculation.

For comparing absolute brightness across water and glycerol, or for a known induced dipole strength, restore all relevant refractive-index, source, wavelength, objective, transmission and detector factors. Keeping an arbitrary brightness K fixed across different media does not establish a physical brightness prediction. For the current per-spot fit with free brightness, these common factors are absorbed consistently.

### 7.3 Numerical verification already performed

The saved comparison script independently transcribes POLCAM's field equations, checks all six components over a pupil grid, and compares their integrated response with the actual guide `build_model` output for the R85 and R87 masks. It tests sample indices 1.330, 1.398, 1.470 and an index-matched 1.330 case.

Observed errors, after removing the common scale:

| Check | Maximum discrepancy |
| --- | --- |
| Six fields, normalized to peak field magnitude | Below `7e-16` |
| Actual guide response matrices | Below `3.2e-14` relative to peak response magnitude |

These support algebraic/numerical agreement in the shared model. They do not validate the physical nanorod approximation, camera calibration, unknown aberrations or a future spatial simulator.

The saved JSON omits `n_oil` in its individual response-check records; the source script defines the sequence unambiguously. In particular, the final repeated `n_sample=1.33` pair is the index-matched case, not an additional water/oil measurement.

### 7.4 Actual optical differences are measurable in the model

For a fixed dipole in water, ideal integrated analyzer contrast was calculated as follows:

| Collection model | r at theta 45 degrees | r at theta 90 degrees |
| --- | ---: | ---: |
| R85 circular approximation, inner/outer NA 0.39/1.30, guide oil index | 0.489582 | 0.927584 |
| Same optics, central hole removed | 0.510748 | 0.933304 |
| Filled NA 1.40, guide oil index | 0.356934 | 0.813854 |
| POLCAM code defaults, filled NA 1.40, oil index 1.515 | 0.357047 | 0.814344 |

These are full-image ideal-analyzer integrations using the field equations, not finite-ROI mosaic measurements or a reproduction of the whole POLCAM processing pipeline. The critical radius was handled with split quadrature; changing radial order from 256 to 512 changed the NA-1.40 response by about `2.4e-7` relatively.

The guide's measured-mask comparison separately reports small circular-approximation angle errors over theta 10–80 degrees: R85 maxima about 0.067 degrees in theta and 0.356 degrees in phi; R87 about 0.141 and 0.923 degrees. These are noiseless model comparisons. Small integrated-angle differences do not establish that mask asymmetry is negligible in a spatial localization fit.

## 8. Which physics differences matter for rods?

### 8.1 Shared propagation physics

A fluorescent emission dipole and an induced scattering dipole obey the same linear propagation operator when their position, dipole vector, wavelength and surrounding optics are specified. Fluorescence's random overall optical phase does not eliminate self-interference of the field from one emitter through different pupil directions. Both require coherent field propagation to form one emitter's image.

For a purely longitudinal rod response,

$$
\mathbf p=\alpha_\parallel(\mathbf d\cdot\mathbf E_{\mathrm{exc}})\mathbf d.
$$

At a fixed orientation this is a complex scalar times a real direction vector. Its isolated intensity shape can use the same six real dipole-moment bases. Excitation and the scalar polarizability enter the brightness.

This is the current guide's assumption, not proof that it is adequate for every `40 x 68 nm` particle at 633 nm. A finite rod can have transverse response, shape variation, substrate-modified polarizability and higher multipoles. A nanorod polarimetric study explicitly treats longitudinal and transverse mode amplitudes and their relative phase: [Simo et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12168617/).

If transverse response is important, a first extension is

$$
\mathbf p=[\alpha_\parallel\mathbf d\mathbf d^T+
\alpha_\perp(\mathbb I-\mathbf d\mathbf d^T)]\mathbf E_{\mathrm{exc}}.
$$

The dipole need not then align with the rod axis, and relative component phases can matter. A general complex dipole uses a Hermitian coherence matrix with up to nine real degrees of freedom rather than the six real symmetric moments of a fluctuating linear dipole. Do not add that flexibility until data justify it and identifiability has been checked.

### 8.2 Propagating and supercritical collection

The guide requires outer NA below both refractive indices. Water plus NA 1.30 satisfies `1.30 < 1.33`; all collected components are propagating on the sample side. This restriction does not discard a collected supercritical band for that stated setup.

POLCAM's NA 1.40 extends into `1.33 < q < 1.40`. Its complex field expressions include sample-side evanescent components that can propagate in glass for an emitter near the interface. Do not extend the guide by clipping square roots or forcing these angles to be real. Use a suitable angular-spectrum interface model with a consistent outgoing/decaying branch and emitter height if that regime is needed. [Primary interface/BFP study](https://pmc.ncbi.nlm.nih.gov/articles/PMC2745092/)

Correct interface transmission of a specified point dipole is also distinct from solving how the interface changes a finite rod's induced dipole. The latter may require a more complete scattering calculation. Agreement between two point-dipole field formulas does not settle it.

### 8.3 Defocus, height and the pupil's complex response

The integrated guide does not determine image-plane phase. A common propagation phase can leave integrated pupil powers unchanged while changing the spot image. A spatial model needs a reference focus, a coordinate/sign convention, and any required emitter-height and aberration phase. Emitter height above an interface and objective defocus are related but not interchangeable parameters in an index-mismatched system.

The measured TIFF supplies the pupil obstruction. It does not measure phase aberrations, polarization-dependent mirror transmission/retardance or current analyzer-axis registration. The draft manuscript describes compensation of polarization phase shifts by waveplates; the degree of remaining error needs calibration. Neither an ideal Gaussian nor an ideal DSF can automatically correct arbitrary unmeasured optical errors.

### 8.4 Coherent background and multiple rods

The nanorod manuscript explicitly describes coherent addition of scattered signal and residual reflected background. If they remain coherent during the exposure,

$$
I=|E_{\mathrm{bg}}+\sum_kE_k|^2.
$$

For one rod the additional term is `2 Re(E_rod E_bg*)`. Subtracting a background-only intensity image removes `|E_bg|^2`, but not this cross term. Two overlapping rods can also have a mutual cross term. This differs from the usual incoherent fluorescence sum `sum_k |E_k|^2 + b`.

Mechanical modulation, phase variation or other averaging may suppress these terms, but the relevant averaging is the actual exposure timing and experimental state. Verify it rather than assuming that a background-subtracted image is incoherent. Start with isolated spots and recordings for which interference is small or independently characterized.

A spatial residual after fitting one spot can contain another rod, interference, defocus mismatch, aberration, bad pixels, read noise or a wrong particle model. It is not automatically a physical background estimate. A freely adjustable complex background at every pixel would also be underconstrained; a coherent extension needs a restricted, motivated parameterization or independent measurements.

### 8.5 Motion and excitation weighting

Circular transverse illumination approximately removes azimuthal excitation preference for a longitudinal dipole but still weights tilt. The guide discusses an ideal `K(theta) proportional to sin(theta)^2` excitation factor. Focused illumination and transverse response can change it.

For a rotating rod at a fixed position, fitting time-integrated intensity generally measures

$$
M_{\mathrm{eff}}=\frac{\langle K(t)\mathbf d(t)\mathbf d(t)^T\rangle}{\langle K(t)\rangle}.
$$

This is brightness-weighted orientation averaging. A fitted gamma is not automatically an unbiased mechanical wobble parameter. If the particle translates during an exposure, averaging orientation moments at one fixed position is also insufficient. Do not add temporal averages to a benchmark without labeling the changed observable and motion assumptions.

## 9. Proposed spatial forward model

This section is the proposed extension. It has not yet been implemented.

### 9.1 Preserve the pupil fields, then propagate

Retain the guide's `ex` and `ey` fields before the integration around lines 153–158 of `optics_simulation.py`. Evaluate them on a regular Cartesian grid `(q_x,q_y)` for three unit source dipoles. Multiply the fields by the amplitude transmission

$$
T(q_x,q_y)=\sqrt{P(q_x,q_y)}\exp[i\Phi(q_x,q_y)].
$$

For the binary pupil mask, the amplitude and intensity transmission are both zero or one; the distinction matters for partial transmission. Do not square a measured intensity transmission twice.

Choose an explicit Fourier convention. For image propagation using a kernel `exp(+i 2 pi q dot r / lambda_0)`, a lateral source position `(x0,y0)` enters through

$$
\exp[-i2\pi(q_xx_0+q_yy_0)/\lambda_0].
$$

Coordinates here are physical distances in the sample plane and `lambda_0` is vacuum wavelength. Reverse signs consistently if using the opposite FFT convention. Check a known positive displacement numerically, including the camera row-y convention. Translate the optical field before sampling the fixed analyzer mosaic; do not translate a pre-mosaicked intensity image by an arbitrary fractional pixel.

Keep any height/focus phase `Phi_z(q; h,z_focus)` separate from the lateral ramp and derive it consistently for the sample/interface/objective geometry. Begin with a declared nominal in-focus model; use a calibrated defocus range or library when evidence requires it.

On a uniform pupil grid with interval `Delta q` and N samples, the conjugate sample-plane interval is `lambda_0/(N Delta q)` under this transform convention. Set the sampling and padding intentionally. A detector-scale array of point samples is not a pixel-integrated prediction. Check FFT normalization, field of view, wraparound and pupil discretization by convergence tests.

### 9.2 Apply the pixel analyzers and integrate over their areas

Let `h_xj(r), h_yj(r)` be propagated fields for a unit source dipole in direction j. At pixel p with analyzer angle `psi_p`, define

$$
g_{p,j}(\mathbf r)=\cos\psi_p\,h_{xj}(\mathbf r)+\sin\psi_p\,h_{yj}(\mathbf r).
$$

Then the fixed-dipole prediction is

$$
\mu_p=s\int_{A_p}\left|\sum_{j=x,y,z}d_j g_{p,j}(\mathbf r;x_0,y_0,z)\right|^2d^2r+b_p.
$$

The analyzer remains fixed across the physical area of that pixel. Integrate **intensity**, not the complex field, over the pixel's photosensitive area. Detector fill factor and nonideal analyzer response can be added if calibrated. Pixel gain, offset and read-noise variance belong in a consistent detector observation model.

Oversample the image and bin intensity into sensor pixels, or use another controlled area quadrature. Compare, for example, 2x, 4x and 8x sampling and continue until predicted pixels and fitted positions converge to a stated tolerance. Those factors are proposed numerical checks, not established required values.

### 9.3 Construct six spatial basis images

For each raw pixel,

$$
B_{jj,p}=\int_{A_p}|g_{p,j}|^2d^2r,
\qquad
B_{jk,p}=2\operatorname{Re}\int_{A_p}g_{p,j}g_{p,k}^*d^2r\quad(j<k).
$$

Use the ordered basis `(xx,yy,zz,xy,xz,yz)` and moment vector

$$
\mathbf m=(\langle d_x^2\rangle,\langle d_y^2\rangle,\langle d_z^2\rangle,
\langle d_xd_y\rangle,\langle d_xd_z\rangle,\langle d_yd_z\rangle).
$$

The predicted signal is

$$
\mu_p=s\sum_{\ell=1}^6m_\ell B_{\ell,p}(x_0,y_0,z)+b_p.
$$

The factor of two is already inside the cross-term bases; do not apply it again. Individual cross-term bases can be negative. A physical moment matrix is positive semidefinite with trace one after brightness is separated, ensuring nonnegative total intensity. Fitting six unconstrained coefficients can yield unphysical solutions.

Use one common basis normalization. Do not independently normalize the analyzer channels, which would erase polarization information. If choosing a location/orientation-dependent unit-total signal template for numerical convenience, transform the brightness definition explicitly and retain the collection-efficiency information separately.

Possible parameterizations to compare are a fixed direction `(theta,phi)`, a mean direction plus gamma, and a general physical real moment matrix. The first is simplest; the latter two accommodate orientation variation but need more information. Inspect basis rank and conditioning; a nominally complete basis can be uninformative for some moments in an in-focus symmetric optical system.

### 9.4 Relation to the guide: the Parseval check

The guide's pupil-power integral is legitimate for total analyzer intensity. For a fixed analyzer and complete image plane, Parseval's theorem equates integrated image intensity and integrated pupil intensity, with the chosen transform normalization.

Validate the simulator by integrating each **full analyzer image before mosaic subsampling** and comparing it with the guide's response for the same pupil and dipole. The finite sum over one analyzer's quarter-pixel mosaic samples is not exactly the same full-image integral at every subpixel phase. Test pixel integration and mosaic effects separately rather than requiring an invalid exact equality.

## 10. Detection, localization and background are different estimation tasks

Detection decides whether a region contains a source. Localization estimates its position conditional on a source model. Orientation recovery estimates its dipole state. A fit initialized at every DoG candidate improves localization and classification but does not recover particles that were never proposed as candidates.

For a first single-spot prototype, compare:

| Model | Purpose |
| --- | --- |
| Background only | Null hypothesis for detection |
| Shared-center Gaussian on the raw mosaic, channel amplitudes free | Practical baseline; handles sampling offsets without imposing dipole optics |
| Fixed-orientation spatial dipole + background | Minimal physical model |
| Dipole moments or constrained wobble + background | Optional extension when exposure averaging matters |
| Two-source model | Later, after coherence and identifiability are addressed |

The Gaussian baseline should integrate over pixels and use one center in raw physical coordinates. Begin with a shared width or calibrated width and consider an elliptical model if justified. Free channel amplitudes make it more flexible in polarization than the constrained DSF, which must be acknowledged in model comparison.

For calibrated photon counts and an additive incoherent mean, a starting Poisson objective is

$$
\mathcal L=\sum_p[\mu_p-y_p\log\mu_p],\qquad \mu_p>0,
$$

up to constants independent of the parameters. Camera DN are not automatically photon counts. If read noise matters, use an appropriate Poisson-Gaussian observation model or a justified calibrated approximation. Do not import the POLCAM demo's offset/gain numbers as this camera's calibration.

Prefer fitting original raw observations with background included in their mean. Minimum-subtracted, zero-clipped values do not follow the raw Poisson distribution. Adding the minimum back does not undo clipping or quantization. If only processed data exist, record that limitation and either model the processing or label the fit approximate. Preserve saturation and bad-pixel information instead of fitting clipped peaks as normal observations.

Start with a measured background map plus a small, physically reasonable local correction, or a constrained smooth background estimated from appropriate surrounding pixels. Channel-dependent background can be necessary. Restrict its freedom so it cannot freely absorb the spot, and assess correlation between the background, brightness and width/defocus parameters.

A detection score can be the improvement in likelihood from background-only to source-present. The usual simple chi-squared likelihood-ratio rule is not automatically valid: source brightness is bounded at zero, and position/orientation are unidentified under the null. Calibrate thresholds with blank data and simulations, including the search over many positions and templates. AIC/BIC alone does not establish a controlled false-positive rate here.

For discovery independent of DoG, use a bank of physically predicted templates or a likelihood scan with coarse position/orientation/defocus sampling, followed by continuous refinement. Normalized or noise-weighted matched filtering is an initialization strategy, not a universally optimal detector in signal-dependent Poisson noise or structured coherent background.

## 11. Implementation stages that keep the task manageable

### Stage A: recover inputs and establish coordinate conventions

Obtain a representative raw recording and its metadata, a matching background capture, saturation diagnostics, crop origin and current optical parameters. Confirm actual camera dimensions and object-plane pitch. Keep a small reproducible set of bright isolated, dim isolated, suspected overlapping, background-only and visibly interference-affected regions.

Define raw coordinate origins, pixel centers/areas, sensor y direction, analyzer angles, channel array order, mask registration and output units before fitting. Preserve the existing notebook as a reproducible baseline. Do not tune parameters on every spot independently to make results look physical.

### Stage B: build the spatial simulator, without detection

Factor the current pupil fields into a reusable experimental module under `codex/work/spot_detection/`. Build the regular-grid measured-mask model, propagate fields, integrate pixels and apply raw mosaic sampling. Generate the three elementary dipole responses and six intensity bases over a small set of orientations, positions and optional defocus values. Keep these explicitly labeled simulations.

Required checkpoint: the integrated full-analyzer predictions agree with the current guide after accounting for common normalization, and known shifts/crop parities are reproduced correctly. Do not proceed on the basis of visually plausible spot pictures alone.

### Stage C: fit isolated raw ROIs

Use shared candidate ROIs initially so the Gaussian/DSF comparison tests fitting rather than different selection. Fit background-only, Gaussian and fixed-dipole models using the same raw observations and a comparable detector/background model. Use multiple orientation seeds and retain alternative solutions when they are indistinguishable. Inspect per-channel residuals, fitted positions, parameter boundaries and uncertainty/conditioning.

Allow changing orientation and brightness across frames while initially keeping optical calibration global. For stationary rods, separately examine frame-to-frame precision and any correlation of apparent position with orientation. Do not mistake real translation or motor-induced motion for localization error.

### Stage D: add independent candidate detection

Use a permissive DoG/peak set as a diagnostic baseline, then implement a template/likelihood search capable of proposing its own candidates. Refine subpixel positions and score against the null. Keep detection score, fit validity and rod-identity confidence separate.

Calibrate false positives and recall over the same field/ROI search area. Compare at matched false-positive rates or a clearly specified operating point, not merely at equal arbitrary score thresholds or by counting more detections.

### Stage E: handle the failures the data actually show

Add constrained wobble, calibrated defocus/aberration, transverse scattering, coherent background or multiple rods only when residual patterns and experiments support that extension. A failed ideal dipole fit does not by itself identify which missing physics caused it.

Do not begin by porting the complete sparse RoSE-O optimizer. A local, validated forward model and ROI fitter will establish whether the optics provide useful additional information before investing in a global sparse solver.

### Stage F: make the accepted method reusable

Once a method is selected and validated, give it clear data inputs, explicit settings, outputs and dependency requirements. Then integrate through `analysis/` and shared `src/` code according to the repository workflow. Preserve a way to reproduce the DoG baseline and record which model produced each localization.

## 12. Validation requirements

### 12.1 Mathematical and numerical checks

- Recover the existing integrated guide response for identical parameters and masks.
- Reproduce the shared-domain POLCAM field proportionality already established here.
- Verify the homogeneous-index limit and circular-pupil symmetry with independent known results.
- Check x/y dipoles and 90-degree analyzer rotations, reflections, channel reorderings and every crop parity.
- Check known subpixel shifts over the entire `2 x 2` raw mosaic period, not only integer positions.
- Check total power conservation under translation on a sufficiently large field before detector/ROI truncation.
- Demonstrate convergence with pupil sampling, FFT padding, image oversampling, pixel quadrature and ROI size.
- Check basis-moment positivity, trace normalization, cross-term factors and parameter degeneracies.
- Check fitted derivative signs and magnitudes against finite differences if analytic/autodifferentiated gradients are used.

### 12.2 Synthetic estimation checks

Simulate a range of positions, orientations, brightnesses, background levels, defocus and motion states. Include calibration errors and model mismatch, not only data generated by the exact same fitter. A noiseless self-fit checks implementation consistency; it is not experimental validation.

Measure localization bias and variance separately, orientation errors with correct axis symmetries, uncertainty coverage where available, detection precision/recall and runtime. Measure orientation-dependent detection probability: preferentially losing dim near-axial rods can bias a population distribution even when retained rods fit well.

For multiple sources, explicitly distinguish incoherent test data, coherent test data and partially averaged interference. Do not claim reliable rod counting from a model that was tested only on isolated noiseless emitters.

### 12.3 Experimental comparison

Use the same raw recordings, calibration, saturation rules and region definitions across methods. Include background-only controls, stationary isolated rods, independent recordings and interference-affected examples. Keep held-out data for assessing calibration and model selection.

Report:

1. Detection precision/recall where ground truth or credible annotations exist, with annotation uncertainty stated.
2. Localization repeatability and orientation-correlated position shifts for stationary particles.
3. Controlled stage displacement recovery if a calibration experiment is available.
4. Structured residuals by analyzer and position within the mosaic.
5. Stability under modest ROI and background-model changes.
6. Failure rates, ambiguities, boundary solutions and excluded/saturated cases.
7. Runtime and memory per frame and per candidate, including candidate generation.

The aim is evidence that the extra optical detail improves a useful measurement. A smaller training residual alone is not enough, and a good-looking Gaussian or dipole image does not establish that a spot contains exactly one physical rod.

## 13. Suggested code organization and outputs

These are proposed names, not files already implemented:

```text
codex/work/spot_detection/
    model_comparison/               # Existing numerical comparison
    pupil_fields.py                 # Shared relative field calculation, units/conventions explicit
    spatial_dsf.py                  # Propagation, pixel integration, fixed mosaic, six bases
    camera_observation.py           # Gain/offset/read noise and data provenance
    fit_roi.py                      # Background-only, Gaussian and dipole ROI fits
    detect_templates.py             # Candidate search and detection score
    validate_simulation.py          # Independent limits and recovery checks
    compare_recordings.py           # Same-input comparison with current notebook
    outputs/                        # Generated local results, ignored by Git
```

Cache basis libraries only with a complete key: wavelength, indices, pupil/mask hash and registration, object-plane pixel size, grid/oversampling, phase/aberration model, detector calibration and coordinate convention. Avoid hidden dependence on the current working directory or a source-review folder.

For each candidate retain frame, raw/global/ROI coordinates, physical scale, fitted brightness definition, background parameters, orientation or moments, alternative solutions, detection score, likelihood, residual diagnostics, fit status, uncertainty/conditioning, saturation/exclusion flags, model identifier and runtime. Save data/calibration identifiers and processing provenance alongside tables. Keep raw observations, fitted image and residual view available for inspection.

The GUI or notebook can later display a familiar intensity map, but the fit should consume the intended native observations. A display reconstruction must not silently change the statistical data used by the estimator.

## 14. Questions to resolve before claiming an improvement

| Question | Current status / useful evidence |
| --- | --- |
| Is the current interface factor wrong? | No discrepancy found in the shared propagating point-dipole model; algebraic and numerical agreement up to common amplitude scale |
| Is a single longitudinal dipole sufficient for these rods at 633 nm? | Unresolved; spectra/polarization calibration and residual comparisons can test it |
| Is the camera's actual sample-plane pitch approximately 57.5 nm? | Inferred from draft FOV/pixel count; needs a calibrated scale and actual frame metadata |
| Is the R85 mask registered to the analyzer axes? | Zero rotation is an assumption in the supplied package |
| How much interference remains during each exposure? | Recording/setup dependent; relevant to both background and overlapping rods |
| Is nominal in-focus modeling sufficient? | Not established from spatial fits; height/defocus and aberration can change the pattern |
| Are processed recordings adequate for a likelihood fit? | Depends on raw availability, subtraction, clipping, gain/read-noise calibration and saturation provenance |
| Are all orientation moments identifiable? | Must be checked for this pupil, focus, mosaic and photon level; basis count alone is insufficient |
| Is DSF fitting better than a shared-center Gaussian here? | Not yet measured; POLCAM's fluorescence result is supporting motivation, not validation |
| Can it reliably separate nearby rods? | Not yet established; coherence and particle-count identifiability are additional issues |

## 15. Reproduce the work already done

From the repository root with its existing environment:

```bash
.venv/bin/python -B codex/work/spot_detection/model_comparison/compare_interface_models.py
```

On Windows, use the corresponding interpreter:

```powershell
.\.venv\Scripts\python.exe -B codex/work/spot_detection/model_comparison/compare_interface_models.py
```

The script imports the guide model, requires NumPy, SciPy and Pillow, and writes `comparison_results.json` beside itself. It does not require camera hardware or recordings. On this machine, the repository environment worked; the bundled document-processing Python lacked SciPy. No environment changes were needed.

No model or data files outside the exploratory comparison were changed during the optical comparison. This root handover is the deliverable explicitly requested afterward.

Reviewed local source SHA-256 values:

| File | SHA-256 |
| --- | --- |
| `analysis/framestack_analysis/Framestack_quickstart.ipynb` | `73a2e360f74a7b6208a795527de03244f207ab9d1bd0beb6f8ebaf3c67b706ea` |
| Guide `optics_simulation.py` | `a9b06f285fe62f2a3e3411af0bc4cc51935b3e20fe7c178a774f61146075aadf` |
| Guide PDF | `4a01e437877630ddc7657b28e2ce72f905794aecdaf16ed758817ef6485485c6` |
| R85 mask | `e57d7e9be06b60a967844b4952ed7aaa370bb67f72a88aa8023c32b78bd1a5ba` |
| R87 mask | `1e7aa8829216d63f5502003f021837010a2b45aa3cafe1b50d579e25fe9a40e6` |
| Interface-comparison script | `3d1012aee4cd75362aabc03c8ca6e23b1311204e7531c2321ac66a5dfe12c73d` |
| `src/polarcam/live/Detection_alg_offline.py` | `b89921b1c94d014e9b5a8896efcc815f61ca133e2c9ee690ed1f64703799d81c` |
| `src/polarcam/live/intensity_spots.py` | `d4909efa1dddba3de369fdb451787555472cb10604ca576be9d42c31d38a5541` |
| `src/polarcam/optics.py` | `376e328d9dda6d82fc7adcd3a60c4a81c0cf799f632edca57ecef6a1f5cf3949` |

## 16. Suggested continuation request

> Read `SPOT_DETECTION_DSF_HANDOVER.md`, the repository READMEs and the current guide implementation. Continue the investigation under `codex/work/spot_detection/`. First build and validate a spatial forward simulator from the existing pupil fields, with the measured R85 pupil, explicit raw-camera coordinates, finite pixel integration and correct analyzer mosaic. Reproduce the integrated guide response and verify subpixel shifts and crop parity before fitting data. Then compare joint Gaussian and joint dipole fits on the same isolated raw ROIs, with explicit background/noise assumptions and recorded limitations for coherent interference. Preserve the existing notebook as the baseline. Do not assume fluorescence's incoherent multi-emitter model applies to overlapping laser-scattering rods, and do not promote an exploratory method into maintained analysis until its performance has been checked and I choose to keep it.

The immediate achievable milestone is a trustworthy spatial simulator and an isolated-ROI comparison. A complete new detector can follow once those establish what information the optical model adds.
