"""Build, execute and export the reusable APD notebook; defaults to file 1."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def notebook():
    cells = [
    md(r'''# APD recording analysis — working draft

One recording, one workflow. Start with Hugh's **1.tdms**, then change the input in the settings cell to analyse another recording with the same plots and definitions. This draft is for inspecting the data and choosing useful figures together.

**What is here:** signal/calibration checks; full time traces; native r, θ and fitted-axis angle distributions; stereographic density and unit-sphere views; a fitted cone and its residuals; nested time zooms; a native-sample inspector; averaging sensitivity; and exploratory spectra, autocorrelation and angular increments.

**Run:** use the repository's `.venv` Jupyter kernel and **Run All**. The `analysis` optional dependencies in `pyproject.toml` cover the notebook environment. No camera is needed. Change the settings below rather than editing different scripts for each file.

This executed notebook and `preview.html` show the initial run. The HTML is a static preview; the final interactive inspector requires the live notebook kernel. Figures and numerical summaries are saved under `outputs/<recording name>/`.

## 1. Settings

The default uses the current **Fresnel + BFP + circular-hole** model, Hugh's supplied APD inverse matrix **once**, zero additional offsets and **no fitted residual gains**. Water is the explicit initial medium assumption. Change it only to match the sample, not to obtain an expected angle.

Native APD samples are digitizer samples, **not camera exposures**. Their spacing is read from TDMS metadata and does not establish the analogue detector bandwidth.
'''),
    code('''%matplotlib inline
from pathlib import Path
import sys, json
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, HTML

REPO = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'src/polarcam/optics.py').exists())
WORK = REPO / 'codex/work/apd_recording_analysis'
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(WORK))
import apd_analysis as apd
from polarcam.optics import theta_model
apd.style()

FILE = REPO / 'data/hinges/apd_polarcam/legacy_hugh/Hinge apd recordings, 2 strand + notches/1.tdms'
N_SAMPLE = 1.33                 # Initial water assumption; set the actual sample medium.
N_IMMERSION = 1.515
NA_OUT, NA_HOLE = 1.30, 0.39    # Polarcam APD path, not the separate APD microscope.
RAW_OFFSETS_V = [0., 0., 0., 0.]       # Measured offsets only, logical order [0,90,45,135].
RESIDUAL_INVERSE_GAINS = [1., 1., 1., 1.]  # Explicit multipliers; no per-hinge fitting.
ADC_RAILS_V = None              # Unknown: saturation is NOT assessed. Set documented (low,high) rails if available.

OVERVIEW_BLOCK_SAMPLES = 100    # Average intensities before recovering overview angles.
PREVIEW_AND_FIT_SAMPLES = 60000 # Uniformly sampled native indices, fixed seed; not an average.
RANDOM_SEED = 20261017
PHI_CUT_DEG = None             # None: choose a low-occupancy 180-degree branch for display/geometry.
AVERAGING_BLOCKS = (1, 10, 100, 1000)
ZOOM_CENTER_S = None           # None: largest adjacent overview theta change in the first 5 seconds.
ZOOM_WIDTHS_S = (0.05, 0.005, 0.0006)
ZOOM_OVERLAY_SAMPLES = 20      # Extra intensity-mean overlay in the two wider native zooms.
DYNAMICS_WINDOW_S = (0., 5.)
WELCH_SEGMENT_SAMPLES = 65536
SAVE_FIGURES = True

OUT = WORK / 'outputs' / FILE.stem
OUT.mkdir(parents=True, exist_ok=True)
MODEL = theta_model(N_SAMPLE, label='APD Fresnel + BFP + circular hole',
                    na_out=NA_OUT, na_in=NA_HOLE, n_immersion=N_IMMERSION)

def show(fig, name):
    if SAVE_FIGURES:
        fig.savefig(OUT / f'{name}.png', dpi=220, facecolor='white')
        fig.savefig(OUT / f'{name}.svg', facecolor='white')
    display(fig)
    plt.close(fig)

def table(rows, headings):
    import html
    head = ''.join('<th>'+html.escape(str(x))+'</th>' for x in headings)
    body = ''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)
    display(HTML('<table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table>'))
'''),
    md(r'''## 2. Read the recording and show the processing choices

TDMS channels are identified by their `ai` names: **ai0 = 90°, ai1 = 45°, ai2 = 135°, ai3 = 0°**. npTDMS returns scaled voltages. The notebook then uses logical order **[0°, 90°, 45°, 135°]**:

1. Subtract any independently measured raw-channel offsets.
2. Multiply by any explicitly supplied residual inverse gains (default all 1).
3. Apply Hugh's supplied inverse matrix once.
4. Calculate $X=(I_0-I_{90})/(I_0+I_{90})$, $Y=(I_{45}-I_{135})/(I_{45}+I_{135})$ and $r=\sqrt{X^2+Y^2}$.
5. Recover $\theta=\arcsin\sqrt{Ar/(C-Br)}$ and $\phi=\tfrac12\operatorname{atan2}(Y,X)$.

Non-finite/negative corrected signals or non-positive pair sums invalidate photometry. Radii above the model limit invalidate θ; they are **not clipped to 90°**. φ is undefined at exactly r = 0. A documented raw ADC rail hit is excluded when rails are supplied; lack of rail metadata does not establish absence of saturation.

θ is measured from optical z, not automatically the hinge opening angle. φ is modulo 180°; the sign of the out-of-plane tilt is unresolved. The branch used below is a representative choice, not a physical resolution of those ambiguities. See [the shared model documentation](../../notes/angle_reconstruction.md).
'''),
    code('''recording = apd.Recording(FILE, MODEL, RAW_OFFSETS_V, RESIDUAL_INVERSE_GAINS, ADC_RAILS_V)
table([
    ('Input', str(FILE.relative_to(REPO))),
    ('Native samples', f'{recording.n:,}'),
    ('Sampling', f'{1/recording.dt:,.3f} Hz; {recording.dt*1e6:.6g} µs per sample'),
    ('Duration', f'{recording.n*recording.dt:.6f} s'),
    ('Acquisition timestamp', recording.metadata['acquisition_start']),
    ('Overview', f'{OVERVIEW_BLOCK_SAMPLES} samples = {OVERVIEW_BLOCK_SAMPLES*recording.dt*1e6:g} µs intensity means'),
    ('Raw offsets (V)', RAW_OFFSETS_V),
    ('Additional inverse-gain multipliers', RESIDUAL_INVERSE_GAINS),
    ('ADC saturation', 'NOT ASSESSED: no documented rails supplied' if ADC_RAILS_V is None else ADC_RAILS_V),
    ('Optical r limit', f"{MODEL['r_max']:.9f}"),
], ['Item', 'Value'])
print('Applied matrix in [0,90,45,135] order:')
print(apd.polarcam_apd_inverse())
print('Optical coefficients:', {k: MODEL[k] for k in ('A','B','C','n_medium','n_immersion','na_out','na_hole')})
'''),
    md('''## 3. Build the overview and fit one rotation axis

Overview traces average **corrected intensities first**, then reconstruct angles. All complete blocks are retained. Separately, a reproducible uniform sample of native observations supplies the display cloud and cone fit; no time averaging is used for that fit.

The fit minimizes angular distance to a small circle on the unit sphere. It uses neither a desired hinge angle nor a constant-speed assumption. The same global axis is used throughout; five independent time-section fits provide a descriptive stability check. A short arc or several different motion paths can make a single-axis fit misleading.
'''),
    code('''run = apd.prepare(recording, OVERVIEW_BLOCK_SAMPLES, PREVIEW_AND_FIT_SAMPLES, RANDOM_SEED, PHI_CUT_DEG)
fit = run['fit']
table([
    ('Native points used in global fit', f"{fit['samples']:,}"),
    ('Chosen phi branch', f"{np.degrees(run['cut']):.2f}° to {np.degrees(run['cut'])+180:.2f}°"),
    ('Fitted axis theta from optical z', f"{fit['axis_theta_deg']:.3f}°"),
    ('Cone half-angle', f"{fit['cone_half_angle_deg']:.3f}°"),
    ('Angular RMS distance from cone', f"{fit['rms_deg']:.3f}°"),
    ('Overview tail omitted', f"{run['overview_discarded_tail_samples']} native samples"),
], ['Fit / display choice', 'Result'])
'''),
    md('''## 4. Signal and calibration checks

The time traces use the configured overview averaging. The X/Y cloud is sampled from native data. Corrected pair sums should be approximately equal; agreement is a consistency check, not proof of correct angles. Raw units are volts, and corrected units are voltage-equivalent signal, not photon counts.

No background is estimated from the hinge trace and no extra gains are optimized to make this plot look balanced.
'''),
    code("show(apd.calibration_plot(run), '01_calibration')"),
    md(r'''## 5. Full time traces

β is the angle around the fitted axis. Its horizontal reference is $x′\propto n\times z$, with $y′=n\times x′$. The unmeasured attachment offset between rod and hinge arm prevents automatically treating β as an absolute opening angle. Missing θ/β values remain gaps.
'''),
    code("show(apd.overview_plot(run), '02_overview')"),
    md(r'''## 6. Native distributions: every sample, with explicit denominators

This pass streams **all native samples**. It also accumulates the averaging comparison without saving millions of reconstructed rows to disk.

- The ordinary histograms show **percent of valid observations per bin**. Observations are correlated samples from one rod, not independent rods or independent events.
- The relative-to-isotropy panel divides each θ-bin probability by $\cos\theta_\mathrm{low}-\cos\theta_\mathrm{high}$. Its isotropic baseline is 1.
- The map densities use exact angular-bin solid angles, $\Delta\Omega=(\cos\theta_\mathrm{low}-\cos\theta_\mathrm{high})\Delta\phi$. Values are **probability per steradian**, conditional on validity. This is a geometric normalization, not a correction for detection bias or instrument noise.
- All density mass is retained. The map viewport follows occupied bins; no unreported percentile crop is applied.
'''),
    code('''hist = apd.histogram_all(run, AVERAGING_BLOCKS)
table([(key.replace('_',' '), f'{hist[key]:,}', f'{100*hist[key]/recording.n:.6f}%')
       for key in ('native_samples','photo_valid','theta_valid','orientation_valid','above_model')],
      ['Native-sample audit', 'Count', '% of all samples'])
if ADC_RAILS_V is None:
    print('Saturation remains unassessed. Observed per-channel voltage ranges:', run['raw_range_V'])
else:
    print('Raw rail-hit samples excluded:', hist['saturation_flagged'])
show(apd.distribution_plot(run), '03_native_distributions')
'''),
    md(r'''## 7. Stereographic orientation density

Projection: $(u,v)=2(x,y)/(1+z)$, so radial distance is $2\tan(\theta/2)$; the equator has radius 2. This radius is **not anisotropy r**. The left map uses optical coordinates; the right rotates the same measured orientations into the fitted-axis frame. The dashed curve on the right is the fitted cone.

Neither map forces observations onto a circle. Their colour bars are labelled separately. A different branch can alter the apparent geometry, so a fitted axis remains conditional on the chosen optical branch.
'''),
    code("show(apd.density_plot(run), '04_stereographic_density')"),
    md('''## 8. Unit sphere and rotation geometry

The same sampled native orientations are shown in both frames, coloured by time. The orange arrow is the rotation axis and the blue arrow is the horizontal reference. The dashed full circle is a fitted geometric extension; unvisited portions are not measured motion.
'''),
    code("show(apd.geometry_plot(run), '05_unit_sphere')"),
    md('''## 9. Nested time zooms

If no centre was supplied, choose the largest adjacent change in overview θ during the first five seconds. This is a reproducible **illustration-selection rule**, not event detection, evidence for discrete states, or a dwell-time estimate. Set `ZOOM_CENTER_S` to inspect any other part of the record.

Only the full-record top row is averaged as in the overview. The other rows show native samples; the two wider zooms additionally show a separately labelled intensity-average overlay. The narrowest view has no smoothing.
'''),
    code('''if ZOOM_CENTER_S is None:
    a = run['overview']
    score = np.abs(np.diff(a['theta']))
    eligible = a['valid'][:-1] & a['valid'][1:] & (a['t'][1:] <= min(5., recording.n*recording.dt))
    score[~eligible] = -np.inf
    if not np.isfinite(score).any():
        raise ValueError('No valid example window; choose ZOOM_CENTER_S manually.')
    j = int(np.argmax(score))
    zoom_center = float((a['t'][j]+a['t'][j+1])/2)
else:
    zoom_center = float(ZOOM_CENTER_S)
print(f'Example centre: {zoom_center:.9f} s; native zoom widths: {ZOOM_WIDTHS_S} s')
show(apd.nested_plot(run, zoom_center, ZOOM_WIDTHS_S, ZOOM_OVERLAY_SAMPLES), '06_nested_windows')
'''),
    md('''## 10. Inspect one short native interval

Angles, corrected channel signals, X/Y and the orientation path all come from the **same unaveraged interval**. Time colours in the two path panels correspond to the trace times. Connected points show sample order, not a fitted transition.
'''),
    code('''inspection_start = max(0., zoom_center - .0003)
show(apd.window_plot(run, inspection_start, 600.), '07_native_inspector')
'''),
    md('''## 11. How much does intensity averaging change the distribution?

Each curve uses all complete blocks at its own averaging duration, then applies the same recovery pipeline. This deliberately changes the measurement: a rod moving within a block can give an averaged polarization that is not its mean orientation. It is a sensitivity comparison, not a way to select the most attractive curve. Invalid fractions and discarded tail samples are exported.
'''),
    code("show(apd.averaging_plot(run), '08_averaging_sensitivity')"),
    md('''## 12. Is a fixed-axis description adequate?

Residuals depend on both time and position along the arc. The five section fits below use the same phi branch as the global fit. Differences can reflect changing paths, limited arc coverage, noise or model error; they are not automatically mechanical axis motion. These block results are **not confidence intervals**.
'''),
    code('''show(apd.fit_diagnostic_plot(run), '09_axis_fit_checks')
table([(f"{z['time_start_s']:.3f}–{z['time_end_s']:.3f}", f"{z['axis_theta_deg']:.2f}",
        f"{z['cone_half_angle_deg']:.2f}", f"{z['residual_rms_deg']:.2f}", f"{z['axis_difference_deg']:.2f}")
       for z in run['fit_blocks']],
      ['Time (s)', 'Axis θ₀ (°)', 'Cone half-angle (°)', 'RMS residual (°)', 'Axis difference from global fit (°)'])
'''),
    md('''## 13. Exploratory dynamics

These are additional inspection plots, not required publication panels. They do not classify the motion as Brownian or fit dwell states.

- **Power spectra:** Welch averages spectra from overlapping time segments. A Hann window tapers the ends of each segment to reduce spectral leakage. The y-axis is power **per Hz**, not FFT amplitude; angular spectra are in deg²/Hz. DC is omitted on the log axis. Detector bandwidth and noise can shape these curves.
- **Autocorrelation:** how similar X/Y fluctuations remain after a time lag.
- **Mean squared angular increments:** how much θ or β changes over each lag. For β this uses the shortest circular difference, bounded by ±180°, not accumulated rotation. A short-lag plateau can include measurement noise; curvature alone does not identify a mechanical model.

The calculation uses the longest contiguous valid portion of the requested interval, with no interpolation across invalid points. Its actual time span and frequency spacing are printed below. The linear β spectrum is omitted if that interval crosses the selected beta branch; the circular increments remain available. Axis-relative quantities depend on the quality of the cone fit and can be unstable near its axis. These stationary summaries can also be misleading across changes of state.
'''),
    code('''dynamics_end = min(DYNAMICS_WINDOW_S[1], recording.n*recording.dt)
fig, dynamics_report = apd.dynamics_plot(run, DYNAMICS_WINDOW_S[0], dynamics_end, WELCH_SEGMENT_SAMPLES)
show(fig, '10_exploratory_dynamics')
print(json.dumps(dynamics_report, indent=2))
'''),
    md('''## 14. Reproducibility and numerical exports

`summary.json` records source hash, actual processing settings, optical parameters, validity counts, fit details and limitations. `native_histograms.npz` contains all-sample histogram counts and edges. `overview.csv` is explicitly the configured intensity-averaged overview, not native data. Exported SVGs keep labels editable; dense plots are rasterized within them to keep files manageable.

No raw input is changed. Do not treat a plausible cone, good pair-sum balance, or a peak in a histogram as validation of a unique DNA structure. No automatic dwell-state assignment, absolute hinge opening calibration, rate model or kinetic conclusion is made in this draft.
'''),
    code('''settings = dict(input_relative_to_repo=str(FILE.relative_to(REPO)) if FILE.is_relative_to(REPO) else str(FILE),
                overview_block_samples=OVERVIEW_BLOCK_SAMPLES, preview_and_fit_samples=PREVIEW_AND_FIT_SAMPLES,
                random_seed=RANDOM_SEED, requested_phi_cut_deg=PHI_CUT_DEG,
                requested_zoom_center_s=ZOOM_CENTER_S, actual_zoom_center_s=zoom_center,
                zoom_widths_s=ZOOM_WIDTHS_S, zoom_overlay_samples=ZOOM_OVERLAY_SAMPLES,
                averaging_blocks=AVERAGING_BLOCKS, dynamics_window_s=DYNAMICS_WINDOW_S)
summary = apd.save_summary(run, OUT, settings)
print('Saved figures and numerical exports to:', OUT)
print('Source SHA256:', summary['source_sha256'])
assert hist['native_samples'] == recording.n
assert int(hist['lab'].sum()) == int(hist['relative'].sum()) == hist['orientation_valid']
print('Audit passed: every native sample accounted for; both maps contain the same valid observations.')
'''),
    md('''## 15. Optional interactive native-window inspector

In the live notebook, enter a start time and width, then click **Update native inspection**. This only inspects the requested interval; it does not change the saved distributions, fit or example selection. The static HTML preview shows controls but cannot run Python callbacks.
'''),
    code('''import ipywidgets as widgets
start_control = widgets.FloatText(value=inspection_start, description='Start (s):')
width_control = widgets.FloatText(value=600., description='Width (µs):')
inspect_button = widgets.Button(description='Update native inspection', layout=widgets.Layout(width='230px'))
inspection_output = widgets.Output()

def update_inspection(_):
    with inspection_output:
        inspection_output.clear_output(wait=True)
        try:
            fig = apd.window_plot(run, start_control.value, width_control.value)
            display(fig); plt.close(fig)
        except ValueError as error:
            print(error)

inspect_button.on_click(update_inspection)
display(widgets.VBox([widgets.HBox([start_control, width_control]), inspect_button, inspection_output]))
'''),
    ]
    return nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'name':'python3', 'display_name':'Python 3 (select Polarcam .venv)', 'language':'python'},
        'language_info': {'name':'python', 'version':sys.version.split()[0]},
        'title':'APD recording analysis — working draft'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-execute', action='store_true')
    args = parser.parse_args()
    nb = notebook()
    path = HERE/'APD_recording_analysis.ipynb'
    nbf.write(nb, path)
    if args.no_execute:
        print(path); return
    kernel_dir = HERE/'runtime/share/jupyter/kernels/polarcam-apd-draft'
    kernel_dir.mkdir(parents=True, exist_ok=True)
    spec = {'argv':[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name':'Polarcam APD analysis (.venv)', 'language':'python',
            'env':{'PYTHONIOENCODING':'utf-8'}}
    (kernel_dir/'kernel.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
    os.environ['JUPYTER_PATH'] = str(HERE/'runtime/share/jupyter')+os.pathsep+os.environ.get('JUPYTER_PATH','')
    started = time.monotonic()
    client = NotebookClient(nb, timeout=900, kernel_name='polarcam-apd-draft',
                            resources={'metadata':{'path':str(HERE)}}, store_widget_state=True)
    client.on_cell_start = lambda cell, cell_index: print(f'Cell {cell_index+1}/{len(nb.cells)}: {cell.cell_type}', flush=True)
    try:
        client.execute()
    finally:
        nbf.write(nb, path)
    errors = [output for cell in nb.cells if cell.cell_type == 'code' for output in cell.get('outputs', [])
              if output.output_type == 'error']
    if errors:
        raise RuntimeError(f'{len(errors)} notebook cell errors')
    backup = HERE/'executed_notebooks'; backup.mkdir(exist_ok=True)
    nbf.write(nb, backup/'file_1_executed.ipynb')
    exporter = HTMLExporter(template_name='lab')
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    body, _ = exporter.from_notebook_node(nb)
    (HERE/'preview.html').write_text(body, encoding='utf-8')
    print(f'Executed all cells in {time.monotonic()-started:.1f} s. Notebook: {path}', flush=True)
    print('HTML:', HERE/'preview.html', flush=True)


if __name__ == '__main__':
    main()
