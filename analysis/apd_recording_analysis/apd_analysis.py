"""Reusable APD recording analysis, using the maintained Polarcam optics model.

The notebook exposes settings and each analysis stage. This module holds TDMS
I/O, geometry and plotting utilities. Native distributions are streamed over
every sample; display/fit sampling and intensity averaging are kept separate.
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
from nptdms import TdmsFile
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import welch
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from polarcam.optics import (theta_model, theta_from_radius, radius_from_theta,
                            correct_polarcam_apd, polarcam_apd_inverse,
                            pair_sum_imbalance)

CHANNELS = ("0", "90", "45", "135")
ACQUISITION = {"0": 3, "90": 0, "45": 1, "135": 2}
PALETTE = ["#177b9a", "#df8035", "#3c986b", "#9466a6"]


def recover(corrected, model, excluded=None):
    c = np.asarray(corrected, float)
    sx, sy = c[:, 0]+c[:, 1], c[:, 2]+c[:, 3]
    photo = np.isfinite(c).all(1) & (c >= 0).all(1) & (sx > 0) & (sy > 0)
    if excluded is not None:
        photo &= ~excluded
    x = np.divide(c[:, 0]-c[:, 1], sx, out=np.full(len(c), np.nan), where=photo)
    y = np.divide(c[:, 2]-c[:, 3], sy, out=np.full(len(c), np.nan), where=photo)
    r = np.hypot(x, y)
    theta = theta_from_radius(r, model['A'], model['B'], model['C'])
    phi = np.where(photo & (r > 0), np.arctan2(y, x)/2, np.nan)
    valid = np.isfinite(theta) & np.isfinite(phi)
    return dict(x=x, y=y, r=r, theta=theta, phi=phi, valid=valid, photo=photo,
                total=c.sum(1), balance=pair_sum_imbalance(c))


class Recording:
    """Read scaled channel voltages by verified ai names, never file-list position."""
    def __init__(self, path, model=None, raw_offsets=None, residual_gains=None,
                 adc_rails=None, chunk_samples=250000):
        self.path = Path(path).resolve()
        self.model = theta_model() if model is None else model
        self.offsets = np.zeros(4) if raw_offsets is None else np.asarray(raw_offsets, float)
        self.gains = np.ones(4) if residual_gains is None else np.asarray(residual_gains, float)
        if self.offsets.shape != (4,) or not np.isfinite(self.offsets).all():
            raise ValueError("Provide four finite raw-channel offsets in [0,90,45,135] order.")
        correct_polarcam_apd(np.ones((1, 4)), self.gains)  # Validate settings.
        self.rails = None if adc_rails is None else np.asarray(adc_rails, float)
        if self.rails is not None and (self.rails.shape != (2,) or not np.isfinite(self.rails).all()
                                       or self.rails[0] >= self.rails[1]):
            raise ValueError("ADC rails must be a finite (low,high) pair in volts, or None.")
        self.chunk = int(chunk_samples)
        with TdmsFile.open(self.path) as f:
            matches = []
            for group in f.groups():
                by_ai = {}
                for ch in group.channels():
                    match = re.search(r'(?:^|/)ai([0-3])$', ch.name)
                    if match:
                        by_ai[int(match.group(1))] = ch
                if set(by_ai) == {0, 1, 2, 3}:
                    matches.append((group, by_ai))
            if len(matches) != 1:
                raise ValueError("Expected one unambiguous group with ai0..ai3. Inspect this TDMS mapping.")
            group, by_ai = matches[0]
            self.group = group.name
            selected = [by_ai[ACQUISITION[k]] for k in CHANNELS]
            self.names = [c.name for c in selected]
            self.n = len(selected[0])
            self.dt = float(selected[0].properties['wf_increment'])
            if not np.isfinite(self.dt) or self.dt <= 0:
                raise ValueError("Missing or invalid sample interval.")
            self.t0 = float(selected[0].properties.get('wf_start_offset', 0.))
            for c in selected:
                if len(c) != self.n or not np.isclose(float(c.properties['wf_increment']), self.dt,
                                                      rtol=1e-10, atol=0):
                    raise ValueError("Channel lengths or sampling intervals differ.")
                if float(c.properties.get('wf_start_offset', 0.)) != self.t0:
                    raise ValueError("Channel time offsets differ.")
                if c.properties.get('wf_start_time') != selected[0].properties.get('wf_start_time'):
                    raise ValueError("Channel start timestamps differ.")
                if c.properties.get('unit_string', '').lower() not in ('volts', 'v'):
                    raise ValueError("This draft expects scaled voltage channels; confirm units first.")
            self.metadata = dict(source=str(self.path), samples=self.n, dt_s=self.dt,
                sample_rate_hz=1/self.dt, duration_s=self.n*self.dt,
                last_sample_time_s=(self.n-1)*self.dt,
                acquisition_start=str(selected[0].properties.get('wf_start_time')),
                tdms_start_offset_s=self.t0, analysis_time_origin="first stored sample = 0 s",
                channel_names_in_logical_order=self.names, logical_order=list(CHANNELS),
                units="Volts returned by npTDMS after the stored NI scaling",
                raw_offsets_V=self.offsets.tolist(), residual_inverse_gains=self.gains.tolist(),
                adc_rails_V=None if self.rails is None else self.rails.tolist(),
                optical_model=self.model, correction_matrix=polarcam_apd_inverse().tolist())

    def saturation(self, raw):
        if self.rails is None:
            return np.zeros(len(raw), dtype=bool)
        return np.any((raw <= self.rails[0]) | (raw >= self.rails[1]), axis=1)

    def correct(self, raw):
        return correct_polarcam_apd(raw-self.offsets, self.gains)

    def chunks(self, multiple=1):
        size = max(multiple, self.chunk//multiple*multiple)
        with TdmsFile.open(self.path) as f:
            channels = [f[self.group][name] for name in self.names]
            for start in range(0, self.n, size):
                stop = min(self.n, start+size)
                yield start, np.column_stack([c[start:stop] for c in channels])

    def window(self, start_s, end_s):
        if not 0 <= start_s < end_s <= self.n*self.dt+1e-10:
            raise ValueError(f"Use 0 <= start < end <= {self.n*self.dt:.6f} s.")
        start = max(0, int(np.ceil(start_s/self.dt-1e-9)))
        stop = min(self.n, int(np.ceil(end_s/self.dt-1e-9)))
        with TdmsFile.open(self.path) as f:
            raw = np.column_stack([f[self.group][name][start:stop] for name in self.names])
        if len(raw) < 2:
            raise ValueError("Window contains fewer than two samples.")
        c = self.correct(raw)
        return dict(t=np.arange(start, stop)*self.dt, raw=raw, corrected=c,
                    **recover(c, self.model, self.saturation(raw)))


def vectors(theta, phi):
    return np.column_stack((np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)))


def wrap(phi, cut, period=np.pi):
    return (phi-cut) % period+cut


def low_occupancy_cut(phi, period=np.pi):
    """Deterministic display branch; not a physical degeneracy resolution."""
    phi = phi[np.isfinite(phi)]
    h, edges = np.histogram(phi % period, bins=360, range=(0, period))
    smooth = gaussian_filter1d(h.astype(float), 4, mode='wrap')
    k = np.argmin(smooth)
    return float((edges[k]+edges[k+1])/2)


def cone_fit(points):
    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 50:
        raise ValueError("At least 50 valid orientations required for this descriptive fit.")
    eigvals, eigvecs = np.linalg.eigh(np.cov(p.T))
    seed = eigvecs[:, 0]
    def normal(q):
        return np.array([np.sin(q[0])*np.cos(q[1]), np.sin(q[0])*np.sin(q[1]), np.cos(q[0])])
    def residual(q):
        return np.arccos(np.clip(p@normal(q), -1, 1))-q[2]
    starts = [np.array([np.arccos(np.clip(seed[2], -1, 1)), np.arctan2(seed[1], seed[0]),
                        np.mean(np.arccos(np.clip(p@seed, -1, 1)))])]
    starts += [np.array([np.pi/2, az, np.pi/2]) for az in (0, np.pi/2)]
    results = [least_squares(residual, q, max_nfev=180, ftol=1e-10, xtol=1e-10, gtol=1e-10)
               for q in starts]
    best = min(results, key=lambda r: np.sum(r.fun**2))
    if not best.success:
        raise RuntimeError("Cone fit did not converge; inspect the trajectory.")
    n = normal(best.x)
    if n[2] < 0:
        n = -n
    angle = np.arccos(np.clip(p@n, -1, 1))
    alpha = angle.mean()
    xp = np.cross(n, [0., 0, 1])
    if np.linalg.norm(xp) < 1e-8:
        xp = np.array([1., 0, 0])
    xp /= np.linalg.norm(xp)
    rotation = np.column_stack((xp, np.cross(n, xp), n))
    q = p@rotation
    beta = np.arctan2(q[:, 1], q[:, 0])
    beta_cut = low_occupancy_cut(beta, 2*np.pi)
    if beta_cut > np.pi:
        beta_cut -= 2*np.pi
    wrapped = wrap(beta, beta_cut, 2*np.pi)
    return dict(n=n, rotation=rotation, alpha=float(alpha), beta_cut=beta_cut,
                rms_deg=float(np.degrees(np.sqrt(np.mean((angle-alpha)**2)))),
                axis_theta_deg=float(np.degrees(np.arccos(n[2]))),
                axis_phi_deg=float(np.degrees(np.arctan2(n[1], n[0]))),
                cone_half_angle_deg=float(np.degrees(alpha)), samples=len(p),
                beta_span_1_99_deg=np.degrees(np.percentile(wrapped, [1, 99])).tolist(),
                covariance_eigenvalues=eigvals.tolist(), success=bool(best.success))


def relative_angles(a, cut, fit):
    p = vectors(a['theta'], wrap(a['phi'], cut))
    q = p@fit['rotation']
    theta_prime = np.arccos(np.clip(q[:, 2], -1, 1))
    beta = wrap(np.arctan2(q[:, 1], q[:, 0]), fit['beta_cut'], 2*np.pi)
    theta_prime[~a['valid']] = np.nan
    beta[~a['valid']] = np.nan
    return theta_prime, beta, p, q


def prepare(rec, overview_block=100, preview_size=60000, seed=20261017, phi_cut_deg=None):
    block = int(overview_block)
    if block < 1 or block > rec.n:
        raise ValueError("Invalid overview block size.")
    rng = np.random.default_rng(seed)
    preview_indices = np.sort(rng.choice(rec.n, min(rec.n, preview_size), replace=False))
    preview_raw = np.empty((len(preview_indices), 4))
    means, raw_means, times, bad_blocks = [], [], [], []
    raw_min, raw_max = np.full(4, np.inf), np.full(4, -np.inf)
    for start, raw in rec.chunks(block):
        lo, hi = np.searchsorted(preview_indices, [start, start+len(raw)])
        preview_raw[lo:hi] = raw[preview_indices[lo:hi]-start]
        raw_min = np.minimum(raw_min, np.nanmin(raw, axis=0))
        raw_max = np.maximum(raw_max, np.nanmax(raw, axis=0))
        used = len(raw)//block*block
        if not used:
            continue
        avg = raw[:used].reshape(-1, block, 4).mean(1)
        means.append(rec.correct(avg))
        raw_means.append(avg)
        times.append((start+np.arange(len(avg))*block+(block-1)/2)*rec.dt)
        bad_blocks.append(rec.saturation(raw[:used]).reshape(-1, block).any(1))
    raw_average, corrected = np.concatenate(raw_means), np.concatenate(means)
    overview = dict(t=np.concatenate(times), raw=raw_average, corrected=corrected,
                    **recover(corrected, rec.model, np.concatenate(bad_blocks)))
    c = rec.correct(preview_raw)
    preview = dict(t=preview_indices*rec.dt, raw=preview_raw, corrected=c,
                   **recover(c, rec.model, rec.saturation(preview_raw)))
    cut = low_occupancy_cut(preview['phi'][preview['valid']]) if phi_cut_deg is None else np.deg2rad(phi_cut_deg)
    points = vectors(preview['theta'][preview['valid']], wrap(preview['phi'][preview['valid']], cut))
    fit = cone_fit(points)
    blocks = []
    for indices in np.array_split(np.arange(len(preview['t'])), 5):
        good = indices[preview['valid'][indices]]
        if len(good) < 50:
            continue
        points = vectors(preview['theta'][good], wrap(preview['phi'][good], cut))
        f = cone_fit(points)
        blocks.append(dict(time_start_s=float(preview['t'][indices[0]]), time_end_s=float(preview['t'][indices[-1]]),
                           axis_theta_deg=f['axis_theta_deg'], cone_half_angle_deg=f['cone_half_angle_deg'],
                           residual_rms_deg=f['rms_deg'],
                           axis_difference_deg=float(np.degrees(np.arccos(np.clip(abs(f['n']@fit['n']), -1, 1))))))
    return dict(rec=rec, overview=overview, preview=preview, cut=cut, fit=fit, fit_blocks=blocks,
                overview_block=block, preview_seed=seed,
                raw_range_V=np.column_stack((raw_min, raw_max)).tolist(),
                overview_discarded_tail_samples=rec.n % block)


def histogram_all(run, averaging_blocks=(1, 10, 100, 1000)):
    rec, cut, fit = run['rec'], run['cut'], run['fit']
    blocks = tuple(sorted(set(int(k) for k in averaging_blocks)))
    if any(k < 1 for k in blocks):
        raise ValueError("Averaging block sizes must be positive integers.")
    multiple = int(np.lcm.reduce(blocks))
    if multiple > rec.chunk:
        raise ValueError("Averaging block least common multiple exceeds chunk size.")
    theta_edges = np.deg2rad(np.arange(0, 92, 2))
    r_edges = np.linspace(0, 1.5, 151)
    lab_th = np.linspace(0, np.pi/2, 181)
    lab_ph = np.linspace(cut, cut+np.pi, 181)
    rel_th = np.linspace(0, np.pi, 361)
    rel_ph = np.linspace(fit['beta_cut'], fit['beta_cut']+2*np.pi, 361)
    hist = dict(r_edges=r_edges, theta_edges=theta_edges, r=np.zeros(150, np.int64),
                theta=np.zeros(45, np.int64), lab=np.zeros((180, 180), np.int64),
                relative=np.zeros((360, 360), np.int64), lab_theta_edges=lab_th, lab_phi_edges=lab_ph,
                relative_theta_edges=rel_th, relative_phi_edges=rel_ph,
                native_samples=0, photo_valid=0, theta_valid=0, orientation_valid=0,
                above_model=0, saturation_flagged=0, averaging={k:dict(counts=np.zeros(45, np.int64),
                    total=0, valid=0, tail=rec.n % k) for k in blocks})
    for _, raw in rec.chunks(multiple):
        c = rec.correct(raw)
        saturated = rec.saturation(raw)
        a = recover(c, rec.model, saturated)
        hist['native_samples'] += len(c)
        hist['photo_valid'] += int(a['photo'].sum())
        hist['theta_valid'] += int(np.isfinite(a['theta']).sum())
        hist['orientation_valid'] += int(a['valid'].sum())
        hist['above_model'] += int(np.count_nonzero(a['photo'] & (a['r'] > rec.model['r_max'])))
        hist['saturation_flagged'] += int(saturated.sum())
        hist['r'] += np.histogram(a['r'][a['photo']], r_edges)[0]
        hist['theta'] += np.histogram(a['theta'][np.isfinite(a['theta'])], theta_edges)[0]
        ok = a['valid']
        hist['lab'] += np.histogram2d(a['theta'][ok], wrap(a['phi'][ok], cut), bins=(lab_th, lab_ph))[0].astype(np.int64)
        thp, beta, _, _ = relative_angles(a, cut, fit)
        hist['relative'] += np.histogram2d(thp[ok], beta[ok], bins=(rel_th, rel_ph))[0].astype(np.int64)
        for k in blocks:
            used = len(c)//k*k
            if not used:
                continue
            b = a if k == 1 else recover(c[:used].reshape(-1, k, 4).mean(1), rec.model,
                                        saturated[:used].reshape(-1, k).any(1))
            good = np.isfinite(b['theta'])
            entry = hist['averaging'][k]
            entry['total'] += len(b['theta'])
            entry['valid'] += int(good.sum())
            entry['counts'] += np.histogram(b['theta'][good], theta_edges)[0]
    assert hist['native_samples'] == rec.n
    assert hist['theta'].sum() == hist['theta_valid']
    assert hist['lab'].sum() == hist['relative'].sum() == hist['orientation_valid']
    assert hist['r'].sum() == hist['photo_valid']
    run['hist'] = hist
    return hist


def solid_angles(theta_edges, phi_edges):
    return (np.cos(theta_edges[:-1])-np.cos(theta_edges[1:]))[:, None]*np.diff(phi_edges)[None, :]


def stereo(v):
    return 2*v[..., :2]/(1+v[..., 2:3])


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.titlesize':11,
                         'axes.titlelocation':'left', 'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42, 'svg.fonttype':'none', 'figure.dpi':110,
                         'savefig.dpi':220, 'path.simplify':False})


def finish(fig, run, title, subtitle=None):
    fig.suptitle(f"{run['rec'].path.stem} · {title}", fontsize=14)
    if subtitle:
        fig.text(.5, .01, subtitle, ha='center', fontsize=9, color='.3')
    return fig


def calibration_plot(run):
    o, p, model = run['overview'], run['preview'], run['rec'].model
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    for j, label in enumerate(CHANNELS):
        axs[0, 0].plot(o['t'], o['raw'][:, j], lw=.5, color=PALETTE[j], label=label+'°', rasterized=True)
        axs[0, 1].plot(o['t'], o['corrected'][:, j], lw=.5, color=PALETTE[j], label=label+'°', rasterized=True)
    axs[0, 0].set(title='Recorded channels · stored NI scaling applied', ylabel='Measured voltage (V)')
    axs[0, 1].set(title='After offsets, explicit gains and supplied matrix', ylabel='Corrected signal (V-equivalent)')
    for ax in axs[0]:
        ax.set_xlabel('Time (s)'); ax.legend(ncol=4, fontsize=8)
    raw_balance = pair_sum_imbalance(o['raw']-run['rec'].offsets)
    axs[1, 0].plot(o['t'], raw_balance, color='.65', lw=.5, label='Before correction', rasterized=True)
    axs[1, 0].plot(o['t'], o['balance'], color=PALETTE[0], lw=.5, label='After correction', rasterized=True)
    axs[1, 0].axhline(0, color='black', ls=':', lw=.7)
    axs[1, 0].set(title='Pair-sum consistency', xlabel='Time (s)', ylabel='(I₀+I₉₀ − I₄₅−I₁₃₅) / total')
    axs[1, 0].legend(fontsize=8)
    for a, label, color in ((recover(p['raw']-run['rec'].offsets, model), 'Before correction', '.65'),
                             (p, 'After correction', PALETTE[0])):
        axs[1, 1].scatter(a['x'][::4], a['y'][::4], s=.5, alpha=.3, color=color, label=label, rasterized=True)
    ph = np.linspace(0, 2*np.pi, 361)
    axs[1, 1].plot(model['r_max']*np.cos(ph), model['r_max']*np.sin(ph), 'k:', lw=.8, label='Model r limit')
    axs[1, 1].set(title='Anisotropy · sampled native observations', xlabel='X', ylabel='Y', aspect='equal')
    axs[1, 1].legend(fontsize=8, markerscale=4)
    return finish(fig, run, 'Signal and calibration checks')


def overview_plot(run):
    a, fit = run['overview'], run['fit']
    _, beta, _, _ = relative_angles(a, run['cut'], fit)
    fig, axs = plt.subplots(5, 1, figsize=(12, 10), sharex=True, layout='constrained')
    series = [(np.degrees(a['theta']), 'Optical θ (°)', 'θ from optical z'),
              (np.degrees(wrap(a['phi'], run['cut'])), 'Optical φ (°)', 'φ on one 180° branch'),
              (a['r'], 'Anisotropy r', 'Anisotropy magnitude'),
              (np.degrees(beta), 'Axis-relative β (°)', 'Rotation about the fitted axis'),
              (a['total'], 'Signal (V-equivalent)', 'Sum of four corrected channels')]
    for ax, (y, label, title) in zip(axs, series):
        ax.plot(a['t'], y, color=PALETTE[0], lw=.45, rasterized=True)
        ax.set(ylabel=label, title=title)
        ax.grid(alpha=.2)
    axs[2].axhline(run['rec'].model['r_max'], ls=':', color='.4', lw=.8)
    axs[-1].set(xlabel='Time from first sample (s)', xlim=(0, run['rec'].n*run['rec'].dt))
    ms = run['overview_block']*run['rec'].dt*1000
    return finish(fig, run, f'Overview · {run["overview_block"]}-sample intensity means ({ms:g} ms)')


def distribution_plot(run):
    h, model = run['hist'], run['rec'].model
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    er, et = h['r_edges'], np.degrees(h['theta_edges'])
    axs[0, 0].stairs(h['r']/h['photo_valid']*100, er, color=PALETTE[0])
    axs[0, 0].axvline(model['r_max'], color='.4', ls='--', label=f'r limit = {model["r_max"]:.3f}')
    axs[0, 0].axvspan(model['r_max'], er[-1], color='.9')
    axs[0, 0].set(title='r · every valid photometric sample', xlabel='Anisotropy r', ylabel='% per 0.01 bin', xlim=(0, 1.5))
    axs[0, 0].legend(fontsize=8)
    iso = np.cos(h['theta_edges'][:-1])-np.cos(h['theta_edges'][1:])
    prob = h['theta']/h['theta_valid']
    axs[0, 1].stairs(prob*100, et, label='Observed', color=PALETTE[0])
    axs[0, 1].stairs(iso*100, et, label='3-D isotropic expectation', color='.5', ls='--')
    axs[0, 1].set(title='θ · fraction of valid observations', xlabel='Optical θ (°)', ylabel='% per 2° bin', xlim=(0, 90))
    axs[0, 1].legend(fontsize=8)
    axs[1, 0].stairs(prob/iso, et, color=PALETTE[0])
    axs[1, 0].axhline(1, color='.5', ls='--', label='3-D isotropy')
    axs[1, 0].set(title='θ · divided by the solid-angle expectation', xlabel='Optical θ (°)', ylabel='Relative to isotropy', xlim=(0, 90))
    axs[1, 0].legend(fontsize=8)
    eb = np.degrees(h['relative_phi_edges'])
    hb = h['relative'].sum(0)/h['orientation_valid']*100
    axs[1, 1].stairs(hb, eb, color=PALETTE[1])
    occupied = np.flatnonzero(hb)
    axs[1, 1].set(title='β · rotation around the fitted axis', xlabel='Axis-relative β (°)', ylabel='% per 1° bin',
                  xlim=(eb[max(0, occupied[0]-5)], eb[min(len(eb)-1, occupied[-1]+6)]))
    return finish(fig, run, f'Native distributions · {h["theta_valid"]:,} valid θ samples')


def draw_density(ax, counts, te, pe, total, label, fit_alpha=None):
    occupied = np.argwhere(counts > 0)
    if not len(occupied):
        raise ValueError('No observations for density plot.')
    j0, j1 = max(0, occupied[:, 0].min()-1), min(len(te)-1, occupied[:, 0].max()+2)
    # Only theta rows containing data (plus margin); all phi bins retained.
    te = te[j0:j1+1].copy()
    te[-1] = min(te[-1], np.pi-1e-10)
    z = counts[j0:j1]/total/solid_angles(te, pe)
    th, ph = np.meshgrid(te, pe, indexing='ij')
    rho = 2*np.tan(th/2)
    u, v = rho*np.cos(ph), rho*np.sin(ph)
    positive = z[z > 0]
    mesh = ax.pcolormesh(u, v, np.ma.masked_where(z <= 0, z),
                         norm=LogNorm(vmin=positive.min(), vmax=positive.max()), cmap='magma', rasterized=True)
    # Limits cover every occupied bin, not a hand-picked percentage of mass.
    rows, cols = np.nonzero(counts[j0:j1])
    corners_u = np.r_[u[rows, cols], u[rows+1, cols+1], u[rows, cols+1], u[rows+1, cols]]
    corners_v = np.r_[v[rows, cols], v[rows+1, cols+1], v[rows, cols+1], v[rows+1, cols]]
    xmin, xmax, ymin, ymax = corners_u.min(), corners_u.max(), corners_v.min(), corners_v.max()
    pad = .08*max(xmax-xmin, ymax-ymin)
    for deg in (30, 60, 90, 120):
        ph = np.linspace(pe[0], pe[-1], 501); r = 2*np.tan(np.deg2rad(deg)/2)
        ax.plot(r*np.cos(ph), r*np.sin(ph), lw=.5, color='.65', alpha=.5)
    if fit_alpha is not None:
        ph = np.linspace(pe[0], pe[-1], 501); r = 2*np.tan(fit_alpha/2)
        ax.plot(r*np.cos(ph), r*np.sin(ph), '--', lw=1, color='#27b5c3')
    ax.set(title=label, xlabel='Stereographic u', ylabel='Stereographic v', aspect='equal',
           xlim=(xmin-pad, xmax+pad), ylim=(ymin-pad, ymax+pad))
    return mesh


def density_plot(run):
    h = run['hist']
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5), layout='constrained')
    for ax, key, label in zip(axs, ('lab', 'relative'), ('Optical coordinates', 'Fitted-axis coordinates')):
        mesh = draw_density(ax, h[key], h[key+'_theta_edges'], h[key+'_phi_edges'],
                            h['orientation_valid'], label, run['fit']['alpha'] if key == 'relative' else None)
        fig.colorbar(mesh, ax=ax, label='Conditional density (sr⁻¹)', shrink=.8)
    return finish(fig, run, 'Stereographic density · every valid native observation')


def geometry_plot(run):
    a, fit = run['preview'], run['fit']
    _, _, p, q = relative_angles(a, run['cut'], fit)
    ok = np.flatnonzero(a['valid'])[::3]
    fig = plt.figure(figsize=(12, 6), layout='constrained')
    az = np.linspace(0, 2*np.pi, 361)
    circle = vectors(np.full_like(az, fit['alpha']), az)
    for i, (points, title, rot) in enumerate(((p, 'Optical coordinates', fit['rotation'].T),
                                              (q, 'Fitted-axis coordinates', np.eye(3)))):
        ax = fig.add_subplot(1, 2, i+1, projection='3d')
        for deg in (30, 60, 90, 120, 150):
            ring = vectors(np.full_like(az, np.deg2rad(deg)), az)
            ax.plot(*ring.T, color='.85', lw=.5)
        ax.scatter(*points[ok].T, c=a['t'][ok], s=.5, cmap='viridis', alpha=.5, rasterized=True)
        ax.plot(*(circle@rot).T, 'k--', lw=1)
        n = fit['n'] if i == 0 else np.array([0, 0, 1.])
        xp = fit['rotation'][:, 0] if i == 0 else np.array([1., 0, 0])
        ax.quiver(0, 0, 0, *n, length=1.15, color=PALETTE[1], label='Fitted axis')
        ax.quiver(0, 0, 0, *xp, length=1.1, color=PALETTE[0], label='Horizontal reference x′')
        ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), zlim=(-1.1, 1.1),
               xlabel='x' if i == 0 else 'x′', ylabel='y' if i == 0 else 'y′', zlabel='z' if i == 0 else 'z′', title=title)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(23, 40)
        ax.legend(fontsize=8, loc='lower left')
    return finish(fig, run, f'Cone geometry · axis θ₀={fit["axis_theta_deg"]:.2f}°, cone half-angle={fit["cone_half_angle_deg"]:.2f}°')


def nested_plot(run, center_s, widths_s=(.05, .005, .0006), overlay_samples=20):
    rec = run['rec']
    fig, axs = plt.subplots(1+len(widths_s), 2, figsize=(12, 2.75*(1+len(widths_s))),
                            squeeze=False, layout='constrained')
    o = run['overview']; _, beta, _, _ = relative_angles(o, run['cut'], run['fit'])
    for ax, values, label in zip(axs[0], (o['theta'], beta), ('Optical θ (°)', 'Axis-relative β (°)')):
        ax.plot(o['t'], np.degrees(values), lw=.4, color=PALETTE[0], rasterized=True)
        ax.axvspan(center_s-widths_s[0]/2, center_s+widths_s[0]/2, color=PALETTE[1], alpha=.3)
        ax.set(title=f'Full record · {run["overview_block"]}-sample intensity means', xlabel='Time (s)', ylabel=label)
    for row, width in enumerate(widths_s, 1):
        lo, hi = max(0, center_s-width/2), min(rec.n*rec.dt, center_s+width/2)
        a = rec.window(lo, hi); _, beta, _, _ = relative_angles(a, run['cut'], run['fit'])
        scale, unit = (1e6, 'µs') if width < .001 else (1e3, 'ms')
        for ax, values, label in zip(axs[row], (a['theta'], beta), ('Optical θ (°)', 'Axis-relative β (°)')):
            ax.plot((a['t']-center_s)*scale, np.degrees(values), color=PALETTE[0], lw=.45,
                    marker='.' if row == len(widths_s) else None, ms=2, rasterized=True, label='Native samples')
            ax.set(title=f'{width*1000:g} ms window · {rec.dt*1e6:g} µs native interval',
                   xlabel=f'Time relative to {center_s:.6f} s ({unit})', ylabel=label)
            ax.grid(alpha=.2)
        if overlay_samples > 1 and row < len(widths_s):
            k = int(overlay_samples); used = len(a['t'])//k*k
            b = recover(a['corrected'][:used].reshape(-1, k, 4).mean(1), rec.model,
                        rec.saturation(a['raw'][:used]).reshape(-1, k).any(1))
            _, bb, _, _ = relative_angles(b, run['cut'], run['fit'])
            bt = a['t'][:used].reshape(-1, k).mean(1)
            for ax, values in zip(axs[row], (b['theta'], bb)):
                ax.plot((bt-center_s)*scale, np.degrees(values), color=PALETTE[1], lw=1,
                        label=f'{k*rec.dt*1e6:g} µs intensity means')
                ax.legend(fontsize=8)
    return finish(fig, run, 'Nested time windows · display selection, no state assignment')


def window_plot(run, start_s, width_us):
    a = run['rec'].window(start_s, start_s+width_us*1e-6)
    _, beta, p, _ = relative_angles(a, run['cut'], run['fit'])
    t = (a['t']-start_s)*1e6
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
    for ax, values, title in zip(axs[0], (a['theta'], wrap(a['phi'], run['cut']), beta),
                                 ('Optical θ', 'Optical φ · modulo 180°', 'Axis-relative β')):
        ax.plot(t, np.degrees(values), '.-', ms=2, lw=.5, color=PALETTE[0])
        ax.set(title=title, xlabel='Time from window start (µs)', ylabel='Angle (°)')
    for j, label in enumerate(CHANNELS):
        axs[1, 0].plot(t, a['corrected'][:, j], lw=.6, color=PALETTE[j], label=label+'°')
    axs[1, 0].set(title='Corrected channel signals', xlabel='Time from window start (µs)', ylabel='V-equivalent')
    axs[1, 0].legend(fontsize=8, ncol=2)
    axs[1, 1].plot(a['x'], a['y'], color='.6', lw=.4)
    m = axs[1, 1].scatter(a['x'], a['y'], c=t, s=6, cmap='viridis')
    axs[1, 1].set(title='X/Y path', xlabel='X', ylabel='Y', aspect='equal')
    uv = stereo(p); uv[~a['valid']] = np.nan
    axs[1, 2].plot(*uv.T, color='.6', lw=.4)
    axs[1, 2].scatter(*uv.T, c=t, s=6, cmap='viridis')
    axs[1, 2].set(title='Optical stereographic path', xlabel='u', ylabel='v', aspect='equal')
    fig.colorbar(m, ax=axs[1, 1:], label='Time from window start (µs)', shrink=.8)
    return finish(fig, run, f'Native inspection · {start_s:.6f}–{start_s+width_us*1e-6:.6f} s')


def averaging_plot(run):
    h = run['hist']; fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    edges = np.degrees(h['theta_edges'])
    iso = np.cos(h['theta_edges'][:-1])-np.cos(h['theta_edges'][1:])
    for color, (k, z) in zip(PALETTE, h['averaging'].items()):
        p = z['counts']/z['valid']
        label = f'{k*run["rec"].dt*1e6:g} µs ({k} samples); n={z["valid"]:,}'
        axs[0].stairs(p*100, edges, label=label, color=color)
        axs[1].stairs(p/iso, edges, label=label, color=color)
    axs[0].set(title='Ordinary histogram', xlabel='Optical θ (°)', ylabel='% per 2° bin', xlim=(0, 90))
    axs[1].set(title='Relative to 3-D isotropy', xlabel='Optical θ (°)', ylabel='Relative density', xlim=(0, 90))
    axs[1].axhline(1, color='.5', ls='--', lw=.7)
    axs[0].legend(fontsize=8)
    return finish(fig, run, 'Averaging sensitivity · intensities averaged before angle recovery')


def fit_diagnostic_plot(run):
    a, fit = run['preview'], run['fit']
    thp, beta, _, _ = relative_angles(a, run['cut'], fit)
    residual = np.degrees(thp-fit['alpha'])
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    axs[0, 0].scatter(a['t'], residual, s=.3, alpha=.4, color=PALETTE[0], rasterized=True)
    axs[0, 0].axhline(0, color='.4', lw=.7)
    axs[0, 0].set(title='Distance from fitted circle', xlabel='Time (s)', ylabel='Angular residual (°)')
    axs[0, 1].scatter(np.degrees(beta), residual, s=.3, alpha=.4, color=PALETTE[0], rasterized=True)
    axs[0, 1].set(title='Residual versus position on the arc', xlabel='Axis-relative β (°)', ylabel='Angular residual (°)')
    blocks = run['fit_blocks']; time = [(b['time_start_s']+b['time_end_s'])/2 for b in blocks]
    axs[1, 0].plot(time, [b['axis_theta_deg'] for b in blocks], 'o-', label='Axis θ₀', color=PALETTE[0])
    axs[1, 0].plot(time, [b['cone_half_angle_deg'] for b in blocks], 'o-', label='Cone half-angle', color=PALETTE[1])
    axs[1, 0].set(title='Independent fits to five time sections', xlabel='Section midpoint (s)', ylabel='Angle (°)')
    axs[1, 0].legend(fontsize=8)
    axs[1, 1].plot(time, [b['residual_rms_deg'] for b in blocks], 'o-', color=PALETTE[0])
    axs[1, 1].set(title='Fit spread · descriptive, not confidence intervals', xlabel='Section midpoint (s)', ylabel='Angular RMS residual (°)')
    return finish(fig, run, 'Is one fixed rotation axis an adequate summary?')


def longest_valid_slice(valid):
    changes = np.diff(np.r_[False, valid, False].astype(np.int8))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    if not len(starts):
        raise ValueError('No contiguous valid samples.')
    j = np.argmax(ends-starts)
    return slice(starts[j], ends[j])


def circular_difference_deg(a, b):
    """Shortest signed difference, not an unwrapped rotation or angular velocity."""
    return (np.asarray(a)-np.asarray(b)+180) % 360-180


def dynamics_plot(run, start_s=0, end_s=5, nperseg=65536):
    """Descriptive spectra and increments, no state/Brownian classification."""
    a = run['rec'].window(start_s, end_s)
    _, beta, _, _ = relative_angles(a, run['cut'], run['fit'])
    sl = longest_valid_slice(a['valid'])
    n = int(sl.stop-sl.start)
    if n < 256:
        raise ValueError('Fewer than 256 contiguous valid samples for dynamics.')
    dt = run['rec'].dt; nperseg = min(int(nperseg), n)
    series = dict(X=a['x'][sl], Y=a['y'][sl], theta=np.degrees(a['theta'][sl]), beta=np.degrees(beta[sl]))
    beta_crossings = int(np.count_nonzero(np.abs(np.diff(series['beta'])) > 180))
    phi_branch = np.degrees(wrap(a['phi'][sl], run['cut']))
    phi_crossings = int(np.count_nonzero(np.abs(np.diff(phi_branch)) > 90))
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    for label, color in zip(('X', 'Y'), PALETTE):
        f, psd = welch(series[label], fs=1/dt, window='hann', nperseg=nperseg,
                       noverlap=nperseg//2, detrend='constant', scaling='density')
        axs[0, 0].loglog(f[1:], psd[1:], label=label, lw=.8, color=color)
    for label, color in zip(('theta', 'beta'), PALETTE):
        if label == 'beta' and beta_crossings:
            continue  # Do not turn arbitrary 360-degree branch jumps into spectral power.
        f, psd = welch(series[label], fs=1/dt, window='hann', nperseg=nperseg,
                       noverlap=nperseg//2, detrend='constant', scaling='density')
        axs[0, 1].loglog(f[1:], psd[1:], label='θ' if label == 'theta' else 'β', lw=.8, color=color)
    axs[0, 0].set(title='X/Y power spectra', xlabel='Frequency (Hz)', ylabel='Anisotropy² / Hz')
    axs[0, 1].set(title='Angle power spectra', xlabel='Frequency (Hz)', ylabel='deg² / Hz')
    if beta_crossings:
        axs[0, 1].text(.98, .98, f'β spectrum omitted: {beta_crossings:,} branch crossings',
                       ha='right', va='top', transform=axs[0, 1].transAxes, fontsize=8,
                       bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
    maxlag = min(n//10, max(2, int(.1/dt)))
    for label, color in zip(('X', 'Y'), PALETTE):
        z = series[label]-series[label].mean()
        nfft = 1 << (2*n-1).bit_length()
        spectrum = np.fft.rfft(z, nfft)
        corr = np.fft.irfft(spectrum*np.conj(spectrum), nfft)[:maxlag+1]
        corr /= np.arange(n, n-maxlag-1, -1)
        if corr[0] > 0:
            corr /= corr[0]
        axs[1, 0].plot(np.arange(maxlag+1)*dt*1000, corr, label=label, lw=.8, color=color)
    axs[1, 0].set(title='Autocorrelation of X/Y', xlabel='Lag (ms)', ylabel='Normalized autocorrelation')
    lags = np.unique(np.geomspace(1, maxlag, 45).astype(int))
    for label, color in zip(('theta', 'beta'), PALETTE):
        z = series[label]
        msd = [np.mean((z[k:]-z[:-k])**2) if label == 'theta'
               else np.mean(circular_difference_deg(z[k:], z[:-k])**2) for k in lags]
        axs[1, 1].loglog(lags*dt*1000, msd, '.-', ms=3, lw=.8,
                         label='θ' if label == 'theta' else 'β · shortest circular difference', color=color)
    axs[1, 1].set(title='Mean squared angular increments', xlabel='Lag (ms)', ylabel='Mean squared change (deg²)')
    for ax in axs.flat:
        ax.legend(fontsize=8); ax.grid(alpha=.15)
    report = dict(requested_window_s=[start_s, end_s], actual_valid_window_s=[float(a['t'][sl.start]), float(a['t'][sl.stop-1])],
                  samples=n, nperseg=nperseg, frequency_spacing_hz=1/(dt*nperseg),
                  method='Welch, Hann window, 50% overlap, constant detrend; DC omitted from log plot',
                  selection='Longest contiguous valid segment; no interpolation across invalid samples',
                  beta_branch_crossings=beta_crossings, optical_phi_branch_crossings=phi_crossings,
                  beta_linear_psd_included=not bool(beta_crossings),
                  beta_increments='Shortest circular difference in [-180,180); bounded, not accumulated rotation',
                  caveat='Axis-relative dynamics depend on the fitted axis and optical branch; noise near that axis can make beta unstable.')
    run['dynamics'] = report
    return finish(fig, run, f'Exploratory dynamics · native samples in {a["t"][sl.start]:.3f}–{a["t"][sl.stop-1]:.3f} s'), report


def json_safe(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.generic): return obj.item()
    if isinstance(obj, dict): return {str(k):json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [json_safe(v) for v in obj]
    return obj


def save_summary(run, directory, settings=None):
    out = Path(directory); out.mkdir(parents=True, exist_ok=True)
    rec, h = run['rec'], run['hist']
    digest = hashlib.sha256()
    with rec.path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            digest.update(chunk)
    summary = dict(recording=rec.metadata, source_sha256=digest.hexdigest(),
        settings=settings, phi_cut_deg=float(np.degrees(run['cut'])), fit=run['fit'],
        fit_blocks=run['fit_blocks'], raw_range_V=run['raw_range_V'],
        saturation_assessment='Not assessed: no documented ADC rails supplied' if rec.rails is None else 'Any-channel raw rail hits excluded',
        overview=dict(block_samples=run['overview_block'], block_duration_s=run['overview_block']*rec.dt,
                      discarded_tail_samples=run['overview_discarded_tail_samples']),
        preview=dict(samples=len(run['preview']['t']), seed=run['preview_seed'], method='Uniform random native sample indices without replacement; fixed seed'),
        counts={k:h[k] for k in ('native_samples','photo_valid','theta_valid','orientation_valid','above_model','saturation_flagged')},
        averaging={k:{kk:vv for kk,vv in v.items() if kk != 'counts'} for k,v in h['averaging'].items()},
        dynamics=run.get('dynamics'),
        limitations=['Single dipole / circular annulus / effective-interface model; no experimental calibration inferred by fitting.',
                     'No inferred APD background or automatic residual gain fitting.',
                     'Phi branch and acute theta are representatives of unresolved optical degeneracies.',
                     'Beta has an unknown rod-to-arm offset; not automatically an absolute hinge opening angle.',
                     'Repeated samples from one rod are correlated; no independent-sample confidence intervals or automatic dwell labels.'])
    (out/'summary.json').write_text(json.dumps(json_safe(summary), indent=2)+'\n', encoding='utf-8')
    np.savez_compressed(out/'native_histograms.npz', **{k:v for k,v in h.items() if isinstance(v, np.ndarray)})
    o = run['overview']; thp, beta, _, _ = relative_angles(o, run['cut'], run['fit'])
    np.savetxt(out/'overview.csv', np.column_stack((o['t'], np.degrees(o['theta']),
        np.degrees(wrap(o['phi'], run['cut'])), o['r'], np.degrees(beta), np.degrees(thp), o['total'], o['balance'], o['valid'])),
        delimiter=',', header='time_s,theta_deg,phi_branch_deg,r,beta_deg,theta_prime_deg,total_corrected_V_equiv,pair_sum_imbalance,valid_orientation', comments='')
    return json_safe(summary)
