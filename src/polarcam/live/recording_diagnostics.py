"""Per-exposure recording plots and descriptive (not classificatory) diagnostics.

Gaps retain their time positions. Spectra never concatenate across gaps. Azimuth
is pi-periodic; unwrapping assumes changes between valid adjacent exposures are
less than 90 degrees. No correction for exposure averaging or detection noise.
"""

import numpy as np
from scipy.signal import welch, csd
from matplotlib.figure import Figure

from polarcam.optics import theta_from_radius


PLOT_KEYS = ("xy", "phi", "theta", "radius", "intensity", "spectrum", "direction", "handedness", "msd")


def xy_summary(xy):
    """Descriptive variation of individual X/Y samples, without classifying rods.

    Keep out-of-model radii; omit only nonfinite pairs. The 14th–86th percentile
    span preserves the legacy stationary-workflow statistic, but is not a motion
    threshold or an estimate with measurement noise removed. SD uses ddof=0.
    """
    samples = np.asarray(xy, dtype=float).reshape(-1, 2)
    valid = samples[np.isfinite(samples).all(axis=1)]
    result = dict(n_frames=len(samples), n_valid=len(valid),
                  motion_metric="max(p86-p14 for X,Y)")
    keys = ("range_x", "range_y", "xy_p14_p86_spread_x", "xy_p14_p86_spread_y",
            "xy_p14_p86_spread_max", "motion_max_axis_range", "r_mean", "r_std",
            "r_min", "r_max")
    if not len(valid):
        # None also serializes as valid JSON null, rather than a false zero spread.
        result.update(dict.fromkeys(keys))
        return result
    x, y = valid.T
    radius = np.hypot(x, y)
    sx, sy = np.percentile(valid, 86, axis=0)-np.percentile(valid, 14, axis=0)
    result.update(zip(keys, map(float, (
        np.ptp(x), np.ptp(y), sx, sy, max(sx, sy),
        max(sx, sy),  # Historical metadata alias; despite its name this is a percentile span.
        np.mean(radius), np.std(radius), np.min(radius), np.max(radius),
    ))))
    return result


def finite_runs(values):
    good = np.isfinite(values)
    if good.ndim > 1:
        good = good.all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, good, False]))
    return list(zip(edges[::2], edges[1::2]))


def unwrap_azimuth(phi):
    result = np.full(len(phi), np.nan)
    for start, stop in finite_runs(phi):
        result[start:stop] = np.unwrap(2*np.asarray(phi)[start:stop])/2
    return result


def orientation_series(xy, model):
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    radius = np.hypot(xy[:, 0], xy[:, 1])
    phi = .5*np.arctan2(xy[:, 1], xy[:, 0])
    phi[radius <= 1e-12] = np.nan  # No direction at the origin.
    theta = theta_from_radius(radius, model["A"], model["B"], model["C"])
    return radius, phi, theta


def spectra(values, fs, *, complex_xy=False, detrend="constant"):
    """Welch estimates weighted by segment count, on contiguous valid runs."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("A finite positive sampling rate is required")
    runs = finite_runs(values)
    longest = max((b-a for a, b in runs), default=0)
    if longest < 16:
        return None
    target = max(8, min(1024, longest//4))
    nperseg = 2**int(np.floor(np.log2(target)))
    overlap = nperseg//2
    options = dict(fs=fs, window="hann", nperseg=nperseg, noverlap=overlap,
                   detrend=detrend, scaling="density", return_onesided=not complex_xy)
    total, summed, hand_sum, used = 0, None, None, 0
    for start, stop in runs:
        if stop-start < nperseg:
            continue
        segment = values[start:stop]
        weight = 1+(len(segment)-nperseg)//(nperseg-overlap)
        data = segment[:, 0]+1j*segment[:, 1] if complex_xy else segment
        freq, power = welch(data, **options)
        summed = power*weight if summed is None else summed+power*weight
        if complex_xy:
            _, cross = csd(segment[:, 0], segment[:, 1], **options)
            hand_sum = cross.imag*weight if hand_sum is None else hand_sum+cross.imag*weight
        total += weight
        used += nperseg+(weight-1)*(nperseg-overlap)
    order = np.argsort(freq)
    result = dict(freq=freq[order], power=(summed/total)[order], nperseg=nperseg,
                  windows=total, df=fs/nperseg, used=used)
    if complex_xy:
        result["hand"] = (hand_sum/total)[order]
        # Exclude DC and the unpaired Nyquist bin from the signed comparison.
        f, p = result["freq"], result["power"]
        plus = p[(f > 0) & (f < fs/2)].sum()
        minus = p[(f < 0) & (f > -fs/2)].sum()
        result["B"] = (plus-minus)/(plus+minus) if plus+minus > 1e-24 else np.nan
    return result


def angular_msd(phi, fs):
    """Unwrapped azimuth MSD, at most 100 lags and one quarter of the longest run.

    Report pair counts and a descriptive log-log fit; no Brownian classification.
    Invalid intervals are excluded, without treating their endpoints as adjacent.
    """
    continuous = unwrap_azimuth(np.asarray(phi, dtype=float))
    runs = finite_runs(continuous)
    longest = max((b-a for a, b in runs), default=0)
    if longest < 20:
        return None
    max_lag = longest//4
    lags = np.unique(np.rint(np.geomspace(1, max_lag, min(100, max_lag))).astype(int))
    msd, counts = [], []
    for lag in lags:
        square_sum, count = 0., 0
        for start, stop in runs:
            if stop-start <= lag:
                continue
            delta = continuous[start+lag:stop]-continuous[start:stop-lag]
            square_sum += np.dot(delta, delta)
            count += len(delta)
        msd.append(square_sum/count if count else np.nan)
        counts.append(count)
    tau, msd = lags/fs, np.asarray(msd)
    valid = np.isfinite(msd) & (msd > 0)
    alpha, intercept, r2 = np.nan, np.nan, np.nan
    if valid.sum() >= 5:
        x, y = np.log(tau[valid]), np.log(msd[valid])
        alpha, intercept = np.polyfit(x, y, 1)
        residual = np.sum((y-(alpha*x+intercept))**2)
        variance = np.sum((y-y.mean())**2)
        r2 = 1-residual/variance if variance > 1e-18 else np.nan
    return dict(tau=tau, msd=msd, counts=np.asarray(counts), alpha=alpha,
                intercept=intercept, r2_log=r2, lag_count=len(lags), max_lag=max_lag)


def _axes(title, xlabel, ylabel):
    figure = Figure(figsize=(4.0, 2.8), dpi=100)
    axis = figure.add_subplot(111)
    axis.set_title(title, fontsize=10)
    axis.set_xlabel(xlabel, fontsize=9)
    axis.set_ylabel(ylabel, fontsize=9)
    axis.tick_params(labelsize=8)
    axis.grid(alpha=.2)
    return figure, axis


def make_figures(xy, intensity, fs, model, *, spectrum_source="φ", background_subtracted=False):
    """Traces keep every exposure; spectra use complete windows within valid runs."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    xy = np.where(np.isfinite(xy), xy, np.nan)
    intensity = np.asarray(intensity, dtype=float)
    radius, phi, theta = orientation_series(xy, model)
    t = np.arange(len(xy))/fs
    limit = model["r_max"]
    figures = {}
    fig, ax = _axes("XY anisotropy · one point per exposure", "X = (I₀ − I₉₀)/(I₀ + I₉₀)", "Y = (I₄₅ − I₁₃₅)/(I₄₅ + I₁₃₅)")
    ax.scatter(xy[:, 0], xy[:, 1], s=2, alpha=.25, linewidths=0)
    circle = np.linspace(0, 2*np.pi, 300)
    ax.plot(limit*np.cos(circle), limit*np.sin(circle), ":", color="gray", label=f"Model r limit {limit:.3f}")
    extent = max(1.05, np.nanmax(np.abs(xy))+0.03) if np.isfinite(xy).any() else 1.05
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
    ax.legend(fontsize=7, loc="upper right")
    figures["xy"] = fig

    # Wrapped display; break the connecting line at the +/-90 degree boundary.
    degrees = np.degrees(phi)
    line = degrees.copy()
    if len(line) > 1:
        line[1:][np.abs(np.diff(degrees)) > 90] = np.nan
    fig, ax = _axes("Azimuth φ · modulo 180°", "Time (s)", "φ (°)")
    ax.plot(t, line, lw=.65)
    ax.scatter(t, degrees, s=1, linewidths=0)
    ax.set_ylim(-95, 95)
    figures["phi"] = fig

    fig, ax = _axes("Polar angle θ · from surface normal", "Time (s)", "θ (°)")
    ax.plot(t, np.degrees(theta), lw=.65, marker=".", markersize=1.5)
    ax.set_ylim(0, 90)
    ax.text(.02, .96, f"{np.count_nonzero(~np.isfinite(theta)):,} invalid / {len(theta):,}; gaps kept", transform=ax.transAxes, va="top", fontsize=8)
    figures["theta"] = fig

    fig, ax = _axes("Anisotropy radius r", "Time (s)", "r = √(X² + Y²)")
    ax.plot(t, radius, lw=.65)
    ax.axhline(limit, color="gray", ls=":", label=f"Model r limit {limit:.3f}")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    figures["radius"] = fig

    bg = "BG-subtracted" if background_subtracted else "no BG subtraction"
    fig, ax = _axes(f"ROI mean intensity · {bg}", "Time (s)", "Mean / pixel (0–255 equivalent)")
    ax.plot(np.arange(len(intensity))/fs, intensity*255/4095, lw=.65)
    figures["intensity"] = fig

    sources = {"φ": (np.degrees(unwrap_azimuth(phi)), "deg²/Hz", "linear"),
               "r": (radius, "1/Hz", "constant"),
               "Intensity": (intensity*255/4095, "(0–255 equivalent)²/Hz", "constant"),
               "X": (xy[:, 0], "1/Hz", "constant"), "Y": (xy[:, 1], "1/Hz", "constant")}
    values, units, trend = sources[spectrum_source]
    spec = spectra(values, fs, detrend=trend)
    fig, ax = _axes(f"{spectrum_source} fluctuation spectrum · FFT / Welch", "Frequency (Hz)", f"PSD ({units})")
    if spec:
        positive = spec["freq"] > 0
        ax.semilogy(spec["freq"][positive], np.maximum(spec["power"][positive], 1e-30), lw=.8)
        ax.text(.02, .97, f"Δf={spec['df']:.3g} Hz; {spec['windows']} windows\n{trend} trend removed; no peak normalization", transform=ax.transAxes, va="top", fontsize=7)
    else:
        ax.text(.5, .5, "Need ≥16 consecutive valid exposures", transform=ax.transAxes, ha="center", fontsize=8)
    ax.set_xlim(0, fs/2)
    figures["spectrum"] = fig

    rotation = spectra(xy, fs, complex_xy=True)
    fig, ax = _axes("Signed XY spectrum · Z = X + iY", "Signed frequency (Hz)", "PSD (1/Hz)")
    if rotation:
        ax.plot(rotation["freq"], rotation["power"], lw=.8)
        ax.text(.02, .97, f"B={rotation['B']:.3f}; +f: CCW, −f: CW\nin plotted XY axes", transform=ax.transAxes, va="top", fontsize=8)
    else:
        ax.text(.5, .5, "Need ≥16 consecutive valid exposures", transform=ax.transAxes, ha="center", fontsize=8)
    ax.axvline(0, color="gray", lw=.6)
    ax.set_xlim(-fs/2, fs/2)
    figures["direction"] = fig

    fig, ax = _axes("XY handedness · imaginary cross spectrum", "Frequency (Hz) · positive half", "Im Sxy (1/Hz)")
    if rotation:
        positive = rotation["freq"] > 0
        ax.plot(rotation["freq"][positive], rotation["hand"][positive], lw=.8)
    else:
        ax.text(.5, .5, "Need ≥16 consecutive valid exposures", transform=ax.transAxes, ha="center", fontsize=8)
    ax.axhline(0, color="gray", lw=.6)
    ax.text(.02, .97, "SciPy convention: negative → CCW; positive → CW\nin plotted XY axes; not a significance test", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlim(0, fs/2)
    figures["handedness"] = fig

    msd = angular_msd(phi, fs)
    fig, ax = _axes("Angular mean-square displacement (MSD)", "Time lag τ (s)", "⟨[φ(t+τ) − φ(t)]²⟩ (deg²)")
    if msd is not None:
        values = msd["msd"]*(180/np.pi)**2
        valid = values > 0
        ax.loglog(msd["tau"][valid], values[valid], ".-", ms=3, lw=.8, label="Measured")
        if np.isfinite(msd["alpha"]):
            fit = np.exp(msd["intercept"])*msd["tau"]**msd["alpha"]*(180/np.pi)**2
            ax.loglog(msd["tau"], fit, "--", label=f"Slope α={msd['alpha']:.2f}; R²={msd['r2_log']:.2f}")
        if valid.any():
            ax.legend(fontsize=7)
        else:
            ax.text(.5, .5, "Zero angular displacement", transform=ax.transAxes, ha="center", fontsize=8)
        ax.text(.02, .03, "Fit over displayed lags ≤¼ contiguous duration\nUnwrapped φ; descriptive fit, not a Brownian verdict", transform=ax.transAxes, fontsize=7)
    else:
        ax.text(.5, .5, "Need ≥20 consecutive valid φ exposures", transform=ax.transAxes, ha="center", fontsize=8)
    figures["msd"] = fig
    for fig in figures.values():
        fig.tight_layout(pad=.8)
    return figures
