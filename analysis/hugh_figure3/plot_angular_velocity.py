"""Adjacent-sample and rolling-mean azimuth rates from Hugh's supplied CSV.

No angle recalibration, unwrapping, interpolation, trimming, or sign changes.
All windows contain complete consecutive time intervals. For a window spanning
k intervals, rate = (phi[i+k]-phi[i])/(t[i+k]-t[i]), plotted at its midpoint.
This equals the time-weighted rolling mean of the adjacent-sample derivatives.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/bfm/hugh_figure3_20261016/file8_time_phi_theta_degrees.csv"
OUT = Path(__file__).resolve().parent
ZOOM = (0.1, 0.3)  # Fixed illustrative interval; not selected by a step detector.


def rolling_rate(t, phi, intervals):
    k = int(intervals)
    if k < 1 or k >= len(t):
        raise ValueError("Need 1 <= intervals < sample count")
    elapsed = t[k:] - t[:-k]
    return (t[k:] + t[:-k])/2, (phi[k:] - phi[:-k])/elapsed


def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    a = np.array([[float(row[k]) for k in ("time", "phi", "theta")]
                  for row in rows])
    t, phi, theta = a.T
    assert a.shape == (5000, 3) and np.isfinite(a).all()
    dt = np.diff(t)
    assert (dt > 0).all()
    median_dt = float(np.median(dt))
    ks = [1] + [int(round(ms/1000/median_dt)) for ms in (5, 10, 25, 50)]
    velocity = np.diff(phi)/dt
    total_rate = float((phi[-1]-phi[0])/(t[-1]-t[0])/360)
    np.testing.assert_allclose(np.sum(velocity*dt), phi[-1]-phi[0], rtol=1e-13)
    curves = []
    for k in ks:
        mid, rate = rolling_rate(t, phi, k)
        # Independent boxcar calculation: weighted sum of individual derivatives.
        numerator = np.convolve(velocity*dt, np.ones(k), mode="valid")
        denominator = np.convolve(dt, np.ones(k), mode="valid")
        np.testing.assert_allclose(rate, numerator/denominator, rtol=2e-12, atol=1e-7)
        test_t = np.arange(125, dtype=float)*median_dt
        _, constant_rate = rolling_rate(test_t, 17.0-4300.0*test_t, k)
        np.testing.assert_allclose(constant_rate, -4300.0, atol=1e-8)
        curves.append((k, mid, rate/360))
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titlesize": 11,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "path.simplify": False, "agg.path.chunksize": 0,
        "svg.hashsalt": "hugh-angular-velocity-20261017",
    })
    fig, axs = plt.subplots(len(curves), 2, figsize=(13.8, 11.5),
                            gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(left=.085, right=.985, bottom=.105, top=.91,
                        hspace=.35, wspace=.12)
    colors = ["#667884", "#127c97", "#249077", "#c27824", "#8653a0"]
    lo, hi = float(velocity.min()/360), float(velocity.max()/360)
    margin = (hi-lo)*.055
    ylim = (lo-margin, hi+margin)
    fig.suptitle("Hugh’s recording · adjacent-sample and rolling-mean azimuth rates",
                 y=.985, fontsize=15)
    fig.text(.085, .943, "Full recording", fontsize=12, weight="bold")
    fig.text(.65, .943, "Zoom: 0.10–0.30 s", fontsize=12, weight="bold")
    for row, ((k, mid, rate), color) in enumerate(zip(curves, colors)):
        duration_ms = k*median_dt*1000
        title = (f"Raw Δφ / Δt · {duration_ms:.3f} ms between samples" if k == 1
                 else f"Rolling mean · {duration_ms:.2f} ms ({k} intervals)")
        for col, ax in enumerate(axs[row]):
            mask = np.ones(len(mid), dtype=bool) if col == 0 else ((mid>=ZOOM[0]) & (mid<=ZOOM[1]))
            ax.plot(mid[mask], rate[mask], color=color, linewidth=.65,
                    marker="." if col == 1 and k == 1 else None, markersize=2)
            ax.axhline(total_rate, color=".35", lw=.8, ls="--")
            ax.set_ylim(ylim)
            ax.grid(color=".9", lw=.5)
            ax.set_axisbelow(True)
            ax.set_xlim((t[0], t[-1]) if col == 0 else ZOOM)
            ax.yaxis.set_major_locator(MultipleLocator(100))
            ax.set_title(title if col == 0 else "", fontsize=10, pad=5)
            if col == 0:
                ax.axvspan(*ZOOM, color=".5", alpha=.10, lw=0)
                ax.set_ylabel("φ rate\n(turns/s)")
            else:
                ax.tick_params(labelleft=False)
            if row == len(curves)-1:
                ax.set_xlabel("Time (s)")
        if row == 0:
            axs[row, 0].text(.985, .92, f"Dashed: overall mean {total_rate:.1f} turns/s",
                            ha="right", va="top", transform=axs[row, 0].transAxes,
                            fontsize=9, bbox={"facecolor":"white", "edgecolor":"none", "alpha":.85})
    fig.text(.085, .048,
             "Rate = dφ/dt ÷ 360; negative direction retained. All panels use the same vertical scale.\n"
             "Complete windows only, positioned at their midpoints; no edge padding or additional filtering. "
             "Grey band marks the zoom interval.", fontsize=9, color=".25")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"angular_velocity_comparison.{ext}", dpi=400,
                    facecolor="white", metadata={"Creator":"Polarcam"})
    plt.close(fig)
    with (OUT/"angular_velocity_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["intervals", "window_ms", "time_midpoint_s", "dphi_dt_deg_s", "dphi_dt_turns_s"])
        for k, mid, rate in curves:
            writer.writerows(zip(np.full(len(mid), k), np.full(len(mid), k*median_dt*1000), mid, rate*360, rate))
    info = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "samples":len(t), "sample_spacing_s":median_dt,
        "overall_signed_rate_turns_s":total_rate,
        "method":"Endpoint difference / actual elapsed time; complete rolling windows, midpoint timestamps.",
        "interpretation":"Azimuthal rate in the optical coordinate system; no fitted motor-axis correction.",
        "zoom_time_s":ZOOM, "common_y_limits_turns_s":ylim,
        "checks":["Integral of raw derivative reproduces net angle change",
                  "Window rates equal time-weighted boxcar averages of adjacent derivatives",
                  "Constant-rate synthetic input recovered for all windows"],
        "curves":[{
            "intervals":k, "window_ms":k*median_dt*1000, "points":len(mid),
            "first_midpoint_s":float(mid[0]), "last_midpoint_s":float(mid[-1]),
            "range_turns_s":[float(rate.min()),float(rate.max())],
            "sd_turns_s":float(rate.std()),
        } for k,mid,rate in curves],
    }
    (OUT/"angular_velocity_metadata.json").write_text(json.dumps(info, indent=2)+"\n",encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
