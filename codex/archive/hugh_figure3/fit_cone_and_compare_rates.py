"""Fit orientation geometry, then compare optical azimuth phi with cone phase psi.

All supplied orientations have equal weight. Fit a fixed axis n and half-angle
alpha by least squares of acos(v.n)-alpha. Speed is NEVER part of that fit.
Rotate measured vectors into the new basis, retaining their radial deviations;
do not replace observations with points on an ideal cone or smooth their angles.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from plot_orientation_views import unit_vectors
from plot_angular_velocity import rolling_rate

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/bfm/hugh_figure3_20261016/file8_time_phi_theta_degrees.csv"
OUT = Path(__file__).resolve().parent
TAU = 2*np.pi
COLORS = ("#197493", "#d47629")
ZOOM = (.10, .30)


def cone_fit(v, multistart=False):
    _, eig = np.linalg.eigh(np.cov(v.T))
    seed = eig[:, 0]
    if seed[2] < 0:
        seed *= -1

    def residual(q):
        n = np.array([q[0], q[1], 1.])
        n /= np.linalg.norm(n)
        return np.arccos(np.clip(v@n, -1, 1)) - q[2]

    q0 = [*list(seed[:2]/seed[2]), np.mean(np.arccos(np.clip(v@seed, -1, 1)))]
    starts = [q0]
    if multistart:
        starts += [[0, 0, q0[2]], [.2, -.2, q0[2]], [-.2, .2, q0[2]]]
    results = [least_squares(residual, q, ftol=1e-13, xtol=1e-13, gtol=1e-13)
               for q in starts]
    assert all(r.success for r in results)
    best = min(results, key=lambda r: r.cost)
    np.testing.assert_allclose([r.cost for r in results], best.cost, rtol=1e-10, atol=1e-15)
    n = np.array([best.x[0], best.x[1], 1.])
    n /= np.linalg.norm(n)
    return n, float(best.x[2]), float(np.sqrt(np.mean(best.fun**2)))


def basis(n):
    e1 = np.array([1., 0, 0])
    e1 -= n*(e1@n)
    e1 /= np.linalg.norm(e1)
    return np.column_stack((e1, np.cross(n, e1), n))


def cone_phase(v, n, initial_phase):
    b = basis(n)
    rotated = v@b
    phase = np.unwrap(np.arctan2(rotated[:, 1], rotated[:, 0]))
    phase += initial_phase-phase[0]  # Only a constant origin shift.
    return rotated, phase


def revolution_rates(t, phase):
    """First forward crossings, one count per full turn; interpolate brackets.

    Re-crossings of an already reached level are ignored. Negative direction is
    retained. Starting level is the first measured phase, and the final partial
    turn is omitted. No resampling or padded data enters the derivative curves.
    """
    direction = float(np.sign(phase[-1]-phase[0]))
    progress = direction*(phase-phase[0])/TAU
    crossing_times = [float(t[0])]
    target = 1
    for j in range(1, len(t)):
        while progress[j] >= target:
            assert progress[j-1] < target
            fraction = (target-progress[j-1])/(progress[j]-progress[j-1])
            crossing_times.append(float(t[j-1]+fraction*(t[j]-t[j-1])))
            target += 1
    crossings = np.array(crossing_times)
    durations = np.diff(crossings)
    assert (durations > 0).all()
    return (crossings[:-1]+crossings[1:])/2, direction/durations, crossings


def validate():
    # Known cone and known constant speed: fitting only geometry recovers both.
    beta, alpha = np.deg2rad([8., 62.])
    true_n = np.array([np.sin(beta), 0, np.cos(beta)])
    b = basis(true_n)
    time = np.arange(1200)*.00065
    phase = .37-TAU*150*time
    v = (np.cos(alpha)*true_n + np.sin(alpha)*(
        np.cos(phase)[:, None]*b[:, 0]+np.sin(phase)[:, None]*b[:, 1]))
    n, a, residual = cone_fit(v, multistart=True)
    np.testing.assert_allclose(n, true_n, atol=1e-10)
    np.testing.assert_allclose(a, alpha, atol=1e-10)
    assert residual < 1e-10
    _, recovered = cone_phase(v, n, phase[0])
    np.testing.assert_allclose(recovered, phase, atol=1e-10)
    _, rate = rolling_rate(time, recovered, 1)
    np.testing.assert_allclose(rate/TAU, -150., atol=1e-9)
    _, cycles, crossings = revolution_rates(time, recovered)
    np.testing.assert_allclose(cycles, -150., atol=1e-9)
    np.testing.assert_allclose(crossings, np.arange(len(crossings))/150., atol=1e-12)
    # No tilt must leave phi unchanged, including its unwrapped branch.
    supplied = .37-TAU*150*time
    vertical = unit_vectors(np.full_like(time, alpha), supplied)
    _, recovered = cone_phase(vertical, np.array([0., 0, 1]), supplied[0])
    np.testing.assert_allclose(recovered, supplied, atol=1e-10)


def save_figure(fig, stem):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT/f"{stem}.{ext}", dpi=400, facecolor="white",
                    metadata={"Creator": "Polarcam"})
    plt.close(fig)


def geometry_figure(t, v, rotated, n, alpha, rms):
    fig = plt.figure(figsize=(12.7, 6.8))
    fig.subplots_adjust(left=.025, right=.97, bottom=.19, top=.86, wspace=.12)
    ax = fig.add_subplot(121, projection="3d", computed_zorder=False)
    ax2 = fig.add_subplot(122)
    az = np.linspace(0, TAU, 721)
    for deg in (30, 60, 90):
        ring = unit_vectors(np.full_like(az, np.deg2rad(deg)), az)
        ax.plot(*ring.T, color=".80", lw=.6, zorder=1)
    th = np.linspace(0, np.pi/2, 101)
    for deg in np.arange(0, 360, 45):
        line = unit_vectors(th, np.full_like(th, np.deg2rad(deg)))
        ax.plot(*line.T, color=".86", lw=.5, zorder=1)
    b = basis(n)
    ideal = np.cos(alpha)*n + np.sin(alpha)*(
        np.cos(az)[:, None]*b[:, 0]+np.sin(az)[:, None]*b[:, 1])
    ax.plot(*ideal.T, color="black", ls="--", lw=1.2, zorder=4, label="Fitted cone circle")
    ax.plot([0, 0], [0, 0], [0, 1.12], color=".4", lw=1, ls=":", zorder=5)
    ax.plot(*np.stack((np.zeros(3), 1.13*n)).T, color="#bc294a", lw=2, zorder=5,
            label="Fitted rotation axis")
    ax.text(0, 0, 1.17, "Optical z", fontsize=9, ha="left")
    ax.scatter(*v.T, c=t, s=3, alpha=.65, edgecolors="none", cmap="viridis",
               depthshade=False, zorder=3)
    ax.set(xlim=(-1.03, 1.03), ylim=(-1.03, 1.03), zlim=(0, 1.2),
           xlabel="x", ylabel="y", zlabel="z", title="A  Original orientations and fitted axis")
    ax.set_box_aspect((2.06, 2.06, 1.2))
    # View perpendicular to the tilt direction so its small angle is visible.
    ax.view_init(elev=24, azim=18)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_alpha(0)
        axis.set_ticks([-1, 0, 1] if axis is not ax.zaxis else [0, .5, 1])
    ax.grid(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.04), fontsize=9, frameon=False)
    uv = 2*rotated[:, :2]/(1+rotated[:, 2:3])
    for deg in (30, 60, 90):
        radius = 2*np.tan(np.deg2rad(deg)/2)
        ax2.plot(radius*np.cos(az), radius*np.sin(az), color=".8", lw=.7)
        label_angle = np.deg2rad(44)
        ax2.text(radius*np.cos(label_angle), radius*np.sin(label_angle), f"{deg}°",
                 fontsize=9, color=".35", bbox={"facecolor":"white", "edgecolor":"none", "pad":1})
    radius = 2*np.tan(alpha/2)
    ax2.scatter(*uv.T, c=t, s=3, alpha=.65, edgecolors="none", cmap="viridis")
    ax2.plot(radius*np.cos(az), radius*np.sin(az), "k--", lw=1.2)
    ax2.plot([-2, 2], [0, 0], color=".85", lw=.6, zorder=0)
    ax2.plot([0, 0], [-2, 2], color=".85", lw=.6, zorder=0)
    ax2.scatter([0], [0], marker="+", s=70, color="#bc294a", zorder=6)
    ax2.text(0, -.18, "Fitted axis", ha="center", fontsize=9, color="#bc294a")
    ax2.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), aspect="equal",
            title="B  Stereographic view centred on fitted axis")
    ax2.axis("off")
    tilt = np.degrees(np.arccos(n[2]))
    fig.suptitle(f"A fixed cone fit: axis tilt {tilt:.2f}° · half-angle {np.degrees(alpha):.2f}°", y=.98, fontsize=15)
    fig.text(.5, .922, f"All 5,000 supplied orientations · angular RMS distance from the cone: {np.degrees(rms):.2f}°",
             ha="center", fontsize=11, color=".25")
    cax = fig.add_axes([.35, .128, .30, .022])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(t[0], t[-1]),
                                                  cmap="viridis"), cax=cax, orientation="horizontal")
    cb.set_label("Time (s)", fontsize=10)
    fig.text(.5, .025,
             "ψ is the azimuth around the fitted axis. Measured points are rotated, not forced onto the fitted circle.\n"
             "The fit uses orientation geometry only; it does not assume constant speed. Rings in B give angle from the fitted axis.",
             ha="center", fontsize=9, color=".25")
    save_figure(fig, "cone_axis_geometry")


def speed_figure(t, curves, cycles):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    fig.subplots_adjust(left=.075, right=.985, top=.85, bottom=.115, hspace=.37, wspace=.24)
    fig.suptitle("Does correcting the tilted axis change the speed trace?", fontsize=16, y=.97)
    handles = [plt.Line2D([], [], color=c, lw=1.6) for c in COLORS]
    fig.legend(handles, ["φ: around optical axis", "ψ: around fitted axis"], ncol=2,
               loc="upper center", bbox_to_anchor=(.5, .935), frameon=False)
    panels = [
        (axes[0, 0], 1, ZOOM, "A  Adjacent exposures · 0.655 ms", False),
        (axes[0, 1], 15, ZOOM, "B  Rolling mean · 9.83 ms", False),
        (axes[1, 0], 15, (t[0], t[-1]), "C  Same 9.83 ms window · full recording", False),
        (axes[1, 1], None, (t[0], t[-1]), "D  One value per complete revolution", True),
    ]
    for ax, k, limits, title, is_cycle in panels:
        if is_cycle:
            series = [(z[0], z[1]) for z in cycles]
        else:
            mid, phi, psi = curves[k]
            series = [(mid, phi), (mid, psi)]
        for (mid, rate), color in zip(series, COLORS):
            mask = (mid >= limits[0]) & (mid <= limits[1])
            ax.plot(mid[mask], rate[mask], color=color, lw=.95, alpha=.85)
        ax.grid(color=".9", lw=.5)
        ax.set_axisbelow(True)
        ax.set(xlim=limits, title=title, xlabel="Time (s)", ylabel="Signed rate (turns/s)")
        if k == 1:
            ax.set_ylim(-320, 10)
        elif k == 15:
            ax.set_ylim(-215, -45)
    fig.text(.075, .035,
             "Each curve retains the measured direction. Rolling rate = angle change / elapsed time, with no edge padding.\n"
             "Complete revolutions use first crossings of successive 360° levels, with linear interpolation between exposures; final partial turn omitted.",
             fontsize=9, color=".25")
    save_figure(fig, "cone_speed_comparison")


def main():
    validate()
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        a = np.array([[float(row[k]) for k in ("time", "phi", "theta")]
                      for row in csv.DictReader(f)])
    assert a.shape == (5000, 3) and np.isfinite(a).all()
    t, phi_deg, theta_deg = a.T
    phi, theta = np.deg2rad(phi_deg), np.deg2rad(theta_deg)
    v = unit_vectors(theta, phi)
    n, alpha, rms = cone_fit(v, multistart=True)
    b = basis(n)
    np.testing.assert_allclose(b.T@b, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(b), 1, atol=1e-14)
    rotated, psi = cone_phase(v, n, phi[0])
    np.testing.assert_allclose(rotated@b.T, v, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), 1, atol=1e-14)
    assert np.max(np.abs(np.diff(psi))) < np.pi
    cone_angle = np.arccos(np.clip(rotated[:, 2], -1, 1))
    median_dt = float(np.median(np.diff(t)))
    curves, table = {}, []
    for k in (1, 8, 15, 38, 76):
        mid, p_rate = rolling_rate(t, phi, k)
        _, s_rate = rolling_rate(t, psi, k)
        p_rate, s_rate = p_rate/TAU, s_rate/TAU
        curves[k] = (mid, p_rate, s_rate)
        table.append({"intervals":k, "window_ms":k*median_dt*1000,
                      "phi_sd_turns_s":float(p_rate.std()), "psi_sd_turns_s":float(s_rate.std()),
                      "rms_rate_difference_turns_s":float(np.sqrt(np.mean((s_rate-p_rate)**2))),
                      "sd_reduction_percent":float(100*(1-s_rate.std()/p_rate.std()))})
    cycles = [revolution_rates(t, angle) for angle in (phi, psi)]
    assert len(cycles[0][0]) == len(cycles[1][0])
    blocks = []
    for indices in np.array_split(np.arange(len(t)), 5):
        bn, ba, br = cone_fit(v[indices])
        blocks.append({"time_range_s":[float(t[indices[0]]), float(t[indices[-1]])],
                       "axis_tilt_deg":float(np.degrees(np.arccos(bn[2]))),
                       "cone_half_angle_deg":float(np.degrees(ba)),
                       "angular_rms_deg":float(np.degrees(br))})
    az = np.linspace(0, TAU, 20001)
    ideal = np.cos(alpha)*n + np.sin(alpha)*(
        np.cos(az)[:, None]*b[:, 0]+np.sin(az)[:, None]*b[:, 1])
    tangent = np.sin(alpha)*(-np.sin(az)[:, None]*b[:, 0]+np.cos(az)[:, None]*b[:, 1])
    geometric_factor = (ideal[:, 0]*tangent[:, 1]-ideal[:, 1]*tangent[:, 0])/np.sum(ideal[:, :2]**2, axis=1)
    meta = {
        "source":str(SOURCE.relative_to(ROOT)), "sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "samples":len(t), "dt_s":median_dt, "axis_unit_vector":n.tolist(),
        "axis_tilt_deg":float(np.degrees(np.arccos(n[2]))),
        "axis_azimuth_deg":float(np.degrees(np.arctan2(n[1], n[0]))),
        "cone_half_angle_deg":float(np.degrees(alpha)), "angular_rms_residual_deg":float(np.degrees(rms)),
        "theta_sd_deg":float(theta_deg.std()), "cone_angle_sd_deg":float(np.degrees(cone_angle).std()),
        "fit_method":"Minimize sum of [acos(v.n)-alpha]^2 with equal weight per exposure, axis z>0; four starts agree.",
        "phase_method":"Right-handed basis: x projected onto plane perpendicular to n, then e2=n cross e1; unwrap atan2(v.e2,v.e1). Constant offset aligns first psi with first phi.",
        "mean_phi_turns_s":float((phi[-1]-phi[0])/TAU/(t[-1]-t[0])),
        "mean_psi_turns_s":float((psi[-1]-psi[0])/TAU/(t[-1]-t[0])),
        "psi_minus_phi_range_deg":np.degrees([np.min(psi-phi), np.max(psi-phi)]).tolist(),
        "ideal_uniform_cone_dphi_over_dpsi_range":[float(geometric_factor.min()),float(geometric_factor.max())],
        "rolling_rates":table,
        "full_revolutions":{
            "count":len(cycles[1][0]),
            "method":"Starting at first sample, linearly interpolate first forward crossings of each successive full turn. Count each level once. Omit final partial revolution.",
            "mean_psi_period_ms":float(np.diff(cycles[1][2]).mean()*1000),
            "psi_period_range_ms":(1000*np.array([np.diff(cycles[1][2]).min(),np.diff(cycles[1][2]).max()])).tolist(),
            "mean_exposures_per_psi_turn":float(np.diff(cycles[1][2]).mean()/median_dt),
            "phi_sd_turns_s":float(cycles[0][1].std()), "psi_sd_turns_s":float(cycles[1][1].std()),
            "rms_rate_difference_turns_s":float(np.sqrt(np.mean((cycles[1][1]-cycles[0][1])**2))),
            "max_abs_crossing_time_difference_ms":float(np.max(np.abs(cycles[1][2]-cycles[0][2]))*1000),
        },
        "five_contiguous_blocks_descriptive_not_confidence_intervals":blocks,
        "limitations":["A fixed geometric axis is a descriptive fit, not an independent mechanical or optical calibration.",
                       "Residual deviations may include real motion and reconstruction error; their SD is not a pure noise estimate.",
                       "Whole-turn rates lose within-turn information and crossings are interpolated at about 10 exposures/turn.",
                       "Retains Hugh's supplied unwrapped phi and acute theta conventions; no optical refitting."],
        "validation":["Known tilted cone and constant speed recovered without fitting speed",
                      "Zero tilt leaves phase unchanged", "Whole-turn interpolation recovers synthetic constant rate",
                      "Rotation is orthonormal and invertible; every measured vector retained",
                      "Measured adjacent phase increments remain below pi", "All four fitting starts agree"],
    }
    (OUT/"cone_fit_metadata.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    np.savetxt(OUT/"cone_orientation_coordinates.csv",
               np.column_stack((a, np.degrees(psi), np.degrees(cone_angle), rotated)), delimiter=",",
               header="time_s,phi_supplied_deg,theta_supplied_deg,psi_deg,angle_from_fitted_axis_deg,axis_x,axis_y,axis_z", comments="")
    with (OUT/"cone_velocity_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["intervals", "window_ms", "time_midpoint_s", "phi_rate_turns_s", "psi_rate_turns_s"])
        for k, (mid, p_rate, s_rate) in curves.items():
            writer.writerows(zip(np.full(len(mid), k), np.full(len(mid), k*median_dt*1000), mid, p_rate, s_rate))
    np.savetxt(OUT/"complete_revolution_rates.csv",
               np.column_stack((np.arange(1, len(cycles[0][0])+1), cycles[0][0], cycles[0][1], cycles[1][0], cycles[1][1])),
               delimiter=",", header="revolution,phi_time_mid_s,phi_rate_turns_s,psi_time_mid_s,psi_rate_turns_s", comments="")
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titlesize":11,
                         "axes.titlelocation":"left", "axes.spines.top":False, "axes.spines.right":False,
                         "pdf.fonttype":42, "ps.fonttype":42, "path.simplify":False,
                         "svg.hashsalt":"hugh-cone-20261017"})
    geometry_figure(t, v, rotated, n, alpha, rms)
    speed_figure(t, curves, cycles)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
