"""Two views of the same supplied orientations: unit sphere and stereographic.

Uses Hugh's continuous azimuth branch without a new pi-period branch selection.
No optical recalibration, averaging, fitting, or density correction is performed.
All 5000 observations are shown; faint straight segments only connect neighbours.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/bfm/hugh_figure3_20261016/file8_time_phi_theta_degrees.csv"
OUT = Path(__file__).resolve().parent


def unit_vectors(theta, phi):
    return np.column_stack((np.sin(theta)*np.cos(phi),
                            np.sin(theta)*np.sin(phi), np.cos(theta)))


def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        a = np.array([[float(row[k]) for k in ("time", "phi", "theta")]
                      for row in csv.DictReader(f)])
    t, phi_deg, theta_deg = a.T
    assert a.shape == (5000, 3) and np.isfinite(a).all()
    phi, theta = np.deg2rad(phi_deg), np.deg2rad(theta_deg)
    p = unit_vectors(theta, phi)
    uv = 2*p[:, :2]/(1+p[:, 2:3])
    np.testing.assert_allclose(np.linalg.norm(p, axis=1), 1, atol=2e-15)
    np.testing.assert_allclose(np.linalg.norm(uv, axis=1), 2*np.tan(theta/2), atol=2e-15)
    s = np.sum(uv*uv, axis=1)/4
    inverse = np.column_stack((uv[:, 0]/(1+s), uv[:, 1]/(1+s), (1-s)/(1+s)))
    np.testing.assert_allclose(inverse, p, atol=2e-15)
    # Verify pole and equator conventions independently of the measured points.
    test = unit_vectors(np.deg2rad([0, 90, 90]), np.deg2rad([0, 0, 90]))
    np.testing.assert_allclose(2*test[:, :2]/(1+test[:, 2:3]), [[0, 0], [2, 0], [0, 2]], atol=1e-14)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 13, "pdf.fonttype":42, "ps.fonttype":42,
        "path.simplify":False, "svg.hashsalt":"hugh-orientation-views-20261017",
    })
    fig = plt.figure(figsize=(13.7, 7.3))
    fig.subplots_adjust(left=.035, right=.955, top=.86, bottom=.20, wspace=.18)
    ax3 = fig.add_subplot(121, projection="3d", computed_zorder=False)
    ax2 = fig.add_subplot(122)
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(t[0], t[-1])
    az = np.linspace(0, 2*np.pi, 361)
    for deg in (30, 60, 90):
        ring = unit_vectors(np.full_like(az, np.deg2rad(deg)), az)
        ax3.plot(*ring.T, color=".68" if deg == 90 else ".82",
                 lw=.8 if deg == 90 else .6, zorder=1)
    polar = np.linspace(0, np.pi/2, 100)
    for deg in np.arange(0, 360, 45):
        line = unit_vectors(polar, np.full_like(polar, np.deg2rad(deg)))
        ax3.plot(*line.T, color=".85", lw=.55, zorder=1)
    ax3.plot([0, 0], [0, 0], [0, 1], color=".55", ls=":", lw=.8, zorder=1)
    ax3.text(0, 0, 1.09, "θ = 0°", ha="center", fontsize=10)
    for deg in (90,):
        q = unit_vectors(np.array([np.deg2rad(deg)]), np.array([np.deg2rad(-52)]))[0]
        ax3.text(*(q + np.array([.04, -.08, .01])), f"{deg}°", color=".45", fontsize=9)
    seg3 = np.stack((p[:-1], p[1:]), axis=1)
    lines3 = Line3DCollection(seg3, colors=cmap(norm((t[1:]+t[:-1])/2)),
                             linewidths=.28, alpha=.12, zorder=2)
    ax3.add_collection3d(lines3)
    ax3.scatter(*p.T, c=t, cmap=cmap, norm=norm, s=3, alpha=.8,
                edgecolors="none", depthshade=False, zorder=3)
    ax3.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.08), zlim=(0, 1.15),
            xlabel="x", ylabel="y", zlabel="z", title="A  Unit sphere · upper hemisphere")
    ax3.set_box_aspect((2.16, 2.16, 1.15))
    ax3.view_init(elev=23, azim=-62)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.pane.set_alpha(0)
        axis.set_ticks([-1, 0, 1] if axis is not ax3.zaxis else [0, .5, 1])
    ax3.grid(False)
    for deg in (30, 60, 90):
        r = 2*np.tan(np.deg2rad(deg)/2)
        ax2.plot(r*np.cos(az), r*np.sin(az), color=".6" if deg == 90 else ".78",
                 lw=1 if deg == 90 else .7, zorder=1)
        label_phi = np.deg2rad(37)
        ax2.text(r*np.cos(label_phi), r*np.sin(label_phi), f"θ = {deg}°",
                 fontsize=9, color=".35", ha="center", va="center",
                 bbox={"facecolor":"white", "edgecolor":"none", "alpha":.9, "pad":1}, zorder=5)
    ax2.plot([-2, 2], [0, 0], color=".85", lw=.7, zorder=1)
    ax2.plot([0, 0], [-2, 2], color=".85", lw=.7, zorder=1)
    ax2.text(.04, .03, "θ = 0°", fontsize=9, color=".35")
    for angle, label in ((0, "φ = 0°"), (90, "φ = 90°"), (180, "φ = 180°"), (270, "φ = 270°")):
        v = np.deg2rad(angle)
        ax2.text(2.22*np.cos(v), 2.22*np.sin(v), label,
                 fontsize=9, ha="center", va="center", color=".3")
    seg2 = np.stack((uv[:-1], uv[1:]), axis=1)
    ax2.add_collection(LineCollection(seg2, colors=cmap(norm((t[1:]+t[:-1])/2)),
                                     linewidths=.28, alpha=.12, zorder=2))
    ax2.scatter(*uv.T, c=t, cmap=cmap, norm=norm, s=3, alpha=.8, edgecolors="none", zorder=3)
    ax2.set(xlim=(-2.55, 2.55), ylim=(-2.4, 2.4), aspect="equal",
            title="B  Stereographic projection · same observations")
    ax2.axis("off")
    # Mark the same first sample in both views; coordinates are not reoriented.
    ax3.scatter(*p[0], s=55, marker="o", facecolors="none", edgecolors="black", linewidths=1.2, zorder=6)
    ax2.scatter(*uv[0], s=55, marker="o", facecolors="none", edgecolors="black", linewidths=1.2, zorder=6)
    ax2.annotate("Start", xy=uv[0], xytext=uv[0]+[-.5, .4], fontsize=9,
                 arrowprops={"arrowstyle":"-", "color":".3", "lw":.8}, zorder=7)
    cax = fig.add_axes([.35, .14, .3, .022])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("Time (s) · same colours in both views", fontsize=10)
    fig.suptitle("Hugh’s supplied orientation trajectory", fontsize=16, y=.965)
    fig.text(.5, .915, "All 5,000 observations · no averaging or fitted rotation axis", ha="center", fontsize=11, color=".3")
    fig.text(.5, .047,
             "x = sinθ cosφ,  y = sinθ sinφ,  z = cosθ;   stereographic (u, v) = (2x, 2y)/(1 + z).\n"
             "Faint lines join successive samples. Hugh’s supplied azimuth branch is retained; the upper hemisphere uses his acute θ.",
             ha="center", fontsize=9, color=".3")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT/f"orientation_sphere_stereographic.{ext}", dpi=400, facecolor="white", metadata={"Creator":"Polarcam"})
    plt.close(fig)
    with (OUT/"orientation_coordinates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "phi_supplied_deg", "theta_supplied_deg", "x", "y", "z", "stereo_u", "stereo_v"])
        writer.writerows(np.column_stack((a, p, uv)))
    meta = {
        "source":str(SOURCE.relative_to(ROOT)), "sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "samples":len(t), "angle_processing":"None; periodic trig mapping of supplied continuous phi and acute theta.",
        "projection":"u=2x/(1+z), v=2y/(1+z); rho=2tan(theta/2)",
        "equator_radius":2, "time_range_s":[float(t[0]),float(t[-1])],
        "theta_range_deg":[float(theta_deg.min()),float(theta_deg.max())],
        "checks":["Unit length for all observations", "Stereographic radius matches 2tan(theta/2)",
                  "Inverse projection recovers all original unit vectors", "Pole and equator mapping verified"],
        "density_correction":"Not applicable: points and connecting lines, no histogram or probability estimate.",
    }
    (OUT/"orientation_views_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(meta,indent=2))


if __name__ == "__main__":
    main()
