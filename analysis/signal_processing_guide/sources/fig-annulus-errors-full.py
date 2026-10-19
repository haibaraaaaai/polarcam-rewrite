"""Self-contained generation of the thesis §1.6.3 figure fig-annulus-errors.

Merged from the figure-1.6.3/ pipeline (trace_hole.py + engine.py + maps.py
+ fig.py). The only input is the platform's calibration mask file
image_mirror_binary.tif, expected in the current directory (override with
the MASK_TIF environment variable). The hole is read through the sim's
exact code path (find_mask_indices replication), so the SI-traced contour
step is no longer needed.

Pipeline:
  1. hole mask from the tif (1 inside the drilled hole, on the 1000x1000
     BFP grid, DEFAULT_ORSCALE / DEFAULT_MASK_CENTER / DEFAULT_MASK_SCALE
     as in analysis-scripts/optics_simulation.py);
  2. four-channel response as an exact quadratic form I_psi = D^T G_psi D
     in two configurations:
       hist: field / cos(alpha_oil)   (the sim as written -- the Jacobian
             error; this is what the existing pipeline runs on)
       corr: field * sqrt(cos(alpha_oil)) / cos(theta_water)
  3. (phi, theta) error maps over a 1-deg grid, with the reconstruction
     formula of the group's pipeline (incl. clip-to-1) driven by the
     homogeneous-fluid constants A, B, C;
  4. 1x3 figure: (a) hole patch in the BFP, (b) azimuth error,
     (c) polar error. Panel (d) (current vs corrected) was dropped: with
     the corrected side nearly exact it numerically reproduced
     sqrt(b^2 + c^2); see sec:annular for the decomposition.

Run:  python fig-annulus-errors-full.py
Writes fig-annulus-errors.pdf / .png next to this script and prints the
cross-checks against the previously verified scalar biases.
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from PIL import Image
from skimage import measure

MASK_TIF = os.environ.get("MASK_TIF", "image_mirror_binary.tif")

# ============================================================ 1. engine ====
NA, NW, NO = 1.3, 1.33, 1.51
BFP_SIZE = (1000, 1000)
BFP_RADIUS = 350

ANALYZERS = np.array([  # rows: project field (x,y,z) onto analyser
    [1.0, 0.0, 0.0],                     # 0
    [np.sqrt(0.5), np.sqrt(0.5), 0.0],   # 45
    [0.0, 1.0, 0.0],                     # 90
    [np.sqrt(0.5), -np.sqrt(0.5), 0.0],  # 135
])


def _grid():
    xl, yl = BFP_SIZE
    cx, cy = xl / 2, yl / 2
    xx, yy = np.meshgrid(np.arange(xl), np.arange(yl))
    return xx, yy, cx, cy


def build_fields(weighting="hist", nofresnel=False, na=NA, nw=NW, no=NO):
    """Return J with shape (3 dipole bases, 3 field comps, N, N) and the
    per-pixel geometric arrays. Replicates optics_simulation.py exactly."""
    xx, yy, cx, cy = _grid()
    max_angle = np.arcsin(na / no)
    Rh = BFP_RADIUS / np.sin(max_angle)
    RR = np.hypot(xx - cx, yy - cy)
    theta = np.arcsin(np.clip(RR / Rh, -1.0, 1.0))
    thetaw = np.arcsin(np.clip(RR / Rh * no / nw, -1.0, 1.0))
    phi = np.arctan2(yy - cy, xx - cx)

    kw = np.stack([np.sin(thetaw) * np.cos(phi),
                   np.sin(thetaw) * np.sin(phi),
                   np.cos(thetaw)])
    k = np.stack([np.sin(theta) * np.cos(phi),
                  np.sin(theta) * np.sin(phi),
                  np.cos(theta)])
    rotvec = np.stack([np.sin(phi), -np.cos(phi), np.zeros_like(phi)])

    def cross(a, b):
        return np.stack([a[1] * b[2] - a[2] * b[1],
                         a[2] * b[0] - a[0] * b[2],
                         a[0] * b[1] - a[1] * b[0]])

    basis = np.eye(3)  # dipole along x, y, z
    J = np.empty((3, 3) + RR.shape)
    for bi in range(3):
        pol = basis[bi]
        polres = cross(kw, pol[:, None, None])
        polres = cross(polres, kw)
        a = cross(rotvec, polres)
        b = cross(rotvec, a)
        polres = polres + np.sin(thetaw - theta) * a + (1 - np.cos(thetaw - theta)) * b
        if not nofresnel:
            tp = (2 * nw * np.cos(thetaw)) / (nw * np.cos(theta) + no * np.cos(thetaw))
            ts = (2 * nw * np.cos(thetaw)) / (nw * np.cos(thetaw) + no * np.cos(theta))
            r = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)])
            svec = cross(k, r)
            pvec = cross(svec, k)
            svec = svec / np.sqrt(np.sum(svec**2, axis=0))
            pvec = pvec / np.sqrt(np.sum(pvec**2, axis=0))
            smag = ts * np.sum(svec * polres, axis=0)
            pmag = tp * np.sum(pvec * polres, axis=0)
            polres = smag[None] * svec + pmag[None] * pvec
        a = cross(rotvec, polres)
        b = cross(rotvec, a)
        polres = polres + np.sin(theta) * a + (1 - np.cos(theta)) * b

        attenuation = np.sqrt(np.maximum(1 - RR**2 / Rh**2, 0.0))
        if weighting == "hist":
            polres = polres / (Rh**2 * attenuation[None])
        elif weighting == "corr":
            polres = polres * (np.sqrt(attenuation) / np.cos(thetaw) / Rh**2)[None]
        else:
            raise ValueError(weighting)
        polres = np.nan_to_num(polres)
        over = theta > max_angle
        polres[:, over] = 0.0
        J[bi] = polres
    geom = dict(RR=RR, theta=theta, thetaw=thetaw, Rh=Rh)
    return J, geom


def hole_from_mask_file(path=MASK_TIF):
    """Hole-patch weight array (1 inside hole) replicating the sim's
    find_mask_indices exactly: BFP px -> mask px at orscale/mask_scale,
    mask indexed [x_idx, y_idx] (array axes, not image display axes);
    nonzero mask pixels block the field. Out-of-bounds indices clamp to
    (0, 0), whose value is 0, so pixels beyond the mask image extent are
    unblocked."""
    mask = np.asarray(Image.open(path))
    xx, yy, cx, cy = _grid()
    ratio = (2.4 / BFP_RADIUS) / (1.4 / 235)   # DEFAULT_ORSCALE / DEFAULT_MASK_SCALE
    ix = np.round(217 + (xx - cx) * ratio).astype(int)   # DEFAULT_MASK_CENTER
    iy = np.round(230 + (yy - cy) * ratio).astype(int)
    ok = ((ix >= 0) & (ix < mask.shape[0]) & (iy >= 0) & (iy < mask.shape[1]))
    sel = np.where(ok, mask[np.clip(ix, 0, mask.shape[0] - 1),
                            np.clip(iy, 0, mask.shape[1] - 1)], 0)
    return (sel != 0).astype(float)


def g_matrices(J, hole=None):
    """G[m] (3x3) with I_m(D) = D^T G[m] D; hole=1 blocks pixels."""
    w = np.ones(J.shape[2:])
    if hole is not None:
        w = w * (1 - hole)
    # u[m, basis k] = analyser_m . field_k   -> (4, 3, N, N)
    u = np.einsum("mc,kcyx->mkyx", ANALYZERS, J)
    return np.einsum("yx,mkyx,mlyx->mkl", w, u, u)


def intensities(G, D):
    """D: (...,3) -> (...,4) channel intensities, channel order 0,45,90,135."""
    T = np.einsum("mjk,...k->...mj", G, D)
    return np.einsum("...mj,...j->...m", T, D)


def extract_ABC(G):
    """Three-run extraction as in the group's pipeline:
    X = I0(phi=0,theta=90), Y = I0(phi=90,theta=90), Z = I0(theta=0)."""
    ex, ey, ez = np.eye(3)
    X = intensities(G, ex)[0]
    Y = intensities(G, ey)[0]
    Z = intensities(G, ez)[0]
    return Z, (X + Y) / 2 - Z, (X - Y) / 2        # A, B, C


def homogeneous_ABC(na=NA, nw=NW):
    ca = np.cos(np.arcsin(na / nw))
    A = 1 / 6 - 1 / 4 * ca + 1 / 12 * ca**3
    B = 1 / 8 * ca - 1 / 8 * ca**3
    C = 7 / 48 - 1 / 16 * ca - 1 / 16 * ca**2 - 1 / 48 * ca**3
    return A, B, C


# =================================================== 2. simulation maps ====
print("reading hole mask from", MASK_TIF)
hole = hole_from_mask_file()

J, _ = build_fields("hist")
G_hist = g_matrices(J, hole=hole)
A_h, B_h, C_h = extract_ABC(G_hist)
del J

J, _ = build_fields("corr")
G_corr = g_matrices(J, hole=hole)
A_c, B_c, C_c = extract_ABC(G_corr)
del J

A_F, B_F, C_F = homogeneous_ABC()
print(f"hist constants: A={A_h:.6e} B={B_h:.6e} C={C_h:.6e} r_max={C_h/(A_h+B_h):.6f}")
print(f"corr constants: A={A_c:.6e} B={B_c:.6e} C={C_c:.6e} r_max={C_c/(A_c+B_c):.6f}")

thetas = np.arange(1.0, 90.01, 1.0)
phis = np.arange(0.0, 90.01, 1.0)
TT, PP = np.meshgrid(np.deg2rad(thetas), np.deg2rad(phis), indexing="xy")
# shape (n_phi, n_theta, 3)
D = np.stack([np.sin(TT) * np.cos(PP), np.sin(TT) * np.sin(PP), np.cos(TT)], axis=-1)


def reconstruct(I, A, B, C):
    """I: (..., 4) in channel order 0,45,90,135. Replicates the pipeline's
    formula incl. the clip-to-1."""
    f_phi = 0.5 * np.arctan2(I[..., 1] - I[..., 3], I[..., 0] - I[..., 2])
    O = I.sum(-1)
    P = I[..., 0] - I[..., 2] + I[..., 1] - I[..., 3]
    c, s = np.cos(2 * f_phi), np.sin(2 * f_phi)
    s2 = np.clip(4 * A * P / (2 * (s + c) * O * C - 4 * B * P), 0.0, 1.0)
    return f_phi, np.arcsin(np.sqrt(s2))


def wrap90(x):
    """fold an angle difference into [-45, 45) degrees"""
    return np.degrees(x) - 90.0 * np.round(np.degrees(x) / 90.0)


ph_h, th_h = reconstruct(intensities(G_hist, D), A_F, B_F, C_F)  # pipeline in use
ph_c, th_c = reconstruct(intensities(G_corr, D), A_c, B_c, C_c)  # corrected sim

dphi_h = wrap90(ph_h - PP)
dtheta_h = np.degrees(th_h - TT)
d_total = np.sqrt(wrap90(ph_h - ph_c) ** 2 + np.degrees(th_h - th_c) ** 2)

# --- cross-checks ----------------------------------------------------------
print("\ncross-checks (mean over phi):")
for t0 in (30.0, 45.0, 60.0, 75.0):
    j = int(round(t0)) - 1
    print(f"  theta_in={t0:4.0f}: dphi={dphi_h[:, j].mean():+.3f} deg  "
          f"dtheta={dtheta_h[:, j].mean():+.3f} deg")
print("  (previous real-mask run: dtheta +0.65/+1.0/+1.4/+2.6 at 30/45/60/75)")

# panel (a) outline: contour of the hole as actually applied, in units of
# the disk radius, y-up display convention
_cs = max(measure.find_contours(hole, 0.5), key=len)   # (row, col)
xx, yy, _cx, _cy = _grid()
cont_plot = np.c_[(_cs[:, 1] - _cx) / BFP_RADIUS,
                  -(_cs[:, 0] - _cy) / BFP_RADIUS]

# ==================================================== 3. the 1x3 figure ====
mpl.rcParams.update({
    "font.family": "Arimo",
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.dpi": 300,
})

# SI-comparable window: theta 5..90
th_lo = 4.5
sel = thetas >= th_lo
T, P = np.meshgrid(thetas[sel], phis)
dp, dt = dphi_h[:, sel], dtheta_h[:, sel]

R_MM = 2.4          # mm radius of the NA 1.3 BFP disk

fig = plt.figure(figsize=(7.1, 2.75))
gs = fig.add_gridspec(1, 3, left=0.062, right=0.965, top=0.86, bottom=0.17,
                      wspace=0.42, width_ratios=[1.0, 1.18, 1.18])

# ---------------------------------------------------------------- panel (a)
ax = fig.add_subplot(gs[0, 0])
ax.set_aspect("equal")
disk = Circle((0, 0), R_MM, facecolor="#f2f2f2", edgecolor="0.25", lw=0.8, zorder=1)
ax.add_patch(disk)
hole_mm = np.c_[cont_plot[:, 0] * R_MM, cont_plot[:, 1] * R_MM]
ax.add_patch(Polygon(hole_mm, closed=True, facecolor="#c8102e", alpha=0.55,
                     edgecolor="#8f001f", lw=0.9, zorder=3))
ref = Circle((0, 0), 0.38 / 1.3 * R_MM, fill=False, color="0.35", lw=0.8,
             ls=(0, (4, 3)), zorder=2)
ax.add_patch(ref)
ann = Circle((0, 0), R_MM, facecolor="#4477aa", alpha=0.10, zorder=0)
ax.add_patch(ann)
ax.text(0, 2.62, "NA$_{\\mathrm{out}}$ = 1.3", ha="center",
        va="bottom", fontsize=7, color="0.25")
ax.annotate("hole patch\n$\\approx\\varnothing$ 1.4 mm", xy=(-0.45, -0.35),
            xytext=(-2.55, 1.45), fontsize=6.5, color="#8f001f",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#8f001f", lw=0.7,
                            shrinkA=2, shrinkB=3))
ax.text(0.55, -0.55, "NA$_{\\mathrm{in}} \\approx$ 0.38", fontsize=6,
        color="0.35", ha="left", va="center")
ax.set_xlim(-2.70, 2.70)
ax.set_ylim(-2.70, 3.25)
ax.set_xlabel("BFP $x$ (mm)", fontsize=7.5)
ax.set_ylabel("BFP $y$ (mm)", fontsize=7.5)
ax.tick_params(labelsize=6.5)
ax.set_xticks([-2, 0, 2])
ax.set_yticks([-2, 0, 2])

# ------------------------------------------------------------- panels b/c
def error_panel(ax, data, cmap, vmin, vmax, cbar_label, extend="neither"):
    pc = ax.pcolormesh(T, P, data, cmap=cmap, vmin=vmin, vmax=vmax,
                       rasterized=True, shading="nearest")
    ax.set_xlabel(r"$\theta_{\mathrm{input}}$ (deg)", fontsize=7.5)
    ax.set_ylabel(r"$\varphi_{\mathrm{input}}$ (deg)", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.set_xticks([5, 25, 45, 65, 85])
    ax.set_yticks([0, 20, 40, 60, 80])
    cb = fig.colorbar(pc, ax=ax, pad=0.03, extend=extend, aspect=20)
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label(cbar_label, fontsize=7)
    cb.outline.set_linewidth(0.5)


axb = fig.add_subplot(gs[0, 1])
vmax_b = 0.3
error_panel(axb, dp, "RdBu_r", -vmax_b, vmax_b,
            r"$\varphi_{\mathrm{rec}}-\varphi_{\mathrm{input}}$ (deg)", extend="both")

axc = fig.add_subplot(gs[0, 2])
error_panel(axc, dt, "viridis", 0, 8,
            r"$\theta_{\mathrm{rec}}-\theta_{\mathrm{input}}$ (deg)")

# ---------------------------------------------------------------- labels
for ax_, lab in [(fig.axes[0], "(a)"), (axb, "(b)"), (axc, "(c)")]:
    ax_.set_title(lab, loc="left", fontsize=10, fontweight="bold", pad=6)

here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
fig.savefig(os.path.join(here, "fig-annulus-errors.pdf"))
fig.savefig(os.path.join(here, "fig-annulus-errors.png"), dpi=300)
print("\nsaved fig-annulus-errors.pdf/.png")
print("panel b range in window:", dp.min(), dp.max())
print("panel c max:", dt.max())
