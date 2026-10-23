"""Recover rod angles from camera or APD channels, with a circular or image pupil.

Edit SETTINGS below, or supply a JSON file containing only the settings to change:
    python codex/parked/orientation_recovery/recover_orientation.py --config my_settings.json
    python codex/parked/orientation_recovery/recover_orientation.py --demo --output analysis/angle_demo

Dependencies: numpy, scipy, Pillow, matplotlib; npTDMS only for TDMS input.
Relative paths are resolved from the polarcam repository folder when available.
Inputs are I_corrected in the guide: background/interference handling is upstream.
No spot detection, automatic gain fitting, temporal averaging or background removal.

The image option integrates vector dipole fields, Fresnel amplitudes and BFP
weighting. It is a single-interface far-field model, not general optical ray tracing.
"""

from pathlib import Path
import argparse
import csv
from datetime import datetime
import hashlib
import json

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

ROOT = next((p for p in Path(__file__).resolve().parents
             if (p / "src/polarcam/optics.py").is_file()), Path(__file__).resolve().parent)

# ----------------------- EDIT THESE SETTINGS -----------------------
SETTINGS = {
    # Data path: "polarcam", "apd_r85", or "apd_r87".
    "detector": "polarcam",
    # "channels": N x 4 NPY, or CSV with I0,I90,I45,I135 headers.
    # "camera_stack": N x height x width NPY, one fixed ROI.
    # "tdms": APD file; supply exact group and channel names below.
    "input_kind": "channels",
    "input_file": None,
    "npy_channel_order": [0, 90, 45, 135],
    "sample_interval_s": None,       # None: plot sample index, not invented times.
    "sample_slice": [0, None, 1],    # start, stop (exclusive), step; no averaging.

    # Camera mosaic at full-sensor origin; change if your mapping differs.
    "camera_pattern": [[90, 45], [135, 0]],
    "camera_sensor_origin_xy": [0, 0],  # full-sensor origin of the saved array
    "camera_roi_xywh": None,           # [x, y, width, height] in saved-array pixels
    "tdms_group": None,
    "tdms_channels": None,          # names in [0,90,45,135] order; never guessed

    # APDs: inverse multipliers BEFORE the inverse matrix.
    # R85 already includes reference gains; use only justified residual factors.
    "inverse_gains": [1.0, 1.0, 1.0, 1.0],
    "custom_inverse_file": None,    # optional 4 x 4 NPY/CSV, replaces built-in M
    "input_covariance": None,       # 4 x 4 in logical input-channel order.
    # None means equal input-channel variances, propagated through correction.
    "saturation_flags_file": None,  # optional N-element boolean/0-1 NPY from RAW data.
    # CSV may instead contain a saturated column (0/1). Absent = unchecked.

    "n_sample": 1.330,
    "n_oil": 1.5126818092912566,     # Type B, 632.8 nm, 23 C
    "na_outer": 1.30,
    "na_inner": None,              # circular: None selects R85 .39 / R87 .38
    "pupil": "circular",           # "circular" or "image"
    "mask_file": None,             # prepared binary PNG/TIFF, not a raw BFP photo
    "mask_white": "transmit",      # "transmit" or "block"
    "mask_centre_xy": None,        # [column, row] of optical axis, NOT hole centre
    "mask_outer_radius_px": None,
    "mask_rotation_deg": None,     # explicit 0 allowed; see mask axes below
    "mask_flip_x": False,          # mirror image x BEFORE rotating into analyser axes
    # Start with image x right/y up; apply flip_x, then counterclockwise rotation.
    # These transformed axes must match the calibrated analyser x/y axes.

    "radial_nodes": 128,           # circular integration only
    "azimuth_nodes": 256,
    "fit_grid_step_deg": 5.0,       # image inverse: coarse grid, then local fits
    "fit_starts": 8,
    "equivalent_residual_tol": 1e-6,  # numerical tolerance, NOT an uncertainty interval
    "output_dir": None,            # None creates a new dated analysis subfolder
}
ORDER = [0, 90, 45, 135]
VERSION = "guide-pupil-integration-v1"


def path_value(value):
    p = Path(value)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def unit_axis(theta, phi):
    """Angles in radians. Upper hemisphere; phi spans 0..2pi for an image mask."""
    return np.stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi),
                     np.cos(theta)], axis=-1)


def predict(q_matrices, theta, phi):
    d = unit_axis(np.asarray(theta), np.asarray(phi))
    return np.einsum("...a,jab,...b->...j", d, q_matrices, d)


def correction_matrix(cfg):
    """Return L in I_true = L I_corrected, and its calibration description."""
    detector = cfg["detector"]
    g = np.asarray(cfg["inverse_gains"], float)
    if g.shape != (4,) or not np.all(np.isfinite(g) & (g > 0)):
        raise ValueError("inverse_gains must be four finite positive multipliers.")
    if detector == "polarcam":
        if cfg["custom_inverse_file"] is not None or not np.array_equal(g, np.ones(4)):
            raise ValueError("Prepare camera calibration upstream; no APD correction on camera data.")
        return np.eye(4), "Camera: no APD matrix."
    if detector not in ("apd_r85", "apd_r87"):
        raise ValueError("detector must be polarcam, apd_r85, or apd_r87.")
    if cfg["custom_inverse_file"]:
        p = path_value(cfg["custom_inverse_file"])
        m = np.load(p, allow_pickle=False) if p.suffix.lower() == ".npy" else np.loadtxt(p, delimiter=",")
        label = "User supplied inverse: " + str(p)
    elif detector == "apd_r85":
        m = np.array([[2.56410256, 0, 0, 0],
                      [0, 2.65305220, 0, 0],
                      [-.04047189, .04187587, 1.87478350, -.00045528],
                      [-.04045247, .04185578, -.00046721, 1.82373830]])
        label = "Hugh R85 complete reference correction; gains here are residual only."
    else:
        alpha, beta, t0, t90, t45, t135 = .455, .009, .152, .148, .741, .757
        h = np.array([[t0, 0, 0, 0], [0, t90, 0, 0],
                      [-alpha*beta*t45, alpha*beta*t45, alpha**2*t45, beta**2*t45],
                      [-alpha*beta*t135, alpha*beta*t135, beta**2*t135, alpha**2*t135]])
        m = np.linalg.inv(h)/8
        label = "Historical R87 inverse / 8; cross-term signs/current calibration UNVERIFIED."
    m = np.asarray(m, float)
    if m.shape != (4, 4) or not np.isfinite(m).all() or np.linalg.matrix_rank(m) != 4:
        raise ValueError("The inverse matrix must be finite, 4 x 4 and nonsingular.")
    return m @ np.diag(g), label


def boolean_flags(values, n):
    a = np.asarray(values)
    if a.shape != (n,) or not np.isin(a, [0, 1]).all():
        raise ValueError("Saturation flags must contain one boolean or 0/1 per input sample.")
    return a.astype(bool)


def camera_channels(stack, roi, origin, pattern):
    """Sum equal-sized analyser subgrids; preserve every exposure separately."""
    if stack.ndim != 3 or roi is None:
        raise ValueError("camera_stack requires N x H x W data and camera_roi_xywh.")
    if len(roi) != 4 or any(int(v) != v for v in roi):
        raise ValueError("ROI must be four integer pixels [x,y,width,height].")
    x, y, w, h = map(int, roi)
    if min(x, y) < 0 or min(w, h) < 2 or w % 2 or h % 2:
        raise ValueError("ROI width and height must be positive even numbers >= 2.")
    if x+w > stack.shape[2] or y+h > stack.shape[1]:
        raise ValueError("ROI extends outside the saved frame.")
    pattern = np.asarray(pattern)
    if pattern.shape != (2, 2) or sorted(pattern.ravel()) != sorted(ORDER):
        raise ValueError("camera_pattern must contain 0,90,45,135 exactly once.")
    if len(origin) != 2 or any(int(v) != v for v in origin):
        raise ValueError("camera_sensor_origin_xy must contain two integers.")
    ox, oy = map(int, origin)
    output = np.empty((len(stack), 4))
    # Bound memory for a large memory-mapped stack.
    for start in range(0, len(stack), 256):
        chunk = np.asarray(stack[start:start+256, y:y+h, x:x+w], float)
        for k, angle in enumerate(ORDER):
            py, px = np.argwhere(pattern == angle)[0]
            ry, rx = (py-y-oy) % 2, (px-x-ox) % 2
            output[start:start+len(chunk), k] = chunk[:, ry::2, rx::2].sum(axis=(1, 2))
    return output


def read_input(cfg):
    p = path_value(cfg["input_file"])
    kind = cfg["input_kind"]
    time = None
    flags = None
    if kind == "tdms":
        if cfg["detector"] == "polarcam":
            raise ValueError("Use channels or camera_stack for camera data.")
        from nptdms import TdmsFile
        if not cfg["tdms_group"] or not cfg["tdms_channels"] or len(cfg["tdms_channels"]) != 4:
            raise ValueError("Set tdms_group and four exact tdms_channels in logical order.")
        if len(set(cfg["tdms_channels"])) != 4:
            raise ValueError("TDMS channel names must be distinct.")
        with TdmsFile.open(p) as tdms:
            cs = [tdms[cfg["tdms_group"]][name] for name in cfg["tdms_channels"]]
            n = len(cs[0])
            dt = float(cs[0].properties["wf_increment"])
            offset = float(cs[0].properties.get("wf_start_offset", 0))
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("Invalid TDMS sampling interval.")
            for c in cs:
                if len(c) != n or not np.isclose(c.properties["wf_increment"], dt, rtol=1e-10, atol=0):
                    raise ValueError("TDMS channel lengths or sampling intervals differ.")
                if c.properties.get("wf_start_offset", 0) != offset or c.properties.get("wf_start_time") != cs[0].properties.get("wf_start_time"):
                    raise ValueError("TDMS channel start times differ.")
            values = np.column_stack([c[:] for c in cs])
            time = np.arange(n)*dt  # elapsed from first stored sample
    elif kind == "camera_stack":
        if cfg["detector"] != "polarcam":
            raise ValueError("camera_stack is only for detector=polarcam.")
        stack = np.load(p, mmap_mode="r", allow_pickle=False)
        values = camera_channels(stack, cfg["camera_roi_xywh"],
                                 cfg["camera_sensor_origin_xy"], cfg["camera_pattern"])
    elif kind == "channels":
        if p.suffix.lower() == ".npy":
            values = np.asarray(np.load(p, mmap_mode="r", allow_pickle=False), float)
            order = cfg["npy_channel_order"]
            if sorted(order) != sorted(ORDER) or values.ndim != 2 or values.shape[1] != 4:
                raise ValueError("NPY must be N x 4, with a valid npy_channel_order.")
            values = values[:, [order.index(k) for k in ORDER]]
        elif p.suffix.lower() == ".csv":
            data = np.atleast_1d(np.genfromtxt(p, delimiter=",", names=True, encoding="utf-8-sig"))
            if not set(["I0", "I90", "I45", "I135"]).issubset(data.dtype.names or ()):
                raise ValueError("CSV needs I0,I90,I45,I135 headers; optional time_s,saturated.")
            values = np.column_stack([data["I"+str(k)] for k in ORDER])
            if "time_s" in data.dtype.names:
                time = data["time_s"].astype(float)
            if "saturated" in data.dtype.names:
                flags = boolean_flags(data["saturated"], len(values))
        else:
            raise ValueError("channels input supports NPY or header CSV.")
    else:
        raise ValueError("Unknown input_kind.")
    if len(values) == 0:
        raise ValueError("Input contains no samples.")
    if cfg["saturation_flags_file"]:
        extra = boolean_flags(np.load(path_value(cfg["saturation_flags_file"]), allow_pickle=False), len(values))
        flags = extra if flags is None else flags | extra
    saturation_checked = flags is not None
    if flags is None:
        flags = np.zeros(len(values), bool)
    if time is None and cfg["sample_interval_s"] is not None:
        dt = float(cfg["sample_interval_s"])
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("sample_interval_s must be positive.")
        time = np.arange(len(values))*dt
    if time is not None and (not np.isfinite(time).all() or np.any(np.diff(time) <= 0)):
        raise ValueError("Timestamps must be finite and strictly increasing.")
    start, stop, step = cfg["sample_slice"]
    if start is None or int(start) != start or start < 0 or int(step) != step or step < 1:
        raise ValueError("sample_slice requires nonnegative integer start and positive integer step.")
    if stop is not None and (int(stop) != stop or stop <= start):
        raise ValueError("sample_slice stop must be greater than start.")
    selection = slice(start, stop, step)
    indices = np.arange(len(values))[selection]
    if not len(indices):
        raise ValueError("The selected interval is empty.")
    return (values[selection], None if time is None else time[selection],
            flags[selection], indices, saturation_checked)


def read_mask(cfg):
    if cfg["mask_file"] is None:
        raise ValueError("image pupil requires mask_file.")
    with Image.open(path_value(cfg["mask_file"])) as image:
        mask = np.asarray(image)
    if mask.ndim != 2:
        raise ValueError("Use a single-channel binary PNG/TIFF, not RGB.")
    levels = np.unique(mask)
    if np.isin(levels, [0, 1]).all():
        mask = mask.astype(float)
    elif np.isin(levels, [0, 255]).all():
        mask = mask.astype(float)/255
    else:
        raise ValueError("Prepare a binary mask (0/1 or 0/255); do not use raw BFP brightness.")
    if cfg["mask_white"] == "block":
        mask = 1-mask
    elif cfg["mask_white"] != "transmit":
        raise ValueError("mask_white must be transmit or block.")
    centre = np.asarray(cfg["mask_centre_xy"], float)
    radius = cfg["mask_outer_radius_px"]
    rotation = cfg["mask_rotation_deg"]
    if centre.shape != (2,) or not np.isfinite(centre).all() or radius is None or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Set the optical-axis centre and positive outer-pupil radius in pixels.")
    if rotation is None or not np.isfinite(rotation):
        raise ValueError("Set the measured mask_rotation_deg explicitly, even when it is zero.")
    cx, cy = centre
    if cx-radius < -.5 or cy-radius < -.5 or cx+radius > mask.shape[1]-.5 or cy+radius > mask.shape[0]-.5:
        raise ValueError("The image must cover the complete calibrated outer pupil.")
    yy, xx = np.indices(mask.shape, dtype=float)
    ux, uy = (xx-cx)*cfg["na_outer"]/radius, (cy-yy)*cfg["na_outer"]/radius
    if cfg["mask_flip_x"]:
        ux = -ux
    angle = np.deg2rad(rotation)
    qx = np.cos(angle)*ux - np.sin(angle)*uy
    qy = np.sin(angle)*ux + np.cos(angle)*uy
    return mask, qx, qy


def build_model(cfg):
    """Integrate the three dipole basis fields into four real symmetric Q matrices."""
    ns, no, outer = [float(cfg[k]) for k in ("n_sample", "n_oil", "na_outer")]
    inner = cfg["na_inner"]
    if inner is None:
        inner = .38 if cfg["detector"] == "apd_r87" else .39
    inner = float(inner)
    if not np.isfinite([ns, no, outer]).all() or not 0 < outer < min(ns, no):
        raise ValueError("Require 0 < na_outer < both refractive indices.")
    if cfg["pupil"] == "circular":
        if not np.isfinite(inner) or not 0 <= inner < outer:
            raise ValueError("For a circular pupil require 0 <= na_inner < na_outer.")
        nr, nc = int(cfg["radial_nodes"]), int(cfg["azimuth_nodes"])
        if nr < 16 or nc < 16:
            raise ValueError("Use at least 16 radial and azimuthal integration nodes.")
        nodes, weights = np.polynomial.legendre.leggauss(nr)
        qr = inner+(nodes+1)*(outer-inner)/2
        wr = weights*(outer-inner)/2
        q, chi = np.meshgrid(qr, np.arange(nc)*2*np.pi/nc, indexing="ij")
        area = np.broadcast_to((qr*wr)[:, None]*(2*np.pi/nc), q.shape).ravel()
        q, chi = q.ravel(), chi.ravel()
    elif cfg["pupil"] == "image":
        mask, qx, qy = read_mask(cfg)
        qr = np.hypot(qx, qy)
        keep = (qr <= outer) & (mask > 0)
        q, chi = qr[keep], np.arctan2(qy[keep], qx[keep])
        area = mask[keep]*(outer/cfg["mask_outer_radius_px"])**2
        # No second circular inner hole: the image supplies the complete obscuration.
    else:
        raise ValueError("pupil must be circular or image.")
    if not len(q):
        raise ValueError("The pupil transmits no pixels/rays.")
    matrices = np.zeros((4, 3, 3))
    for start in range(0, len(q), 50000):
        a = slice(start, start+50000)
        s, c = q[a]/ns, np.sqrt(1-(q[a]/ns)**2)
        co = np.sqrt(1-(q[a]/no)**2)
        ts, tp = 2*ns*c/(ns*c+no*co), 2*ns*c/(no*c+ns*co)
        cp, sp = np.cos(chi[a]), np.sin(chi[a])
        p, F = tp*c, np.sqrt(co)/c
        ex = F[:, None]*np.column_stack([p*cp**2+ts*sp**2, (p-ts)*cp*sp, -tp*s*cp])
        ey = F[:, None]*np.column_stack([(p-ts)*cp*sp, p*sp**2+ts*cp**2, -tp*s*sp])
        weight = area[a]/(4*np.pi*ns**2)
        for j, psi in enumerate(np.deg2rad(ORDER)):
            e = ex*np.cos(psi)+ey*np.sin(psi)
            matrices[j] += np.einsum("na,nb,n->ab", e, e, weight)
    # Opposite analyser sums must equal the total transverse power for ANY mask.
    if not np.allclose(matrices[0]+matrices[1], matrices[2]+matrices[3], atol=1e-12, rtol=1e-10):
        raise RuntimeError("Integrated model fails the pair-sum identity.")
    abc = None
    if cfg["pupil"] == "circular":
        jx, jy, jz = np.diag(matrices[0])
        abc = np.array([jz, (jx+jy)/2-jz, (jx-jy)/2])
    return matrices, abc


def whitening(cfg, transform):
    cov = np.eye(4) if cfg["input_covariance"] is None else np.asarray(cfg["input_covariance"], float)
    if cov.shape != (4, 4) or not np.isfinite(cov).all() or not np.allclose(cov, cov.T):
        raise ValueError("input_covariance must be finite, symmetric and 4 x 4.")
    np.linalg.cholesky(cov)  # fail clearly if not positive definite
    corrected = transform @ cov @ transform.T
    return np.linalg.solve(np.linalg.cholesky(corrected), np.eye(4))


def axis_distance(a, b):
    return np.rad2deg(np.arccos(np.clip(abs(np.dot(a, b)), 0, 1)))


class MaskFitter:
    """Multiple-start fit over the full upper hemisphere, modulo head-tail symmetry."""
    def __init__(self, matrices, whitener, cfg):
        self.q = matrices
        self.white = whitener
        self.cfg = cfg
        step = float(cfg["fit_grid_step_deg"])
        if not 0 < step <= 15 or int(cfg["fit_starts"]) < 4:
            raise ValueError("Use grid step 0..15 degrees and at least four fit starts.")
        theta, phi = np.meshgrid(np.unique(np.r_[np.arange(0, 90, step), 90]),
                                 np.arange(0, 360, step), indexing="ij")
        self.angles = np.deg2rad(np.column_stack([theta.ravel(), phi.ravel()]))
        self.axes = unit_axis(self.angles[:, 0], self.angles[:, 1])
        f = predict(matrices, self.angles[:, 0], self.angles[:, 1]) @ whitener.T
        norms = np.linalg.norm(f, axis=1)
        if np.any(norms <= 0):
            raise ValueError("Pupil gives a zero response for a candidate orientation.")
        self.normalised = f/norms[:, None]

    def solve(self, intensities):
        yw = self.white @ intensities
        norm = np.linalg.norm(yw)
        target = yw/norm
        scores = self.normalised @ target
        seeds = []
        # Separate seeds spatially so both tilt branches and other minima are explored.
        for k in np.argsort(scores)[::-1]:
            if all(axis_distance(self.axes[k], self.axes[j]) >= 15 for j in seeds):
                seeds.append(k)
            if len(seeds) == int(self.cfg["fit_starts"]):
                break

        def residual(angles, with_scale=False):
            f = self.white @ predict(self.q, angles[0], angles[1])
            scale = max(0.0, float(np.dot(f, target)/np.dot(f, f)))
            error = scale*f-target
            return (error, scale*norm) if with_scale else error

        solutions = []
        for k in seeds:
            result = least_squares(
                residual, self.angles[k], bounds=([0, -np.inf], [np.pi/2, np.inf]),
                ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=300,
            )
            if not result.success:
                continue
            theta, phi = result.x[0], result.x[1] % (2*np.pi)
            if abs(theta-np.pi/2) < 1e-8:
                phi %= np.pi
            error, scale = residual((theta, phi), True)
            solutions.append({"theta_deg":float(np.rad2deg(theta)),
                              "phi_deg":float(np.rad2deg(phi)),
                              "scale":float(scale),
                              "relative_residual":float(np.linalg.norm(error))})
        if not solutions:
            raise RuntimeError("All local orientation fits failed to converge.")
        distinct = []
        for s in sorted(solutions, key=lambda r:r["relative_residual"]):
            d = unit_axis(*np.deg2rad([s["theta_deg"], s["phi_deg"]]))
            if all(axis_distance(d, unit_axis(*np.deg2rad([t["theta_deg"], t["phi_deg"]]))) > 1
                   for t in distinct):
                distinct.append(s)
        best_error = distinct[0]["relative_residual"]
        tolerance = float(self.cfg["equivalent_residual_tol"])
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("equivalent_residual_tol must be finite and nonnegative.")
        equivalent = [s for s in distinct if s["relative_residual"] <= best_error+tolerance]
        return equivalent


def recover(values, matrices, abc, transform, cfg, saturated=None, indices=None,
            saturation_checked=False, time=None):
    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("Input must have shape N x 4.")
    n = len(values)
    saturated = np.zeros(n, bool) if saturated is None else boolean_flags(saturated, n)
    indices = np.arange(n) if indices is None else np.asarray(indices)
    corrected = values @ transform.T
    white = whitening(cfg, transform)
    fitter = MaskFitter(matrices, white, cfg) if abc is None else None
    rows, alternatives = [], []
    for k, y in enumerate(corrected):
        row = dict(sample_index=int(indices[k]),
                   time_s=float(time[k]) if time is not None else np.nan,
                   saturation_checked=bool(saturation_checked), saturated=bool(saturated[k]),
                   status="invalid", X=np.nan, Y=np.nan, r=np.nan,
                   theta_deg=np.nan, phi_deg=np.nan, phi_mod180_deg=np.nan,
                   scale=np.nan, relative_residual=np.nan, pair_sum_imbalance=np.nan,
                   n_equivalent_found=0, ambiguous=False)
        row.update({"I"+str(angle):float(y[j]) for j, angle in enumerate(ORDER)})
        reason = ("saturated" if saturated[k] else
                  "nonfinite" if not np.isfinite(y).all() else
                  "negative_intensity" if np.any(y < 0) else
                  "nonpositive_pair_sum" if min(y[0]+y[1], y[2]+y[3]) <= 0 else None)
        if reason:
            row["status"] = reason
            rows.append(row)
            continue
        x, yy = (y[0]-y[1])/(y[0]+y[1]), (y[2]-y[3])/(y[2]+y[3])
        radius = np.hypot(x, yy)
        row.update(X=float(x), Y=float(yy), r=float(radius),
                   pair_sum_imbalance=float((y[0]+y[1]-y[2]-y[3])/y.sum()))
        if abc is not None:
            a, b, c = abc
            limit = c/(a+b)
            if radius > limit+1e-12:  # only numerical roundoff at the boundary is tolerated
                row["status"] = "above_circular_r_limit"
                rows.append(row)
                continue
            u = np.clip(a*radius/(c-b*radius), 0, 1)
            theta, phi = np.arcsin(np.sqrt(u)), (np.arctan2(yy, x)/2) % np.pi
            f, yw = white @ predict(matrices, theta, phi), white @ y
            scale = max(0.0, float(np.dot(f, yw)/np.dot(f, f)))
            error = np.linalg.norm(scale*f-yw)/np.linalg.norm(yw)
            best = dict(theta_deg=float(np.rad2deg(theta)), phi_deg=float(np.rad2deg(phi)),
                        scale=scale, relative_residual=float(error))
            solutions = [best]
            if 1e-6 < theta < np.pi/2-1e-6:
                solutions.append(dict(best, phi_deg=(best["phi_deg"]+180) % 360))
        else:
            try:
                solutions = fitter.solve(y)
            except RuntimeError:
                row["status"] = "fit_failed"
                rows.append(row)
                continue
        best = solutions[0]
        row.update(best, status="recovered" if abc is not None else "fitted",
                   n_equivalent_found=len(solutions), ambiguous=len(solutions) > 1)
        row["phi_mod180_deg"] = row["phi_deg"] % 180
        if row["theta_deg"] < 1e-5:
            row["phi_deg"] = row["phi_mod180_deg"] = np.nan
        rows.append(row)
        for rank, solution in enumerate(solutions[1:], 2):
            alternatives.append(dict(sample_index=int(indices[k]), solution_rank=rank, **solution))
    return rows, alternatives, corrected


def clean_json(value):
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, dict):
        return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def save_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_outputs(out, rows, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    valid = [r for r in rows if r["status"] in ("recovered", "fitted")]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    if valid:
        get = lambda key: np.array([r[key] for r in valid])
        time_available = np.isfinite(get("time_s")).all()
        t = get("time_s") if time_available else get("sample_index")
        xlabel = "Time (s)" if time_available else "Sample index"
        ax[0, 0].scatter(get("X"), get("Y"), s=9, c=t, cmap="viridis")
        ax[0, 0].set(xlabel="Anisotropy X", ylabel="Anisotropy Y", aspect="equal")
        for axis, key, label in ((ax[0, 1], "theta_deg", "Theta from optical axis (deg)"),
                                  (ax[1, 0], "phi_mod180_deg", "Phi modulo 180 deg"),
                                  (ax[1, 1], "relative_residual", "Relative weighted fit residual")):
            axis.scatter(t, get(key), s=8)
            axis.set(xlabel=xlabel, ylabel=label)
    else:
        ax[0, 0].text(.5, .5, "No recovered samples", ha="center")
    fig.suptitle("Per-sample recovery; alternative solutions are listed in the CSV")
    fig.savefig(out/"diagnostics.png", dpi=180)
    plt.close(fig)
    if cfg["pupil"] == "image":
        mask, _, _ = read_mask(cfg)
        cx, cy = cfg["mask_centre_xy"]
        radius = cfg["mask_outer_radius_px"]
        angle = np.deg2rad(cfg["mask_rotation_deg"])
        flip = -1 if cfg["mask_flip_x"] else 1
        fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
        ax.imshow(mask, vmin=0, vmax=1, cmap="gray")
        ax.add_patch(Circle((cx, cy), radius, fill=False, color="#e08832"))
        for label, dx, dy in (("0 deg", flip*np.cos(angle), np.sin(angle)),
                              ("90 deg", flip*np.sin(angle), -np.cos(angle))):
            end = (cx+.7*radius*dx, cy+.7*radius*dy)
            ax.annotate(label, end, color="#31a7cc")
            ax.annotate("", end, (cx, cy), arrowprops=dict(arrowstyle="->", color="#31a7cc"))
        ax.set(title="White = transmitted; arrows = assumed analyser axes",
               xlabel="Image column", ylabel="Image row")
        fig.savefig(out/"pupil_preview.png", dpi=180)
        plt.close(fig)


def run(cfg, demo=False):
    matrices, abc = build_model(cfg)
    transform, calibration = correction_matrix(cfg)
    truth = None
    if demo:
        theta = np.deg2rad(np.linspace(15, 80, 12))
        phi = np.deg2rad(np.arange(12)*29+7)
        ideal = 1000*predict(matrices, theta, phi)
        values = ideal @ np.linalg.inv(transform).T
        time, flags, indices, checked = np.arange(12)*.01, np.zeros(12, bool), np.arange(12), True
        truth = [{"sample_index":k, "theta_deg":float(np.rad2deg(t)),
                  "phi_deg":float(np.rad2deg(p) % 360)} for k,(t,p) in enumerate(zip(theta, phi))]
    else:
        if not cfg["input_file"]:
            raise ValueError("Set input_file, or run --demo for explicitly simulated input.")
        values, time, flags, indices, checked = read_input(cfg)
    print(calibration, flush=True)
    print(f"{len(values)} samples; pupil={cfg['pupil']}; no temporal averaging.", flush=True)
    if cfg["pupil"] == "image":
        print("Fitting the image-mask model; this is slower than the circular inverse.", flush=True)
    rows, alternatives, corrected = recover(values, matrices, abc, transform, cfg,
                                            flags, indices, checked, time)
    destination = cfg["output_dir"] or (
        "analysis/orientation_recovery/" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out = path_value(destination)
    out.mkdir(parents=True, exist_ok=False)  # never replace a previous analysis
    save_csv(out/"angles.csv", rows)
    save_csv(out/"alternative_solutions.csv", alternatives,
             ["sample_index", "solution_rank", "theta_deg", "phi_deg", "scale", "relative_residual"])
    np.savez(out/"model_and_channels.npz", Q=matrices, transform=transform,
             corrected_channels=corrected, input_channels=values, sample_indices=indices)
    if truth is not None:
        save_csv(out/"demo_truth.csv", truth)
    metadata = dict(version=VERSION, simulated_input=demo, settings=cfg,
                    channel_order=ORDER, calibration=calibration,
                    ABC=abc, r_limit=None if abc is None else abc[2]/(abc[0]+abc[1]),
                    effective_na_inner=(None if abc is None else cfg["na_inner"]
                                        if cfg["na_inner"] is not None else
                                        .38 if cfg["detector"] == "apd_r87" else .39),
                    saturation_checked=checked, processed_samples=len(rows),
                    recovered_samples=sum(r["status"] in ("fitted", "recovered") for r in rows),
                    ambiguous_samples=sum(r["ambiguous"] for r in rows),
                    weighting="Input covariance propagated through the applied linear correction; identity input covariance if unspecified.",
                    angle_convention="Theta 0..90; image phi 0..360 on upper hemisphere; circular phi 0..180. Head-tail equivalence remains.",
                    limitations=["Single lossless interface; no near-field or multilayer effects.",
                                 "No background/interference removal or automatic gain calibration.",
                                 "A numerical fit is not proof of a rod or a valid physical model.",
                                 "Multi-start search reports alternatives found, not a guarantee of uniqueness.",
                                 "Residual tolerance is numerical, not a statistical confidence interval.",
                                 "Saturation must be supplied from raw data, not inferred from subtracted intensities."])
    if cfg["mask_file"] and cfg["pupil"] == "image":
        metadata["mask_sha256"] = hashlib.sha256(path_value(cfg["mask_file"]).read_bytes()).hexdigest()
    (out/"settings_and_model.json").write_text(json.dumps(clean_json(metadata), indent=2, allow_nan=False), encoding="utf-8")
    plot_outputs(out, rows, cfg)
    print(f"Saved: {out}", flush=True)
    return out, rows, alternatives


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="Optional JSON overrides of SETTINGS.")
    parser.add_argument("--demo", action="store_true", help="Use explicitly simulated known-angle inputs.")
    parser.add_argument("--output", help="New output directory; existing directories are not overwritten.")
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.config:
        supplied = json.loads(args.config.read_text(encoding="utf-8"))
        unknown = set(supplied)-set(cfg)
        if unknown:
            parser.error("Unknown settings: "+", ".join(sorted(unknown)))
        cfg.update(supplied)
    if args.output:
        cfg["output_dir"] = args.output
    try:
        run(cfg, demo=args.demo)
    except (ValueError, FileExistsError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

