"""Four intensities -> rod angles, using a measured hole mask.

Adapted from the supplied optics_simulation.py; this version uses the guide's
Fresnel + BFP power mapping and inverts the SAME model used for the forward
calculation. Dependencies: numpy, scipy, Pillow. No detector-specific processing.

Keep this file and the two supplied transmission TIFFs in the same folder.
QUICK USE (from Python or a notebook opened in that folder):
    from optics_simulation import build_model, recover_angles
    model = build_model(mask="r85_pupil_transmission.tif",
                        n_sample=1.330, n_oil=1.512682)
    result = recover_angles(I0=100, I45=90, I90=50, I135=60, model=model)
    print(result["theta_deg"], result["phi_deg"])

For R87 use mask="r87_pupil_transmission.tif". The mask describes the pupil only,
not a camera/APD or its calibration. There is no A,B,C or annulus mode here.
Input intensities must already be comparable ideal analyser channels: any
detector/gain/matrix correction is upstream. Four numbers or arrays are accepted;
one input sample produces one result, with no temporal averaging.

CHANNEL ORDER for arrays returned by simulate_intensities: [0,45,90,135], as in
the supplied simulation (different from some existing APD arrays). Keyword
arguments in recover_angles avoid that ambiguity. All public angles are degrees.

The model is an ideal linear dipole with a single, lossless sample/oil effective
interface, propagating rays and an ideal objective. It is not a multilayer or
near-field model. The arbitrary common brightness scale cancels from recovery.
Fits search phi=0..360 on the upper hemisphere; inspect ALL returned solutions,
not just the first fit. The supplied masks' analyser-axis registration is an
assumption, not a current experimental calibration.

Run this file directly for a small explicitly simulated example with both masks.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from scipy.optimize import least_squares

CHANNEL_ORDER = (0, 45, 90, 135)
HERE = Path(__file__).resolve().parent


def _axis(theta, phi):
    """Internal angles in radians; last dimension is Cartesian x,y,z."""
    theta, phi = np.broadcast_arrays(theta, phi)
    return np.stack((np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi),
                     np.cos(theta)), axis=-1)


def _predict(response, theta, phi):
    d = _axis(theta, phi)
    return np.einsum("...a,jab,...b->...j", d, response, d)


def _axis_distance(a, b):
    return np.rad2deg(np.arccos(np.clip(np.abs(np.dot(a, b)), 0, 1)))


def _image_grid(path, centre_xy, outer_radius_px, na_outer, white,
                rotation_deg, flip_x):
    """Circular outer pupil minus enclosed measured holes, on [row,column] axes.

    Integrate the calibrated outer circle by quadrature and subtract the blocked
    pixels. This avoids treating its rasterised edge as an optical irregularity.
    Only the holes come from the image; masks cutting the outer rim are rejected.
    """
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim != 2 or not (np.isin(mask, [0, 1]).all()
                              or np.isin(mask, [0, 255]).all()):
        raise ValueError("Use a single-channel binary mask (0/1 or 0/255).")
    if white not in ("transmit", "block"):
        raise ValueError("white must be 'transmit' or 'block'.")
    transmit = mask != 0 if white == "transmit" else mask == 0
    centre = np.asarray(centre_xy, float)
    if (centre.shape != (2,) or not np.isfinite(centre).all()
            or not np.isfinite(outer_radius_px) or outer_radius_px <= 0
            or not np.isfinite(rotation_deg)):
        raise ValueError("Give a finite centre, positive outer radius and rotation.")
    cx, cy = centre
    height, width = mask.shape
    r = outer_radius_px
    if cx-r < -.5 or cy-r < -.5 or cx+r > width-.5 or cy+r > height-.5:
        raise ValueError("The mask must cover the full outer pupil; use the prepared R85/R87 TIFFs.")
    row, col = np.indices(mask.shape)
    x, y = (col-cx)*na_outer/r, (cy-row)*na_outer/r
    radius = np.hypot(col-cx, cy-row)
    holes = binary_fill_holes(transmit) & ~transmit
    if np.any(~transmit & ~holes & (radius < r-1)) or np.any(holes & (radius > r-1)):
        raise ValueError("Use a complete circular outer pupil with enclosed hole(s); rim cuts are unsupported.")
    x, y = x[holes], y[holes]
    if flip_x:
        x = -x
    angle = np.deg2rad(rotation_deg)
    qx, qy = x*np.cos(angle)-y*np.sin(angle), x*np.sin(angle)+y*np.cos(angle)
    # Full circular pupil: no A,B,C reduction, integrate the vector fields.
    nodes, weights = np.polynomial.legendre.leggauss(128)
    radii, dr = (nodes+1)*na_outer/2, weights*na_outer/2
    q, chi = np.meshgrid(radii, np.arange(128)*2*np.pi/128, indexing="ij")
    area = np.broadcast_to((radii*dr)[:, None]*2*np.pi/128, q.shape)
    return (np.r_[q.ravel(), np.hypot(qx, qy)],
            np.r_[chi.ravel(), np.arctan2(qy, qx)],
            np.r_[area.ravel(), np.full(len(x), -(na_outer/r)**2)])


def build_model(mask, n_sample=1.33, n_oil=1.5126818092912566, *, na_outer=1.30,
                centre_xy=(500, 500), outer_radius_px=350,
                white="transmit", rotation_deg=0, flip_x=False):
    """Integrate the pupil once; reuse the returned model for many intensities.

    mask: binary full-pupil TIFF/PNG; relative paths are next to this .py file.
    n_oil is the effective glass/oil index at the measurement wavelength.
    Defaults use water and Type B oil at 632.8 nm, 23 C; set your own values.
    rotation_deg: after image y is flipped upwards and optional x reflection,
    rotate the image counterclockwise into the analyser x(0)/y(90) axes.
    Zero rotation is an assumption, not an experimentally verified registration.

    The supplied R85/R87 masks are 1000x1000 transmission images, with centre
    (500,500), outer radius 350 pixels. The historical R87 source transpose and
    physical scaling have ALREADY been applied in those files. Do not repeat it.
    For a new source image prepare a full-pupil mask first (guide section 7).
    The calibrated outer pupil is circular; measured holes must be enclosed
    inside it. A mask supplies the entire inner obstruction.
    """
    if (not np.isfinite([n_sample, n_oil, na_outer]).all()
            or not 0 < na_outer < min(n_sample, n_oil)):
        raise ValueError("Require 0 < NA_outer < both refractive indices (propagating rays only).")
    path = Path(mask)
    if not path.is_absolute():
        path = HERE/path
    q, chi, area = _image_grid(path, centre_xy, outer_radius_px, na_outer,
                               white, rotation_deg, flip_x)
    if len(q) == 0:
        raise ValueError("The pupil transmits no light.")

    # q = n_sample sin(alpha_sample) = n_oil sin(alpha_oil).
    # Calculate fields only INSIDE the pupil; no clipped angles or infinities.
    response = np.zeros((4, 3, 3))
    for start in range(0, len(q), 50000):
        sl = slice(start, start+50000)
        sin_s = q[sl]/n_sample
        cos_s = np.sqrt(1-sin_s**2)
        cos_o = np.sqrt(1-(q[sl]/n_oil)**2)
        ts = 2*n_sample*cos_s/(n_sample*cos_s+n_oil*cos_o)
        tp = 2*n_sample*cos_s/(n_oil*cos_s+n_sample*cos_o)
        cp, sp = np.cos(chi[sl]), np.sin(chi[sl])
        p = tp*cos_s
        # Correct FIELD factor. Squaring gives cos_o/cos_s^2, not 1/cos_o^2.
        # In an index-matched medium this reduces to 1/sqrt(cos_s).
        factor = (np.sqrt(cos_o)/cos_s)[:, None]
        ex = factor*np.column_stack((p*cp**2+ts*sp**2, (p-ts)*cp*sp, -tp*sin_s*cp))
        ey = factor*np.column_stack(((p-ts)*cp*sp, p*sp**2+ts*cp**2, -tp*sin_s*sp))
        weight = area[sl]/(4*np.pi*n_sample**2)
        for j, psi in enumerate(np.deg2rad(CHANNEL_ORDER)):
            field = ex*np.cos(psi)+ey*np.sin(psi)
            response[j] += np.einsum("na,nb,n->ab", field, field, weight)
    if np.linalg.eigvalsh(response).min() < -1e-12:
        raise ValueError("Invalid pupil response; check mask geometry and resolution.")
    return {"response": response, "mask": str(path)}


def simulate_intensities(theta_deg, phi_deg, *, model, scale=1.0):
    """Forward calculation; returns (...,4) in [0,45,90,135] order.

    Scale is an arbitrary common brightness, not detector gain. An excitation
    factor such as sin(theta)^2 may be included in scale if desired; the model
    itself describes collection from a dipole of fixed strength.
    """
    theta, phi, scale = np.broadcast_arrays(np.asarray(theta_deg, float),
                                            np.asarray(phi_deg, float),
                                            np.asarray(scale, float))
    if (not np.isfinite([theta, phi, scale]).all() or np.any((theta < 0) | (theta > 180))
            or np.any(scale < 0)):
        raise ValueError("Use finite angles, theta in 0..180 degrees and nonnegative scale.")
    return scale[..., None]*_predict(model["response"], np.deg2rad(theta), np.deg2rad(phi))


def _mask_solver(response):
    """Coarse hemisphere search followed by distinct local fits; no branch prior."""
    theta, phi = np.meshgrid(np.arange(0, 91, 5), np.arange(0, 360, 5), indexing="ij")
    angles = np.deg2rad(np.column_stack((theta.ravel(), phi.ravel())))
    axes = _axis(angles[:, 0], angles[:, 1])
    forward = _predict(response, angles[:, 0], angles[:, 1])
    norm = np.linalg.norm(forward, axis=1)
    if np.any(norm <= 0):
        raise ValueError("The mask gives zero signal for a candidate orientation.")
    normalised = forward/norm[:, None]

    def solve(y):
        length = np.linalg.norm(y)
        target = y/length
        seeds = []
        for k in np.argsort(normalised @ target)[::-1]:
            if all(_axis_distance(axes[k], axes[j]) >= 15 for j in seeds):
                seeds.append(k)
            if len(seeds) == 12:
                break

        def residual(angles):
            f = _predict(response, *angles)
            scale = max(0.0, np.dot(f, target)/np.dot(f, f))
            return scale*f-target

        fits = []

        def add_fit(th, ph):
            ph %= 2*np.pi
            if abs(th-np.pi/2) < 1e-8:
                ph %= np.pi
            fits.append({"theta_deg": float(np.rad2deg(th)),
                         "phi_deg": float(np.rad2deg(ph)),
                         "relative_residual": float(np.linalg.norm(residual((th, ph))))})

        for k in seeds:
            fit = least_squares(residual, angles[k], bounds=([0, -np.inf], [np.pi/2, np.inf]),
                                ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=400)
            if not fit.success:
                continue
            add_fit(*fit.x)
        # Check the hemisphere boundaries explicitly. A bounded 2-D fit can
        # stop just short of the equator when its theta derivative is tiny.
        add_fit(0.0, 0.0)
        for ph in np.deg2rad([0, 45, 90, 135]):
            boundary = least_squares(lambda v: residual((np.pi/2, v[0])), [ph],
                                     ftol=1e-12, xtol=1e-12, gtol=1e-12)
            if boundary.success:
                add_fit(np.pi/2, boundary.x[0])
        distinct = []
        for fit in sorted(fits, key=lambda v: v["relative_residual"]):
            d = _axis(*np.deg2rad([fit["theta_deg"], fit["phi_deg"]]))
            if all(_axis_distance(d, _axis(*np.deg2rad([f["theta_deg"], f["phi_deg"]]))) > .05
                   for f in distinct):
                distinct.append(fit)
        if not distinct:
            return []
        # Numerical equivalence only: not measurement uncertainty/confidence.
        return [f for f in distinct if f["relative_residual"] <= distinct[0]["relative_residual"]+1e-7]
    return solve


def recover_angles(I0, I45, I90, I135, *, model):
    """Recover each set of FOUR ALREADY CORRECTED intensities, without averaging.

    Scalar or broadcast-compatible arrays are accepted. Numerical outputs have
    their broadcast shape; solutions is a flat list (one list per input sample,
    row-major order). The first solution is reported in theta_deg/phi_deg.
    For image masks, all numerically equivalent solutions found are retained;
    multiple starts do not prove that every possible solution has been found.

    Equal-weight fit of four intensities, including a free common brightness,
    theta 0..90 and phi 0..360 degrees.
    Relative residual is ||fitted intensity - input|| / ||input||. A returned fit
    is not a statement that the sample is physical; inspect residuals and data.
    Zero/negative/nonfinite inputs retain NaN angles.
    """
    channels = np.broadcast_arrays(*[np.asarray(v, float) for v in (I0, I45, I90, I135)])
    shape = channels[0].shape
    values = np.stack(channels, axis=-1).reshape(-1, 4)
    result = {k: np.full(len(values), np.nan) for k in
              ("theta_deg", "phi_deg", "X", "Y", "r", "relative_residual", "pair_sum_imbalance")}
    status, solutions = [], []
    solver = _mask_solver(model["response"])
    for index, y in enumerate(values):
        reason = ("nonfinite" if not np.isfinite(y).all() else
                  "negative_intensity" if np.any(y < 0) else
                  "nonpositive_pair_sum" if min(y[0]+y[2], y[1]+y[3]) <= 0 else None)
        if reason:
            status.append(reason)
            solutions.append([])
            continue
        x, yy = (y[0]-y[2])/(y[0]+y[2]), (y[1]-y[3])/(y[1]+y[3])
        radius = np.hypot(x, yy)
        for key, value in (("X", x), ("Y", yy), ("r", radius),
                           ("pair_sum_imbalance", (y[0]+y[2]-y[1]-y[3])/y.sum())):
            result[key][index] = value
        fits = solver(y)
        status.append("ambiguous_fit" if len(fits) > 1 else "fitted" if fits else "fit_failed")
        for fit in fits:
            if fit["theta_deg"] < 1e-5:
                fit["phi_deg"] = np.nan  # azimuth is undefined at the pole
        if fits:
            for key in ("theta_deg", "phi_deg", "relative_residual"):
                result[key][index] = fits[0][key]
        solutions.append(fits)
    result = {key: value.reshape(shape) for key, value in result.items()}
    result.update(status=np.asarray(status).reshape(shape), solutions=solutions)
    return result


if __name__ == "__main__":
    for name in ("r85", "r87"):
        model = build_model(mask=name+"_pupil_transmission.tif")
        intensities = simulate_intensities(40, 25, model=model, scale=1000)
        result = recover_angles(*intensities, model=model)
        print(f"{name}: SIMULATED theta=40, phi=25; I0,I45,I90,I135={intensities.round(3)}")
        print("  Recovered solutions:", result["solutions"][0])
