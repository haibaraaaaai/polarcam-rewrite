"""Internal figure builder: masked forward model -> circular-hole angle inverse.

Not part of the portable mask-recovery script. Run with the repository Python.
Writes the plotted data, finer-grid statistics and PNG. No inline TeX is generated.
No detector matrix, gain, noise, fitted rod brightness or experimental data enter.
"""
from pathlib import Path
import csv
import json
import hashlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm

from optics_simulation import build_model, simulate_intensities
from polarcam.optics import annular_coefficients

HERE = Path(__file__).resolve().parent
NS, NO, OUTER = 1.330, 1.5126818092912566, 1.30
LEVELS = np.logspace(-3, 2, 25)
COLOURS = plt.get_cmap("viridis")(np.linspace(0, 1, 24))
CMAP = ListedColormap(COLOURS)
CMAP.set_bad("#bdbdbd")
NORM = LogNorm(LEVELS[0], LEVELS[-1])


def errors(model, inner, theta, phi):
    intensity = simulate_intensities(theta, phi, model=model)
    x = (intensity[..., 0]-intensity[..., 2])/(intensity[..., 0]+intensity[..., 2])
    y = (intensity[..., 1]-intensity[..., 3])/(intensity[..., 1]+intensity[..., 3])
    r = np.hypot(x, y)
    a, b, c = annular_coefficients(OUTER, inner, NS, NO)
    valid = r <= c/(a+b)+1e-12
    recovered_theta = np.full(theta.shape, np.nan)
    recovered_theta[valid] = np.rad2deg(np.arcsin(np.sqrt(np.clip(
        a*r[valid]/(c-b*r[valid]), 0, 1))))
    recovered_phi = np.rad2deg(np.arctan2(y, x)/2)
    return recovered_theta-theta, (recovered_phi-phi+90) % 180-90, valid


def main():
    # Plot bins span 0..90 x 0..360. The undefined theta=0 pole is not sampled.
    theta, phi = np.meshgrid(np.arange(.5, 90, 1), np.arange(2.5, 360, 5))
    fine_theta, fine_phi = np.meshgrid(np.arange(1, 90.001, .25), np.arange(0, 360, 2))
    summary = {"n_sample": NS, "n_oil": NO, "na_outer": OUTER,
               "forward": "Measured-hole model, calibrated circular outer pupil, no noise",
               "inverse": "Analytic circular-hole formula with independently integrated A,B,C",
               "difference": "annulus-recovered minus true input; phi wrapped modulo 180 degrees",
               "mask_registration": "prepared image axes, no extra rotation/reflection; not experimentally verified",
               "statistics_grid": "theta 1..90 step .25 deg; phi 0..358 step 2 deg",
               "figure_grid": "theta .5..89.5 step 1 deg; phi 2.5..357.5 step 5 deg"}
    arrays, rows = [], []
    for name, inner in (("r85", .39), ("r87", .38)):
        model = build_model(name+"_pupil_transmission.tif", n_sample=NS, n_oil=NO)
        dt, dp, valid = errors(model, inner, theta, phi)
        arrays.extend((dt, dp))
        ft, fp, fv = errors(model, inner, fine_theta, fine_phi)
        stats = {"na_inner": inner,
                 "mask_sha256": hashlib.sha256((HERE/(name+"_pupil_transmission.tif")).read_bytes()).hexdigest()}
        for low, high in ((1, 90), (5, 85), (10, 80)):
            selected = (fine_theta >= low) & (fine_theta <= high)
            stats[f"theta_{low}_{high}"] = {
                "max_abs_theta_error_deg": float(np.nanmax(np.abs(ft[selected]))),
                "max_abs_phi_error_deg": float(np.max(np.abs(fp[selected]))),
                "invalid_theta_fraction": float(np.mean(~fv[selected]))}
        summary[name] = stats
        rows.extend(zip([name]*theta.size, theta.ravel(), phi.ravel(),
                        dt.ravel(), dp.ravel(), valid.ravel()))
    with (HERE/"mask_annulus_errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["setup", "theta_input_deg", "phi_input_deg", "delta_theta_deg",
                         "delta_phi_mod180_deg", "valid_annulus_theta"])
        writer.writerows(rows)
    (HERE/"mask_annulus_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.7), layout="constrained")
    titles = [r"A  R85: $|\Delta\theta|$", r"B  R85: $|\Delta\varphi|$",
              r"C  R87: $|\Delta\theta|$", r"D  R87: $|\Delta\varphi|$"]
    for ax, data, title in zip(axes.flat, arrays, titles):
        image = ax.imshow(np.ma.masked_invalid(np.maximum(np.abs(data), .001)),
                          origin="lower", extent=(0, 90, 0, 360), aspect="auto",
                          cmap=CMAP, norm=NORM, interpolation="nearest")
        ax.set(title=title, xlabel=r"Input $\theta$ (deg)", ylabel=r"Input $\varphi$ (deg)",
               xticks=[0, 30, 60, 90], yticks=[0, 90, 180, 270, 360])
    bar = fig.colorbar(image, ax=axes, location="bottom", shrink=.82, pad=.07,
                       ticks=[.001, .01, .1, 1, 10, 100], aspect=45)
    bar.set_ticklabels(["<=0.001", "0.01", "0.1", "1", "10", "100"])
    bar.set_label("Absolute angle error (degrees; logarithmic colour scale)")
    fig.suptitle("Measured-hole intensities recovered with the circular-hole approximation\n"
                 "Water n=1.330; oil n=1.512682; outer NA=1.30; inner NA=0.39 / 0.38", fontsize=11)
    fig.savefig(HERE/"mask_annulus_errors.png", dpi=300)
    plt.close(fig)

    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
