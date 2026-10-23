"""Reproducible, camera-free demonstration of the GUI orientation controls.

Run from the repository: .venv/Scripts/python.exe analysis/examples/simulate_intensity_orientation.py
Generated data are explicitly synthetic and live outside experimental recordings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from polarcam.optics import camera_theta_models
from polarcam.live import intensity_spots
from polarcam.live.acquisition_helpers import save_raw_peak


def build_signals(frames=240, fps=80., seed=20261017):
    """Return ideal sensor signals and explicit per-frame ground truth.

    The PSF is constant within each 2x2 analyzer cell to isolate averaging from
    spatial sampling errors. No motion during exposure or instrument calibration
    is simulated. Noise is added separately, in DN rather than photon units.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(frames) / fps
    theta = np.tile([20., 30., 60., 75., 60., 50., 30., 45., 55., 20., 70., 30.], (frames, 1))
    phi = np.tile([25., 55., 100., 145., 0., 45., 75., 120., 80., 25., 40., 75.], (frames, 1))
    strength = np.ones_like(theta)
    phi[:, 4] = 360*np.arange(frames)/frames
    phi[:, 5] += 20*np.sin(2*np.pi*2*t)
    high = (np.arange(frames)//40) % 2 == 1
    theta[high, 6] = 60
    theta[high, 11] = 60
    strength[:, 7] = np.where(high, .25, 1)
    for i in range(1, frames):
        phi[i, 8] = 80 + .96*(phi[i-1, 8]-80) + rng.normal(0, 2)
    strength[:, 9] = .3
    strength[:, 10] = 4
    model = camera_theta_models()["water"]
    a, b, c = (model[k] for k in ("A", "B", "C"))
    sin2 = np.sin(np.radians(theta))**2
    # Equal rods with circular-excitation sin²(theta), plus collection efficiency.
    mean = 1400 * strength * sin2 * (a+b*sin2)/(a+b)
    # A deliberate counterexample: the same switching angles at equal brightness.
    mean[:, 11] = 350
    radius = c*sin2/(a+b*sin2)
    angles = np.radians(np.array([0, 90, 45, 135]))
    channels = mean[..., None]*(1+radius[..., None]*np.cos(2*(angles- np.radians(phi)[..., None])))
    yy, xx = np.indices((128, 192))
    centers = np.array([(48+96*(i % 4), 42+86*(i//4)) for i in range(12)])
    signal = np.zeros((frames, 256, 384), dtype=np.float32)
    for i, (x, y) in enumerate(centers):
        psf = np.exp(-((xx-x/2)**2+(yy-y/2)**2)/(2*1.6**2)).astype(np.float32)
        for channel, (row, col) in enumerate(((1, 1), (0, 0), (0, 1), (1, 0))):
            signal[:, row::2, col::2] += channels[:, i, channel, None, None]*psf
    labels = ["A: fixed 20°", "B: fixed 30°", "C: fixed 60°", "D: fixed 75°",
              "E: full azimuth rotation, θ=60°", "F: rocking φ, θ=50°",
              "G: θ=30/60°, natural brightness", "H: brightness blinking, θ=45°",
              "I: confined random φ, θ=55°", "J: faint fixed 20°",
              "K: saturated, θ=70°", "L: θ=30/60°, equal brightness"]
    return signal, dict(time_s=t, theta_deg=theta, phi_deg=phi, peak_channel_dn=channels,
                        centers=centers, labels=np.array(labels), fps=fps, seed=seed), model


def make_background(shape):
    yy, xx = np.indices((shape[0]//2, shape[1]//2))
    mean = 38 + .15*xx + 85*np.exp(-((xx-140)**2+(yy-35)**2)/(2*28**2))
    background = np.empty(shape, dtype=np.uint16)
    for angle, (row, col) in zip([0, 90, 45, 135], ((1, 1), (0, 0), (0, 1), (1, 0))):
        background[row::2, col::2] = np.rint(mean*(1+.32*np.cos(np.radians(2*(angle-25)))))
    return background


def summarize(stack, truth, model, name, raw_peak):
    # Use the GUI's own extraction and averaging code; detector matching is checked
    # separately in the GUI integration test, so missing detections cannot be hidden.
    bounds = [(int(x)-9, int(x)+9, int(y)-9, int(y)+9) for x, y in truth["centers"]]
    values = np.array([intensity_spots.channel_means(frame, bounds) for frame in stack])
    clipped = np.array([np.any(raw_peak[top:bottom, left:right] >= 4095) for left, right, top, bottom in bounds])
    result = []
    for method in intensity_spots.AVERAGING_METHODS:
        for window in (1, 10, None):
            averaged = intensity_spots.average_directions(values, model, method, window)
            averaged["directions"][:, clipped] = np.nan
            theta = intensity_spots.theta_distribution(averaged["directions"])["theta_deg"]
            for i, label in enumerate(truth["labels"]):
                finite = theta[:, i][np.isfinite(theta[:, i])]
                result.append(dict(dataset=name, spot=label, method=method, frames_per_average=window or "All",
                                   valid_windows=len(finite), clipped=bool(clipped[i]),
                                   median_theta_deg=float(np.median(finite)) if len(finite) else None))
    return result


def write_demo(output):
    output.mkdir(parents=True, exist_ok=True)
    signal, truth, model = build_signals()
    background = make_background(signal.shape[1:])
    rng = np.random.default_rng(int(truth["seed"])+1)
    clean = np.clip(np.rint(signal), 0, 4095).astype(np.uint16)
    raw = np.clip(np.rint(signal+background+rng.normal(0, 2, signal.shape)), 0, 4095).astype(np.uint16)
    subtracted = np.maximum(raw.astype(np.int32)-background, 0).astype(np.uint16)
    bg_path = output/"known_background.npy"
    np.save(bg_path, background, allow_pickle=False)
    digest = hashlib.sha256(bg_path.read_bytes()).hexdigest()
    np.savez(output/"truth.npz", **truth)
    summary = []
    for name, stack in (("01_ideal", clean), ("02_with_background", raw), ("03_background_subtracted", subtracted)):
        path = output/(name+".npy")
        np.save(path, stack, allow_pickle=False)
        is_subtracted = name.startswith("03")
        meta = dict(synthetic=True, fps=float(truth["fps"]), phase_marker_appended=False,
                    roi={"OffsetX": 0, "OffsetY": 0},
                    conditions={"recording_role": "SYNTHETIC GUI DEMO", "interference_drive": "not simulated"},
                    background={"background_subtracted": is_subtracted},
                    model=model, seed=int(truth["seed"]),
                    notes="Synthetic 2x2-cell-constant Gaussian PSFs. Not experimental data or a calibration. "
                          "240 individual snapshots, no exposure integration. Raw noisy variant uses 2 DN Gaussian noise. "
                          "known_background.npy is exact prescribed background, not a measured temporal minimum.")
        if is_subtracted:
            meta["background"].update(background_profile_path=str(bg_path.resolve()), background_profile_sha256=digest)
        raw_peak = raw.max(axis=0) if is_subtracted else stack.max(axis=0)
        meta["actual"] = {"fps": float(truth["fps"]), "raw_peak": save_raw_peak(path, raw_peak, len(stack))}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary.extend(summarize(stack, truth, model, name, raw_peak))
    with (output/"averaging_results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    fig = Figure(figsize=(12, 7), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    # Display-only cell means, fixed gain, first frame; traces still use full precision.
    frame = clean[0].astype(float)
    cells = (frame[::2, ::2]+frame[1::2, ::2]+frame[::2, 1::2]+frame[1::2, 1::2])/4
    ax.imshow(cells, cmap="gray", vmin=0, vmax=500, extent=(0, 384, 256, 0))
    for (x, y), label in zip(truth["centers"], truth["labels"]):
        ax.scatter(x, y, s=220, facecolors="none", edgecolors="#71dcff")
        ax.text(x-43, y+22, label.replace(": ", ":\n").replace(", ", "\n"), color="white", fontsize=8)
    ax.set(title="SYNTHETIC orientation demo · first frame · fixed display gain", xlabel="Sensor x (pixels)", ylabel="Sensor y (pixels)")
    fig.savefig(output/"spot_map.png", dpi=160)
    rows = []
    for i in (1, 2, 4, 6, 7, 11):
        label = truth["labels"][i]
        numbers = [next(row["median_theta_deg"] for row in summary if row["dataset"] == "01_ideal"
                        and row["spot"] == label and row["method"] == method and row["frames_per_average"] == "All")
                   for method in intensity_spots.AVERAGING_METHODS]
        rows.append(f"<tr><td>{label}</td>"+"".join(f"<td>{v:.1f}°</td>" for v in numbers)+"</tr>")
    html = """<!doctype html><meta charset="utf-8"><title>Synthetic orientation demo</title>
<style>body{max-width:1080px;margin:32px auto;font:17px/1.5 system-ui;color:#24333c}img{width:100%}td,th{padding:8px 12px;border-bottom:1px solid #ddd;text-align:left}code{background:#eee;padding:2px 5px}</style>
<h1>Synthetic orientation demo</h1><p>12 known spots · 240 frames · 80 FPS · 256 × 384 pixels. These are software test cases, not experimental data.</p>
<ol><li>In <b>Spot detection</b>, select <b>Intensity</b> and open <a href="01_ideal.npy">01_ideal.npy</a>.</li>
<li>Set <b>DoG threshold = 2</b>, <b>Spot window = 19</b>, then <b>Update analysis</b>. At k=2 the current GUI finds 10 candidates: A and J are missed; saturated K is detected and excluded from orientation statistics. Try <b>Add spot: click map</b> for the two dim spots.</li>
<li>Keep <b>Sample medium = water</b>. Leave <b>Each frame (1)</b> selected and click <b>Show orientation distributions…</b>. Compare the map and known angles below.</li>
<li>Switch to <b>All frames</b>, which enables <b>Averaging step</b>, and try all three methods. Click <b>Show orientation distributions…</b> again after changing controls. The selected-spot sidebar traces do not change with these averaging settings.</li>
<li>Compare <a href="02_with_background.npy">02_with_background.npy</a> and <a href="03_background_subtracted.npy">03_background_subtracted.npy</a>. These contain the same noisy measurements, before/after subtracting the exact synthetic background. Opening a file does not apply the currently loaded live background.</li></ol>
<img src="spot_map.png" alt="Labelled map of twelve synthetic spots">
<h2>What averaging changes</h2><p>Ideal file, all frames averaged, using the GUI's extraction and recovery functions at the known centres (including dim spots missed by automatic detection). Saturated K is excluded. Values below are means in the selected space, not a list of angles visited. Frame-by-frame results retain the switching states and rotating rod's 60° tilt.</p>
<table><tr><th>Spot</th><th>3D Cartesian</th><th>Anisotropy X/Y</th><th>Four intensities</th></tr>"""+"".join(rows)+"""</table>
<p>E rotates through a full turn at constant θ=60°: averaging can make it appear close to vertical. G spends equal time at 30° and 60°, with natural sin²θ excitation; the brighter state has more weight when averaging intensities. L repeats those angles with artificially equal brightness to isolate that weighting. K is intentionally clipped and its angles are not valid.</p>
<p><b>Recommended starting point:</b> use <b>Each frame (1)</b> for individual-frame orientation, and treat averaging methods as optional diagnostics. The sphere/projection views show the same recovered values; they do not independently validate θ.</p>
<p>Limitations: prescribed ideal dipole optics, cell-constant Gaussian images, no realistic orientation-dependent PSF, shot-noise calibration, interference, exposure blur, or substrate interactions. The background is exactly known; this does not test whether a real minimum background is correct.</p>
<p><a href="averaging_results.csv">Full numeric results</a> · <a href="truth.npz">Per-frame ground truth</a> · <a href="known_background.npy">Known synthetic background</a></p>"""
    (output/"index.html").write_text(html, encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), "datasets": 3, "frames": len(clean), "spots": 12}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2]/"data/simulations/intensity_orientation_demo")
    write_demo(parser.parse_args().output)
