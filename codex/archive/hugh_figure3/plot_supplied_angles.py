"""Plot Hugh's supplied angle CSV without transforming or averaging its values."""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/bfm/hugh_figure3_20261016/file8_time_phi_theta_degrees.csv"
OUT = Path(__file__).resolve().parent


def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    data = np.array([[float(row[k]) for k in ("time", "phi", "theta")]
                     for row in rows], dtype=float)
    assert data.shape == (5000, 3)
    assert np.isfinite(data).all() and (np.diff(data[:, 0]) > 0).all()
    t, phi, theta = data.T
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titlesize": 13,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "path.simplify": False, "agg.path.chunksize": 0,
        "svg.hashsalt": "hugh-supplied-angles-20261016",
    })
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.5), sharex=True)
    fig.subplots_adjust(left=.13, right=.98, top=.91, bottom=.12, hspace=.27)
    for ax, y, color, title, ylabel in zip(
        axes, (phi, theta), ("#176a87", "#bd641e"),
        ("A  Unwrapped azimuth φ", "B  Polar angle θ"),
        ("φ (degrees)", "θ (degrees)"),
    ):
        line, = ax.plot(t, y, color=color, linewidth=.65)
        # The exported line contains every supplied sample in its original order.
        np.testing.assert_array_equal(line.get_xdata(), t)
        np.testing.assert_array_equal(line.get_ydata(), y)
        ax.set(title=title, ylabel=ylabel, xlim=(t[0], t[-1]))
        ax.grid(axis="both", color=".90", linewidth=.5)
        ax.set_axisbelow(True)
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[1].set_xlabel("Time (s)")
    fig.suptitle("Hugh’s Mode 2 recording · supplied angles", fontsize=15, y=.98)
    fig.text(.13, .025,
             "All 5,000 samples · no averaging, smoothing or rewrapping · "
             "time and angle values unchanged from the CSV", fontsize=10, color=".3")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"supplied_angles_vs_time.{ext}", dpi=400,
                    facecolor="white", metadata={"Creator": "Polarcam"})
    plt.close(fig)
    summary = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "samples": len(t), "time_range_s": [float(t[0]), float(t[-1])],
        "phi_range_deg": [float(phi.min()), float(phi.max())],
        "theta_range_deg": [float(theta.min()), float(theta.max())],
        "processing": "None; every supplied CSV row plotted unchanged.",
        "png_pixels": [5000, 3000], "vector_formats": ["pdf", "svg"],
    }
    (OUT / "supplied_angles_metadata.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
