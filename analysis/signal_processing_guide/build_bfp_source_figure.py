"""Build the guide's two-panel PNG from the prepared pupil transmission masks.

Run with the repository Python environment. Pixels and NA calibration are
unchanged; this only draws the supplied TIFFs. Copy the resulting PNG into the
Signal Processing Guide Source folder when intentionally refreshing the figure.
No inline TeX is generated and the edited guide is never overwritten.
"""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def load_binary(path):
    data = np.asarray(Image.open(path).convert("L"))
    assert set(np.unique(data)) <= {0, 255}, path
    return data == 255


def main():
    prepared85 = load_binary(HERE / "r85_pupil_transmission.tif")[110:891, 110:891]
    prepared87 = load_binary(HERE / "r87_pupil_transmission.tif")[110:891, 110:891]
    panels = [
        (prepared85, "A  R85 transmission mask", "", True),
        (prepared87, "B  R87 transmission mask", "", True),
    ]
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.2))
    fig.subplots_adjust(left=.10, right=.98, bottom=.20, top=.88, wspace=.28)
    extent = (-390.5*1.3/350, 390.5*1.3/350, -390.5*1.3/350, 390.5*1.3/350)
    for ax, (data, title, subtitle, calibrated) in zip(axes.flat, panels):
        ax.imshow(data, cmap="gray", vmin=0, vmax=1, interpolation="nearest",
                  extent=extent if calibrated else None)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
        if calibrated:
            ax.set(xlabel="BFP x (NA units)", ylabel="BFP y (NA units)",
                   xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        else:
            ax.set(xticks=[], yticks=[])
            ax.set_xlabel(subtitle, labelpad=8)
        for spine in ax.spines.values():
            spine.set_linewidth(.6)
    fig.text(.54, .025, "Same NA scale; white = transmitted; outer NA = 1.30",
             ha="center", fontsize=9)
    target = HERE / "bfp_sources_and_masks.png"
    fig.savefig(target, dpi=300, facecolor="white")
    plt.close(fig)

    print(json.dumps({"figure": str(target)}))


if __name__ == "__main__":
    main()
