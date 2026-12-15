from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from common import configure_matplotlib, load_config, load_depth_profiles, load_facemap, save_json


PINK = "#d95f8d"
GRAY = "#7f7f7f"
TEAL = "#00aebf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out-stem", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_root = config["data_root"]
    fs = float(config["sampling_rate_hz"])
    example = config["mutant_example"]
    session = example["session"]
    start, stop = map(int, example["frame_interval_half_open"])
    windows = [tuple(map(int, window)) for window in example["windows_relative_half_open"]]

    profiles, _ = load_depth_profiles(data_root, session)
    proc = load_facemap(data_root, session)
    stop = min(stop, profiles.shape[0], proc["motSVD"][1].shape[0])
    heatmap = profiles[start:stop].T
    mean_ach = heatmap.mean(axis=0)
    pupil = np.asarray(proc["pupil"][0]["area"][start:stop], dtype=float)
    time = np.arange(stop - start) / fs
    pc1 = np.asarray(proc["motSVD"][1][:, 0], dtype=float)
    spatial_pc1 = np.asarray(proc["motMask_reshape"][1][:, :, 0], dtype=float)
    maps = [spatial_pc1 * float(np.nanmean(pc1[start + left : start + right]))
            for left, right in windows]
    map_values = np.concatenate([image[np.isfinite(image)] for image in maps])
    map_limit = float(np.percentile(np.abs(map_values), 99.5))

    configure_matplotlib()
    figure = plt.figure(figsize=(4, 3.0), dpi=args.dpi, facecolor="none")
    outer = figure.add_gridspec(2, 1, left=0.08, right=0.98, bottom=0.08, top=0.96,
                               height_ratios=[1.7, 1], hspace=0.30)
    traces = outer[0].subgridspec(3, 1, height_ratios=[1.5, 0.6, 0.6], hspace=0.06)
    axes = [figure.add_subplot(traces[index]) for index in range(3)]
    image = axes[0].imshow(heatmap, cmap="coolwarm", vmin=-0.12, vmax=0.15,
                           aspect="auto", extent=[0, time[-1], 690, 90],
                           interpolation="nearest", rasterized=True)
    axes[0].set_ylabel("Depth")
    axes[1].plot(time, mean_ach, color=GRAY, lw=0.8); axes[1].set_ylabel("Mean mutant", color=GRAY)
    axes[2].plot(time, pupil, color=PINK, lw=0.8); axes[2].set_ylabel("Pupil", color=PINK)
    for axis in axes:
        axis.set_xlim(0, time[-1]); axis.set_yticks([]); axis.set_xticks([])
        axis.spines[:].set_visible(False)
    axes[-1].set_xticks([0, 50, 100]); axes[-1].set_xlabel("Time (s)")
    for index, (left, right) in enumerate(windows, start=1):
        for axis in axes:
            axis.axvspan(left / fs, right / fs, facecolor="none", edgecolor=TEAL, lw=0.7)
        axes[0].text((left + right) / (2 * fs), 84, f"T{index}", color="#007481",
                     ha="center", va="bottom", fontsize=6)
    colorbar = figure.colorbar(image, ax=axes[0], orientation="horizontal", fraction=0.06,
                               pad=0.02, aspect=18)
    colorbar.set_label("ΔF/F", fontsize=5); colorbar.ax.tick_params(labelsize=4)

    map_grid = outer[1].subgridspec(1, 4, wspace=0.08)
    for index, map_data in enumerate(maps):
        axis = figure.add_subplot(map_grid[0, index])
        axis.imshow(map_data, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-map_limit, vcenter=0,
                    vmax=map_limit), interpolation="nearest", rasterized=True)
        axis.set_title(f"T{index + 1}", color="#007481", pad=1)
        axis.set_axis_off()
    figure.text(0.08, 0.37, "FaceMap PC1 activity maps", fontsize=5, va="bottom")

    stem = args.out_stem or (config["output_root"] / "SupFig2_released_panels")
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=args.dpi, transparent=True)
    figure.savefig(stem.with_suffix(".svg"), dpi=args.dpi, transparent=True)
    plt.close(figure)
    np.savez_compressed(stem.with_name(stem.name + "_data.npz"),
                        session_id=session, heatmap=heatmap.astype(np.float32),
                        mean_ach=mean_ach.astype(np.float32), pupil=pupil.astype(np.float32),
                        facemap_pc1_activity_maps=np.stack(maps).astype(np.float32))
    save_json(stem.with_name(stem.name + "_metadata.json"), {
        "source_root": str(data_root),
        "session": session,
        "not_regenerated": "T1-T4 2D prism-average images; image-domain movies available on request",
        "editable_svg_text": True,
    })


if __name__ == "__main__":
    main()
