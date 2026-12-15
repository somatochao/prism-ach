from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import numpy as np

from common import configure_matplotlib, load_config, load_facemap, save_json, sessions_for_animals


N_PCS = 500
N_MAP_PCS = 3
MAP_CMAP = "coolwarm"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out-stem", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def variance_ratio(proc: dict) -> np.ndarray:
    singular_values = np.asarray(proc["motSv"], dtype=np.float64).ravel()[:N_PCS]
    variance = singular_values**2
    if variance.size != N_PCS or not np.all(np.isfinite(variance)) or variance.sum() <= 0:
        raise ValueError("Invalid FaceMap motion singular values")
    return variance / variance.sum()


def motion_maps(proc: dict) -> np.ndarray:
    maps = np.asarray(proc["motMask_reshape"][1], dtype=np.float32)
    if maps.ndim != 3 or maps.shape[2] < N_MAP_PCS:
        raise ValueError(f"Invalid motMask_reshape array: {maps.shape}")
    return maps[:, :, :N_MAP_PCS]


def reconstruct_frame(proc: dict, frame_index: int = 1000) -> tuple[np.ndarray, int]:
    masks = np.asarray(proc["movMask_reshape"][1], dtype=np.float64)
    scores = np.asarray(proc["movSVD"][1], dtype=np.float64)
    n_components = min(N_PCS, masks.shape[2], scores.shape[1])
    frame_index = int(np.clip(frame_index, 0, scores.shape[0] - 1))
    motion_roi = next(
        roi for roi in proc["rois"] if str(roi.get("rtype", "")).strip().lower() == "motion svd"
    )
    bin_size = int(proc["sbin"])
    y0 = int(np.min(motion_roi["yrange"])) // bin_size
    x0 = int(np.min(motion_roi["xrange"])) // bin_size
    average = np.asarray(proc["avgframe_reshape"], dtype=np.float64)
    average_roi = average[y0 : y0 + masks.shape[0], x0 : x0 + masks.shape[1]]
    centered = np.tensordot(
        masks[:, :, :n_components], scores[frame_index, :n_components], axes=([2], [0])
    )
    return (average_roi + centered).astype(np.float32), frame_index


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_root = config["data_root"]
    animals = list(config["grab_animals"])
    sessions_by_animal = sessions_for_animals(data_root, animals)
    ordered_sessions = [sessions_by_animal[animal] for animal in animals]
    if any(len(sessions) != 3 for sessions in ordered_sessions):
        raise ValueError("Supplementary Figure 1 expects three released sessions per GRAB animal")

    maps, session_variance = {}, {}
    for sessions in ordered_sessions:
        for session in sessions:
            proc = load_facemap(data_root, session)
            maps[session] = motion_maps(proc)
            session_variance[session] = variance_ratio(proc)

    animal_variance = np.stack([
        np.mean(np.stack([session_variance[session] for session in sessions]), axis=0)
        for sessions in ordered_sessions
    ])
    animal_cumulative = np.cumsum(animal_variance, axis=1)
    mean = animal_cumulative.mean(axis=0)
    sem = animal_cumulative.std(axis=0, ddof=1) / np.sqrt(len(animals))
    pc1_percent = 100 * animal_variance[:, 0]

    finite_maps = np.concatenate([np.abs(value[np.isfinite(value)]) for value in maps.values()])
    loading_limit = float(np.percentile(finite_maps, 99.5))
    example_session = config["grab_example"]["session"]
    example_frame, example_index = reconstruct_frame(load_facemap(data_root, example_session))
    example_limits = np.percentile(example_frame[np.isfinite(example_frame)], [1, 99])

    configure_matplotlib()
    figure = plt.figure(figsize=(6, 6), dpi=args.dpi, facecolor="none")
    outer = figure.add_gridspec(
        2, 1, left=0.105, right=0.97, bottom=0.02, top=0.965,
        height_ratios=[1, 2.35], hspace=0.32,
    )
    upper = outer[0].subgridspec(1, 2, width_ratios=[1, 1.22], wspace=0.34)
    roi_axis = figure.add_subplot(upper[0, 0])
    roi_axis.imshow(example_frame, cmap="gray", vmin=example_limits[0], vmax=example_limits[1],
                    interpolation="nearest", aspect="equal", rasterized=True)
    roi_axis.set_title("Example facial ROI", pad=3)
    roi_axis.set_xticks([]); roi_axis.set_yticks([])

    variance_axis = figure.add_subplot(upper[0, 1])
    pcs = np.arange(1, N_PCS + 1)
    for curve in animal_cumulative:
        variance_axis.plot(pcs, 100 * curve, color="0.62", alpha=0.5, lw=0.75)
    variance_axis.fill_between(pcs, 100 * (mean - sem), 100 * (mean + sem),
                               color="black", alpha=0.16, linewidth=0)
    variance_axis.plot(pcs, 100 * mean, color="black", lw=1.1)
    variance_axis.set(xlim=(1, 500), ylim=(0, 100), xlabel="Number of Facemap PCs",
                      ylabel="Cumulative variance (%)")
    variance_axis.set_xticks([1, 100, 200, 300, 400, 500])
    variance_axis.set_yticks([0, 25, 50, 75, 100])
    variance_axis.spines[["top", "right"]].set_visible(False)

    lower = outer[1].subgridspec(9, 3, hspace=0.045, wspace=0.13)
    lower_axes = []
    for animal_index, sessions in enumerate(ordered_sessions):
        animal_axes = []
        for session_index, session in enumerate(sessions):
            cell = lower[animal_index, session_index].subgridspec(1, 3, wspace=0.018)
            pc_axes = []
            for pc_index in range(N_MAP_PCS):
                axis = figure.add_subplot(cell[0, pc_index])
                axis.imshow(maps[session][:, :, pc_index], cmap=MAP_CMAP,
                            vmin=-loading_limit, vmax=loading_limit,
                            interpolation="nearest", aspect="equal", rasterized=True)
                axis.set_xticks([]); axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_linewidth(0.22); spine.set_color("0.38")
                if animal_index == 0:
                    axis.set_title(f"PC{pc_index + 1}", fontsize=5, pad=1)
                pc_axes.append(axis)
            animal_axes.append(pc_axes)
        lower_axes.append(animal_axes)

    figure.canvas.draw()
    for session_index in range(3):
        first = lower_axes[0][session_index][0].get_position()
        last = lower_axes[0][session_index][-1].get_position()
        figure.text((first.x0 + last.x1) / 2, first.y1 + 0.026,
                    f"Session {session_index + 1}", ha="center", va="bottom", fontsize=6)
    row_label_x = lower_axes[0][0][0].get_position().x0 - 0.048
    for index in range(9):
        position = lower_axes[index][0][0].get_position()
        figure.text(row_label_x, (position.y0 + position.y1) / 2, f"M{index + 1:02d}",
                    ha="left", va="center", fontsize=5)

    first = lower_axes[0][0][0].get_position()
    colorbar_axis = figure.add_axes([0.03, first.y1 + 0.032, 0.092, 0.014])
    colorbar = figure.colorbar(
        ScalarMappable(norm=Normalize(-loading_limit, loading_limit), cmap=MAP_CMAP),
        cax=colorbar_axis, ticks=[-loading_limit, 0, loading_limit], orientation="horizontal",
    )
    colorbar_axis.set_title("Loading", fontsize=5, pad=2)
    colorbar_axis.tick_params(labelsize=5, pad=1, length=2)
    colorbar_axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "0" if np.isclose(value, 0) else f"{value:.3f}")
    )

    stem = args.out_stem or (config["output_root"] / "SupFig1_scripted")
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=args.dpi, transparent=True)
    figure.savefig(stem.with_suffix(".svg"), dpi=args.dpi, transparent=True)
    plt.close(figure)
    np.savez_compressed(
        stem.with_name(stem.name + "_data.npz"),
        session_ids=np.asarray(sum(ordered_sessions, [])),
        animal_ids=np.repeat(np.asarray(animals), 3),
        animal_cumulative_variance_fraction=animal_cumulative.astype(np.float32),
        cumulative_mean_fraction=mean.astype(np.float32),
        cumulative_sem_fraction=sem.astype(np.float32),
        pc1_animal_variance_percent=pc1_percent.astype(np.float32),
        example_frame=example_frame,
        loading_limit=np.float32(loading_limit),
    )
    save_json(stem.with_name(stem.name + "_metadata.json"), {
        "source_root": str(data_root),
        "session_order": ordered_sessions,
        "animal_display_mapping": {f"M{i + 1:02d}": animal for i, animal in enumerate(animals)},
        "example_session": example_session,
        "example_frame_index": example_index,
        "pc1_mean_percent": float(pc1_percent.mean()),
        "pc1_sem_percent": float(pc1_percent.std(ddof=1) / np.sqrt(len(pc1_percent))),
        "editable_svg_text": True,
    })


if __name__ == "__main__":
    main()
