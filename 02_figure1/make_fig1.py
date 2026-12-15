from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

from common import (
    animal_curves,
    animal_pca,
    clean_axis,
    configure_matplotlib,
    group_mean_sem,
    lagged_pearson,
    load_config,
    load_depth_profiles,
    load_facemap,
    load_mean_depth_signal,
    save_json,
    sessions_for_animals,
)


BLUE = "#377eb8"
PINK = "#d95f8d"
GRAY = "#7f7f7f"
TEAL = "#00aebf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def collect_xcorr(data_root: Path, sessions_by_animal: dict[str, list[str]], fs: float):
    max_lag = int(round(10 * fs))
    motion, motion_animals, pupil, pupil_animals = [], [], [], []
    lags = None
    for animal, sessions in sessions_by_animal.items():
        for session in sessions:
            ach = load_mean_depth_signal(data_root, session)
            proc = load_facemap(data_root, session)
            session_lags, motion_r = lagged_pearson(ach, proc["motSVD"][1][:, 0], max_lag)
            if lags is None:
                lags = session_lags
            motion.append(motion_r); motion_animals.append(animal)
            entries = proc.get("pupil", [])
            if entries and "area" in entries[0]:
                _, pupil_r = lagged_pearson(ach, entries[0]["area"], max_lag)
                pupil.append(pupil_r); pupil_animals.append(animal)
    motion_ids, motion_curves = animal_curves(motion, motion_animals)
    pupil_ids, pupil_curves = animal_curves(pupil, pupil_animals)
    return {
        "lags_frames": lags,
        "motion_animal_ids": motion_ids,
        "motion_animal_r": motion_curves,
        "pupil_animal_ids": pupil_ids,
        "pupil_animal_r": pupil_curves,
    }


def draw_xcorr(axis, lags_s, grab, mutant, behavior: str, color: str, title: str):
    grab_mean, grab_low, grab_high = group_mean_sem(grab[f"{behavior}_animal_r"])
    mutant_mean, mutant_low, mutant_high = group_mean_sem(mutant[f"{behavior}_animal_r"])
    axis.fill_between(lags_s, grab_low, grab_high, color=color, alpha=0.16, linewidth=0)
    axis.plot(lags_s, grab_mean, color=color, lw=1.1, label="GRAB")
    axis.fill_between(lags_s, mutant_low, mutant_high, color=GRAY, alpha=0.12, linewidth=0)
    axis.plot(lags_s, mutant_mean, color=GRAY, lw=0.9, ls="--", label="Mutant")
    axis.axhline(0, color="0.6", lw=0.5, ls=":")
    axis.axvline(0, color="0.5", lw=0.6, ls=":")
    axis.set(xlim=(-10, 10), xticks=[-10, 0, 10], title=title)
    clean_axis(axis)


def plot_analysis(out_dir: Path, pca: dict, grab: dict, mutant: dict, fs: float, dpi: int):
    configure_matplotlib()
    figure = plt.figure(figsize=(2, 2.25), dpi=dpi)
    grid = figure.add_gridspec(2, 2, left=0.18, right=0.97, bottom=0.12, top=0.96,
                              height_ratios=[1, 1.2], hspace=0.52, wspace=0.38)
    motion_axis = figure.add_subplot(grid[0, 0])
    pupil_axis = figure.add_subplot(grid[0, 1], sharey=motion_axis)
    lags_s = grab["lags_frames"] / fs
    draw_xcorr(motion_axis, lags_s, grab, mutant, "motion", "#222222", "Facial motion")
    draw_xcorr(pupil_axis, lags_s, grab, mutant, "pupil", PINK, "Pupil")
    motion_axis.set_ylabel("Cross-correlation")
    pupil_axis.tick_params(labelleft=False)
    motion_axis.legend(frameon=False, fontsize=4, loc="upper left")
    figure.text(0.55, 0.54, "Behavior relative to mean fluorescence (s)", ha="center", fontsize=5)

    pca_axis = figure.add_subplot(grid[1, :])
    ratios = pca["explained_variance_ratio"][:, :10]
    pcs = np.arange(1, 11)
    mean = ratios.mean(axis=0)
    sem = ratios.std(axis=0, ddof=1) / np.sqrt(ratios.shape[0])
    pca_axis.fill_between(pcs, mean - sem, mean + sem, color=BLUE, alpha=0.18, linewidth=0)
    pca_axis.plot(pcs, mean, color=BLUE, lw=1.2)
    pca_axis.set(xlim=(0.5, 10.5), ylim=(0, 0.6), xticks=[1, 5, 10], yticks=[0, 0.3, 0.6],
                 xlabel="Principal component (PC)", ylabel="Explained variance")
    clean_axis(pca_axis)
    inset = inset_axes(pca_axis, width="38%", height="55%", loc="upper right", borderpad=0.35)
    index = int(np.flatnonzero(pca["animals"] == "1402")[0])
    inset.imshow(pca["components"][index, :, :5], cmap="magma", vmin=-0.3, vmax=0.3,
                 aspect="auto", origin="upper", extent=[0.5, 5.5, 690, 90], rasterized=True)
    inset.set(xticks=[1, 3, 5], yticks=[90, 390, 690], xlabel="PC", ylabel="Depth (µm)")
    inset.tick_params(labelsize=4, length=1, pad=0.5)
    inset.set_title("1402", color=BLUE, fontsize=5, pad=1)

    stem = out_dir / "Fig1_released_analysis_panels"
    figure.savefig(stem.with_suffix(".png"), dpi=dpi, transparent=True)
    figure.savefig(stem.with_suffix(".svg"), dpi=dpi, transparent=True)
    plt.close(figure)


def plot_example(out_dir: Path, config: dict, dpi: int):
    data_root, fs = config["data_root"], float(config["sampling_rate_hz"])
    example = config["grab_example"]
    session = example["session"]
    start, stop = map(int, example["frame_interval_half_open"])
    profiles, _ = load_depth_profiles(data_root, session)
    proc = load_facemap(data_root, session)
    stop = min(stop, profiles.shape[0], proc["motSVD"][1].shape[0])
    time = np.arange(stop - start) / fs
    heatmap = profiles[start:stop].T
    ach = np.mean(heatmap, axis=0)
    motion = np.asarray(proc["motSVD"][1][start:stop, 0], dtype=float)
    pupil = np.asarray(proc["pupil"][0]["area"][start:stop], dtype=float)

    configure_matplotlib()
    figure = plt.figure(figsize=(4, 2.25), dpi=dpi)
    grid = figure.add_gridspec(4, 1, left=0.11, right=0.98, bottom=0.12, top=0.96,
                              height_ratios=[1.5, 0.65, 0.65, 0.65], hspace=0.08)
    axes = [figure.add_subplot(grid[index]) for index in range(4)]
    axes[0].imshow(heatmap, cmap="coolwarm", vmin=-0.12, vmax=0.15, aspect="auto",
                   extent=[0, time[-1], 690, 90], interpolation="nearest", rasterized=True)
    axes[0].set_ylabel("Depth")
    axes[1].plot(time, ach, color=BLUE, lw=0.8); axes[1].set_ylabel("Mean ACh", color=BLUE)
    axes[2].plot(time, motion, color="black", lw=0.7); axes[2].set_ylabel("Facial motion")
    axes[3].plot(time, pupil, color=PINK, lw=0.7); axes[3].set_ylabel("Pupil", color=PINK)
    for axis in axes:
        axis.set_xlim(0, time[-1]); axis.set_xticks([]); axis.set_yticks([])
        axis.spines[:].set_visible(False)
    axes[-1].set_xticks([0, 50, 100]); axes[-1].set_xlabel("Time (s)")
    for index, (left, right) in enumerate(example["windows_relative_half_open"], start=1):
        for axis in axes:
            axis.axvspan(left / fs, right / fs, facecolor="none", edgecolor=TEAL, lw=0.7)
        axes[0].text((left + right) / (2 * fs), 84, f"T{index}", color="#007481",
                     ha="center", va="bottom", fontsize=6)
    stem = out_dir / "Fig1_released_example_traces"
    figure.savefig(stem.with_suffix(".png"), dpi=dpi, transparent=True)
    figure.savefig(stem.with_suffix(".svg"), dpi=dpi, transparent=True)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    out_dir = args.out_dir or config["output_root"]
    out_dir.mkdir(parents=True, exist_ok=True)
    grab_sessions = sessions_for_animals(config["data_root"], config["grab_animals"])
    mutant_sessions = sessions_for_animals(config["data_root"], config["mutant_animals"])
    pca = animal_pca(config["data_root"], grab_sessions, n_components=100)
    grab = collect_xcorr(config["data_root"], grab_sessions, config["sampling_rate_hz"])
    mutant = collect_xcorr(config["data_root"], mutant_sessions, config["sampling_rate_hz"])
    plot_analysis(out_dir, pca, grab, mutant, config["sampling_rate_hz"], args.dpi)
    plot_example(out_dir, config, args.dpi)

    np.savez_compressed(
        out_dir / "Fig1_released_analysis_data.npz",
        pca_animals=pca["animals"],
        pca_components=pca["components"],
        pca_explained_variance_ratio=pca["explained_variance_ratio"],
        xcorr_lags_frames=grab["lags_frames"],
        grab_motion_animal_r=grab["motion_animal_r"],
        grab_pupil_animal_r=grab["pupil_animal_r"],
        mutant_motion_animal_r=mutant["motion_animal_r"],
        mutant_pupil_animal_r=mutant["pupil_animal_r"],
    )
    save_json(out_dir / "Fig1_released_analysis_metadata.json", {
        "data_root": str(config["data_root"]),
        "grab_sessions": grab_sessions,
        "mutant_sessions": mutant_sessions,
        "pca": "Animal-specific PCA of framewise rows 15-114 after prior-five-row terminal extrapolation; deterministic randomized PC1-PC5 maps and exact centered-covariance PC1-PC100 spectrum; no row z-score",
        "cross_correlation": "Session correlations Fisher-z averaged within animal; group mean and SEM in Fisher-z space",
        "not_regenerated": "2D prism/example image panels; underlying 2D movies are available from the authors on request",
        "editable_svg_text": True,
    })


if __name__ == "__main__":
    main()
