from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import animal_pca, clean_axis, configure_matplotlib, load_config, save_json, sessions_for_animals


BLUE = "#377eb8"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out-stem", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    animals = list(config["grab_animals"])
    sessions = sessions_for_animals(config["data_root"], animals)
    pca = animal_pca(config["data_root"], sessions, n_components=100)
    components = pca["components"][:, :, :5]
    depth = np.arange(15, 115, dtype=float) * float(config["row_spacing_um"])

    pc1 = components[:, :, 0].astype(float)
    pc1_z = (pc1 - pc1.mean(axis=1, keepdims=True)) / pc1.std(axis=1, keepdims=True)
    group_mean = pc1_z.mean(axis=0)
    group_sem = pc1_z.std(axis=0, ddof=1) / np.sqrt(pc1_z.shape[0])
    color_limit = float(np.percentile(np.abs(components[np.isfinite(components)]), 99.5))

    configure_matplotlib()
    figure = plt.figure(figsize=(2.5, 3.5), dpi=args.dpi, facecolor="none")
    outer = figure.add_gridspec(2, 1, left=0.13, right=0.98, bottom=0.12, top=0.98,
                               height_ratios=[2.5, 1], hspace=0.28)
    maps_grid = outer[0].subgridspec(3, 3, hspace=0.12, wspace=0.10)
    for index, animal in enumerate(animals):
        axis = figure.add_subplot(maps_grid[index // 3, index % 3])
        axis.imshow(components[index], cmap="magma", vmin=-color_limit, vmax=color_limit,
                    aspect="auto", origin="upper", extent=[0.5, 5.5, 690, 90], rasterized=True)
        axis.set_title(f"M{index + 1:02d}", color=BLUE, fontsize=5, pad=1)
        axis.set_xticks([1, 3, 5] if index // 3 == 2 else [])
        axis.set_yticks([90, 390, 690] if index % 3 == 0 else [])
        axis.tick_params(labelsize=4, length=1.5, pad=0.5)
    figure.text(0.54, 0.405, "PC", ha="center", fontsize=5)
    figure.text(0.02, 0.72, "Depth (µm)", rotation=90, va="center", fontsize=5)

    summary = figure.add_subplot(outer[1])
    for profile in pc1_z:
        summary.plot(depth, profile, color="0.55", lw=0.45, alpha=0.28)
    summary.fill_between(depth, group_mean - group_sem, group_mean + group_sem,
                         color=BLUE, alpha=0.18, linewidth=0)
    summary.plot(depth, group_mean, color=BLUE, lw=1.1)
    summary.axhline(0, color="0.6", lw=0.5, ls=":")
    summary.set(xlim=(90, 690), xticks=[90, 290, 490, 690], xlabel="Depth (µm)",
                ylabel="Z-scored PC1 weight")
    clean_axis(summary)

    stem = args.out_stem or (config["output_root"] / "SupFig3_released_panels")
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=args.dpi, transparent=True)
    figure.savefig(stem.with_suffix(".svg"), dpi=args.dpi, transparent=True)
    plt.close(figure)
    np.savez_compressed(
        stem.with_name(stem.name + "_data.npz"),
        animals=pca["animals"], depth_um=depth.astype(np.float32),
        pc_components_depth_by_pc=components.astype(np.float32),
        explained_variance_ratio=pca["explained_variance_ratio"].astype(np.float32),
        pc1_depth_zscore=pc1_z.astype(np.float32),
        pc1_group_mean=group_mean.astype(np.float32), pc1_group_sem=group_sem.astype(np.float32),
    )
    save_json(stem.with_name(stem.name + "_metadata.json"), {
        "source_root": str(config["data_root"]),
        "animals": animals,
        "session_order": sessions,
        "pca": "Separate deterministic randomized PC1-PC5 PCA for each animal (random_state=0); framewise rows 15-114; no row z-score",
        "missing_rows": "Previous-five-row linear extrapolation for terminal missing rows",
        "not_regenerated": "Right-hand 2D frame-to-depth processing sequence; image-domain data available on request",
        "editable_svg_text": True,
    })


if __name__ == "__main__":
    main()
