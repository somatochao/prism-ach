from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from common import COLORS, configure, load, save, style


def norm01(values):
    values = np.asarray(values, float)
    lo, hi = np.nanmin(values), np.nanmax(values)
    return (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)


def main() -> None:
    configure()
    data = load("Fig2_plot_data.npz")
    fig = plt.figure(figsize=(7, 5), dpi=600, facecolor="white")
    outer = fig.add_gridspec(3, 1, height_ratios=(1.05, .9, 1.0),
                             left=.065, right=.96, bottom=.08, top=.94, hspace=.25)
    counts = np.diff(data["sampled_cluster_offsets"])
    top = outer[0].subgridspec(1, 6, width_ratios=[*counts, 55], wspace=.05)
    limits = 2.8
    for motif in range(5):
        ax = fig.add_subplot(top[0, motif])
        start, stop = data["sampled_cluster_offsets"][motif:motif+2]
        im = ax.imshow(data["sampled_profile_features"][start:stop].T,
                       cmap="coolwarm", vmin=-limits, vmax=limits,
                       aspect="auto", interpolation="nearest",
                       extent=(0, stop-start, 690, 90), rasterized=True)
        ax.set_title(f"C{motif+1}\n({100*data['motif_occupancy'][motif]:.1f}%)",
                     color=COLORS[motif], pad=2)
        ax.set_xticks([]); ax.set_yticks([90, 290, 490, 690])
        if motif == 0: ax.set_ylabel("Depth (µm)")
        else: ax.tick_params(left=False, labelleft=False)
        style(ax, True)
    cax = fig.add_subplot(top[0, 5]); cb = fig.colorbar(im, cax=cax, ticks=[-2.8, 0, 2.8])
    cb.ax.set_title("Z", pad=1)

    middle = outer[1].subgridspec(1, 4, width_ratios=(1.15, .95, 1.1, .85), wspace=.5)
    ax = fig.add_subplot(middle[0, 0])
    xy = data["embedding_pc1_pc2"]; labels = data["embedding_kmeans_k5_display_labels"]
    for motif in range(5):
        mask = labels == motif
        ax.scatter(xy[mask, 0], xy[mask, 1], s=2, alpha=.45, color=COLORS[motif], rasterized=True)
    ax.set(xlabel="PC1", ylabel="PC2"); style(ax)

    ax = fig.add_subplot(middle[0, 1])
    tr = data["trajectory_c2_c3"]; depth = data["trajectory_depth_um"]
    ax.plot(tr[:, 0], tr[:, 1], color=".65", lw=.6)
    ax.scatter(tr[:, 0], tr[:, 1], c=depth, cmap="viridis", s=8)
    ax.set(xlabel="C2", ylabel="C3"); style(ax)

    ax = fig.add_subplot(middle[0, 2])
    bd = data["boundary_depth_um"]
    ax.plot(norm01(data["boundary_evidence_difference"]), bd, color="#377eb8", label="Difference")
    ax.plot(norm01(data["boundary_evidence_similarity"]), bd, color="#ff7f00", label="Similarity")
    ax.plot(norm01(data["boundary_evidence_combined"]), bd, color="black", label="Evidence")
    for value in data["boundary_evidence_peak_depth_um"]: ax.axhline(value, color=".55", ls="--", lw=.7)
    ax.set(xlabel="Boundary evidence", ylabel="Depth (µm)", ylim=(690, 90)); style(ax)

    ax = fig.add_subplot(middle[0, 3], sharey=ax)
    ax.plot(data["kmeans_boundary_probability_k2to10_mean_normalized"], bd, color="black")
    for value in data["kmeans_k2to10_mean_peak_depth_um"]: ax.axhline(value, color=".55", ls="--", lw=.7)
    ax.set(xlabel="Norm. boundary probability", ylim=(690, 90));
    ax.tick_params(labelleft=False); style(ax)

    bottom = outer[2].subgridspec(1, 4, width_ratios=(.85, .72, 1.4, 1.0), wspace=.45)
    ax = fig.add_subplot(bottom[0, 0])
    ax.plot(data["kmeans_boundary_probability_k5_normalized"], bd, color="black")
    for value in data["kmeans_k5_peak_depth_um"]: ax.axhline(value, color=".55", ls="--", lw=.7)
    ax.set(xlabel="Norm. boundary probability", ylabel="Depth (µm)", ylim=(690, 90)); style(ax)

    ax = fig.add_subplot(bottom[0, 1], sharey=ax)
    motif = ax.imshow(data["kmeans_k5_mean_motif_profiles"].T, cmap="coolwarm", vmin=-2, vmax=2,
                      aspect="auto", extent=(-.5, 4.5, 690, 90))
    ax.set_xticks(range(5), [f"C{i}" for i in range(1, 6)])
    for tick, color in zip(ax.get_xticklabels(), COLORS): tick.set_color(color)
    ax.tick_params(labelleft=False); style(ax, True)
    fig.colorbar(motif, ax=ax, fraction=.09, pad=.04, ticks=[-2, 0, 2])

    ax = fig.add_subplot(bottom[0, 2], sharey=ax)
    ax.imshow(data["retrobead_rgb_overlay"], aspect="auto", extent=(0, data["retrobead_rgb_overlay"].shape[1], 690, 90), rasterized=True)
    ax.set_xticks([]); ax.tick_params(left=False, labelleft=False)
    for value in data["kmeans_k5_peak_depth_um"]: ax.axhline(value, color=".55", ls="--", lw=.7)
    for spine in ax.spines.values(): spine.set_visible(False)

    ax = fig.add_subplot(bottom[0, 3], sharey=ax)
    profiles = data["retrobead_normalized_animal_profiles"]
    depth = data["retrobead_depth_um"]
    for trace in profiles: ax.plot(trace, depth, color="#d95f5f", alpha=.35, lw=.6)
    mean, sem = data["retrobead_normalized_mean"], data["retrobead_normalized_sem"]
    ax.fill_betweenx(depth, mean-sem, mean+sem, color="#d95f5f", alpha=.18, lw=0)
    ax.plot(mean, depth, color="#d95f5f", lw=1.1)
    ax.set(xlabel="Normalized intensity", ylim=(690, 90)); ax.tick_params(labelleft=False); style(ax)
    save(fig, "Fig2_dff_scripted")
    plt.close(fig)


if __name__ == "__main__": main()

