"""Publication laminar-boundary analysis for Figure 2.

The script consumes the clustering sweep written by ``run_clustering.py``.
Boundary calls are calculated independently for the full-depth, PC1--5 and
signed rank-5 NMF representations, for K=2--10.  The animal is the bootstrap
unit; cluster assignments are held fixed during the 5,000 resamples.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis_common import CLUSTERING, FIG2, load_index, save_npz_json
from run_clustering import (
    BOOTSTRAP_DRAWS, DEPTH_OFFSET_UM, EVIDENCE_SIGMA_ROWS, K_VALUES,
    MIN_BOUNDARY_SEPARATION_ROWS, MOTIF_STRENGTH_RATIO,
    PROBABILITY_SIGMA_ROWS, ROW_SPACING_UM, STABILITY_WINDOW_ROWS,
    boundary_bootstrap,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clustering", type=Path, default=CLUSTERING)
    parser.add_argument("--profiles", type=Path,
                        default=FIG2 / "Fig2_clustering_profiles.npy")
    parser.add_argument("--index", type=Path,
                        default=FIG2 / "Fig2_clustering_index.npz")
    parser.add_argument("--output", type=Path,
                        default=FIG2 / "boundary_detection.npz")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DRAWS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profiles = np.asarray(np.load(args.profiles, mmap_mode="r"), np.float32)
    index = load_index(args.index)
    session = np.asarray(index["snapshot_session_index"], int)
    animals = np.asarray(index["animal_ids"]).astype(str)[session]
    representations = ("full_100d", "pc1_5", "signed_nmf_rank5")
    arrays: dict[str, np.ndarray] = {
        "k_values": K_VALUES,
        "boundary_depth_um": DEPTH_OFFSET_UM + (np.arange(99) + 1) * ROW_SPACING_UM,
    }
    with np.load(args.clustering, allow_pickle=False) as saved:
        available_k = np.asarray(saved["k_values"], int)
        if not np.array_equal(available_k, K_VALUES):
            raise ValueError("The clustering file must contain the publication K=2--10 sweep")
        for representation in representations:
            prefix = f"actual_{representation}"
            sweep = {
                "labels_by_k": np.asarray(saved[f"{prefix}_labels_by_k"], np.int16)
            }
            probability, calls, consensus, stability = boundary_bootstrap(
                profiles, animals, sweep, K_VALUES, args.bootstrap
            )
            arrays[f"{representation}_probability_by_k"] = probability
            arrays[f"{representation}_bootstrap_rows"] = calls
            arrays[f"{representation}_consensus_rows"] = consensus
            arrays[f"{representation}_stability"] = stability
    # Equal-weight summaries across the three representations.
    arrays["mean_probability_by_k"] = np.mean(
        [arrays[f"{name}_probability_by_k"] for name in representations], axis=0
    )
    arrays["mean_probability_k2to10"] = np.mean(arrays["mean_probability_by_k"], axis=0)
    save_npz_json(args.output, arrays, {
        "representations": list(representations),
        "k_values": K_VALUES.tolist(),
        "bootstrap_unit": "animal",
        "bootstrap_draws": args.bootstrap,
        "cluster_assignments_refitted": False,
        "motif_strength_threshold_fraction": MOTIF_STRENGTH_RATIO,
        "motif_strength": "geometric mean of profile RMS and depthwise SD",
        "adjacent_difference": "RMS Euclidean difference over retained motifs",
        "adjacent_similarity": "cosine similarity over retained motifs",
        "combined_evidence": "z(difference) + z(-similarity)",
        "evidence_gaussian_sigma_rows": EVIDENCE_SIGMA_ROWS,
        "probability_gaussian_sigma_rows": PROBABILITY_SIGMA_ROWS,
        "minimum_peak_separation_rows": MIN_BOUNDARY_SEPARATION_ROWS,
        "stability_window_rows": STABILITY_WINDOW_ROWS,
        "row_spacing_um": ROW_SPACING_UM,
        "depth_offset_um": DEPTH_OFFSET_UM,
        "post_average_row_zscore": False,
    })
    print(args.output)


if __name__ == "__main__":
    main()
