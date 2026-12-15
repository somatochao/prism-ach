from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, PCA
from sklearn.metrics import silhouette_score

DATA = Path(r"A:\Data\Figure 2")
DEFAULT_PROFILES = DATA / "Fig2_clustering_profiles.npy"
DEFAULT_INDEX = DATA / "Fig2_clustering_index.npz"
DEFAULT_OUTPUT = DATA / "Fig2_clustering_recomputed.npz"

K_VALUES = np.arange(2, 11, dtype=np.int16)
PCA_COMPONENTS_FIT, PCA_COMPONENTS_CLUSTER = 20, 5
NMF_RANK, NMF_MAX_ITER, NMF_TOL = 5, 1000, 1e-4
KMEANS_N_INIT = 50
SILHOUETTE_SAMPLE_SIZE, SILHOUETTE_REPEATS = 5000, 10
BOOTSTRAP_DRAWS, SEED = 5000, 0
ROW_SPACING_UM, DEPTH_OFFSET_UM = 6.0, 90.0
MOTIF_STRENGTH_RATIO = 0.35
EVIDENCE_SIGMA_ROWS, PROBABILITY_SIGMA_ROWS = 1.25, 1.5
N_BOUNDARIES, MIN_BOUNDARY_SEPARATION_ROWS, STABILITY_WINDOW_ROWS = 2, 8, 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-nmf-rank-curve", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def load_inputs(profiles_path: Path, index_path: Path):
    profiles = np.load(profiles_path, mmap_mode="r")
    with np.load(index_path, allow_pickle=True) as saved:
        index = {key: np.asarray(saved[key]) for key in saved.files}
    if profiles.ndim != 2 or profiles.shape[1] != 100 or not np.all(np.isfinite(profiles)):
        raise ValueError(f"Expected a finite (snapshots, 100) matrix, got {profiles.shape}")
    sessions = np.asarray(index["snapshot_session_index"], int)
    if sessions.size != profiles.shape[0]:
        raise ValueError("Profile and snapshot-index lengths differ")
    index["snapshot_animal_ids"] = np.asarray(index["animal_ids"]).astype(str)[sessions]
    return profiles, index


def balanced_smoke_subset(animals: np.ndarray, per_animal: int = 100) -> np.ndarray:
    rng = np.random.default_rng(123)
    return np.concatenate([rng.choice(np.flatnonzero(animals == a), per_animal, False)
                           for a in np.unique(animals)])


def animal_balanced_subsets(animals, sample_size, repeats, seed):
    unique = np.unique(animals)
    base, remainder = divmod(int(sample_size), unique.size)
    available = {a: np.flatnonzero(animals == a) for a in unique}
    if min(v.size for v in available.values()) < base + int(remainder > 0):
        raise ValueError("An animal has too few profiles for balanced sampling")
    subsets = np.empty((repeats, sample_size), np.int64)
    counts = np.zeros((repeats, unique.size), np.int32)
    for repeat in range(repeats):
        rng = np.random.default_rng(seed + 100_003 + repeat * 10_007)
        extra = set(rng.permutation(unique)[:remainder].tolist())
        parts = []
        for ai, animal in enumerate(unique):
            count = base + int(animal in extra)
            counts[repeat, ai] = count
            parts.append(rng.choice(available[animal], count, False))
        combined = np.concatenate(parts)
        rng.shuffle(combined)
        subsets[repeat] = combined
    return subsets, unique, counts


def fit_signed_nmf(values: np.ndarray, rank: int, seed: int):
    matrix = np.asarray(values, np.float32)
    split = np.concatenate([np.clip(matrix, 0, None), np.clip(-matrix, 0, None)], axis=1)
    model = NMF(n_components=rank, init="nndsvda", solver="cd", random_state=seed,
                max_iter=NMF_MAX_ITER, tol=NMF_TOL)
    weights = model.fit_transform(split).astype(np.float32)
    split_components = model.components_.astype(np.float32)
    n_rows = matrix.shape[1]
    components = split_components[:, :n_rows] - split_components[:, n_rows:]
    scale = np.max(np.abs(components), axis=1, keepdims=True)
    scale[scale < 1e-8] = 1.0
    components /= scale
    weights *= scale[:, 0][None, :]
    return weights, components.astype(np.float32), int(model.n_iter_)


def reconstruction_r2(matrix, weights, components):
    prediction = weights @ components
    mean = np.mean(matrix, axis=0, dtype=np.float64)
    residual = np.sum((np.asarray(matrix) - prediction) ** 2, dtype=np.float64)
    total = np.sum((np.asarray(matrix) - mean) ** 2, dtype=np.float64)
    return 1.0 - float(residual / total)


def nmf_rank_curve(matrix, maximum_rank=20):
    result = np.full(maximum_rank, np.nan)
    for rank in range(1, maximum_rank + 1):
        weights, components, _ = fit_signed_nmf(matrix, rank, SEED)
        result[rank - 1] = reconstruction_r2(matrix, weights, components)
        print(f"NMF rank {rank}/{maximum_rank}: R2={result[rank-1]:.4f}", flush=True)
    return result


def temporal_row_shuffle(matrix, per_session_counts):
    shuffled = np.empty(matrix.shape, np.float32)
    offset = 0
    for session_number, count in enumerate(np.asarray(per_session_counts, int)):
        for row in range(matrix.shape[1]):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, session_number, row]))
            order = offset + rng.permutation(int(count))
            shuffled[offset:offset+count, row] = matrix[order, row]
        offset += int(count)
    if offset != matrix.shape[0]:
        raise ValueError("Session counts do not span the matrix")
    return shuffled


def build_representations(matrix):
    pca = PCA(n_components=PCA_COMPONENTS_FIT, svd_solver="full", random_state=SEED)
    scores = pca.fit_transform(matrix).astype(np.float32)
    weights, components, iterations = fit_signed_nmf(matrix, NMF_RANK, SEED)
    representations = {
        "full_100d": np.asarray(matrix, np.float32),
        "pc1_5": scores[:, :PCA_COMPONENTS_CLUSTER],
        "signed_nmf_rank5": weights,
    }
    model = {
        "pca_mean": pca.mean_.astype(np.float32),
        "pca_components": pca.components_.astype(np.float32),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float32),
        "nmf_signed_components": components,
        "nmf_iterations": np.asarray(iterations, np.int32),
        "nmf_rank5_reconstruction_r2": np.asarray(reconstruction_r2(matrix, weights, components)),
    }
    return representations, model


def cluster_sweep(features, display_profiles, subsets, k_values):
    n = features.shape[0]
    labels_by_k = np.full((n, k_values.size), -1, np.int16)
    display_labels = np.full_like(labels_by_k, -1)
    silhouettes = np.full((subsets.shape[0], k_values.size), np.nan)
    inertia = np.full(k_values.size, np.nan)
    result = {}
    for column, k_value in enumerate(k_values):
        k = int(k_value)
        model = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, algorithm="lloyd",
                       random_state=SEED + k * 1009).fit(features)
        labels = model.labels_.astype(np.int16)
        labels_by_k[:, column] = labels
        inertia[column] = model.inertia_
        counts = np.bincount(labels, minlength=k).astype(np.int32)
        order = np.argsort(-counts).astype(np.int16)
        raw_to_display = np.empty(k, np.int16)
        raw_to_display[order] = np.arange(k, dtype=np.int16)
        display_labels[:, column] = raw_to_display[labels]
        profiles = np.vstack([np.mean(display_profiles[labels == c], axis=0)
                              for c in range(k)]).astype(np.float32)
        result[f"cluster_profiles_k{k}"] = profiles[order]
        result[f"cluster_counts_k{k}"] = counts[order]
        result[f"cluster_centers_k{k}"] = model.cluster_centers_[order].astype(np.float32)
        for repeat, subset in enumerate(subsets):
            silhouettes[repeat, column] = silhouette_score(features[subset], labels[subset])
        print(f"K={k}: silhouette={silhouettes[:,column].mean():.4f}", flush=True)
    result.update(labels_by_k=labels_by_k, display_labels_by_k=display_labels,
                  inertia=inertia, silhouette_scores=silhouettes)
    return result


def motif_keep(profiles):
    rms = np.sqrt(np.mean(profiles**2, axis=1))
    depth_sd = np.std(profiles, axis=1)
    strength = np.sqrt(np.maximum(rms, 0) * np.maximum(depth_sd, 0))
    keep = strength >= MOTIF_STRENGTH_RATIO * np.max(strength)
    if np.count_nonzero(keep) < 2:
        keep[:] = True
    return keep


def boundary_evidence(profiles, keep):
    # Publication setting: no second z score after cluster/animal averaging.
    vectors = np.asarray(profiles[keep], float).T
    a, b = vectors[:-1], vectors[1:]
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    similarity = np.divide(np.sum(a*b, axis=1), denominator,
                           out=np.full(a.shape[0], np.nan), where=denominator > 1e-8)
    difference = np.linalg.norm(b-a, axis=1) / np.sqrt(max(1, vectors.shape[1]))
    sim_term = (-similarity-np.nanmean(-similarity))/max(np.nanstd(similarity), 1e-8)
    diff_term = (difference-np.nanmean(difference))/max(np.nanstd(difference), 1e-8)
    return gaussian_filter1d(sim_term+diff_term, EVIDENCE_SIGMA_ROWS, mode="nearest")


def top_boundaries(evidence):
    peaks, _ = find_peaks(evidence, distance=MIN_BOUNDARY_SEPARATION_ROWS)
    order = peaks[np.argsort(evidence[peaks])[::-1]] if peaks.size else np.argsort(evidence)[::-1]
    chosen = []
    for row in order:
        if all(abs(int(row)-old) >= MIN_BOUNDARY_SEPARATION_ROWS for old in chosen):
            chosen.append(int(row))
        if len(chosen) == N_BOUNDARIES:
            break
    return np.asarray(sorted(chosen), np.int16)


def animal_cluster_means(profiles, labels, animal_index, n_animals, k):
    result = np.full((n_animals, k, profiles.shape[1]), np.nan, np.float32)
    for animal in range(n_animals):
        for cluster in range(k):
            use = (animal_index == animal) & (labels == cluster)
            if np.any(use):
                result[animal, cluster] = np.mean(profiles[use], axis=0)
    return result


def boundary_bootstrap(profiles, animals, sweep, k_values, n_bootstrap):
    unique = np.unique(animals)
    lookup = {animal: index for index, animal in enumerate(unique)}
    animal_index = np.asarray([lookup[value] for value in animals])
    draws = np.random.default_rng(SEED).integers(
        0, unique.size, size=(n_bootstrap, unique.size), dtype=np.int16
    )
    calls = np.full((k_values.size, n_bootstrap, N_BOUNDARIES), -1, np.int16)
    probability = np.zeros((k_values.size, profiles.shape[1]-1), np.float32)
    consensus = np.full((k_values.size, N_BOUNDARIES), -1, np.int16)
    stability = np.full((k_values.size, N_BOUNDARIES), np.nan, np.float32)
    for column, k_value in enumerate(k_values):
        k = int(k_value)
        labels = sweep["labels_by_k"][:, column]
        means = animal_cluster_means(profiles, labels, animal_index, unique.size, k)
        keep = motif_keep(np.nanmean(means, axis=0))
        for bootstrap, draw in enumerate(draws):
            selected = top_boundaries(boundary_evidence(np.nanmean(means[draw], axis=0), keep))
            calls[column, bootstrap, :selected.size] = selected
        counts = np.zeros(profiles.shape[1]-1)
        valid = calls[column][calls[column] >= 0]
        np.add.at(counts, valid, 1)
        probability[column] = gaussian_filter1d(
            counts/n_bootstrap, PROBABILITY_SIGMA_ROWS, mode="nearest"
        )
        selected = top_boundaries(probability[column])
        consensus[column, :selected.size] = selected
        for index, row in enumerate(selected):
            stability[column, index] = np.mean(
                np.any(np.abs(calls[column]-int(row)) <= STABILITY_WINDOW_ROWS, axis=1)
            )
        print(f"boundary K={k}: rows={selected.tolist()}", flush=True)
    return probability, calls, consensus, stability


def prefixed(destination, prefix, values):
    for key, value in values.items():
        destination[f"{prefix}_{key}"] = np.asarray(value)


def main():
    args = parse_args()
    started = time.perf_counter()
    profiles_mmap, index = load_inputs(args.profiles, args.index)
    profiles = np.asarray(profiles_mmap, np.float32)
    animals = np.asarray(index["snapshot_animal_ids"]).astype(str)
    session_index = np.asarray(index["snapshot_session_index"], int)
    per_session = np.asarray(index["per_session_n_snapshots"], int)
    k_values = K_VALUES.copy()
    sample_size, repeats, n_bootstrap = SILHOUETTE_SAMPLE_SIZE, SILHOUETTE_REPEATS, BOOTSTRAP_DRAWS
    if args.smoke_test:
        # Preserve the original session-contiguous ordering required by the
        # within-session temporal shuffle.
        selected = np.sort(balanced_smoke_subset(animals))
        profiles, animals = profiles[selected], animals[selected]
        old_sessions = session_index[selected]
        present = np.unique(old_sessions)
        mapping = {old: new for new, old in enumerate(present)}
        session_index = np.asarray([mapping[value] for value in old_sessions])
        per_session = np.bincount(session_index, minlength=present.size)
        k_values, sample_size, repeats, n_bootstrap = np.arange(2, 4, dtype=np.int16), 450, 2, 10
        args.skip_nmf_rank_curve = True
    subsets, subset_animals, subset_counts = animal_balanced_subsets(
        animals, sample_size, repeats, SEED
    )
    actual, actual_models = build_representations(profiles)
    shuffled_profiles = temporal_row_shuffle(profiles, per_session)
    null, null_models = build_representations(shuffled_profiles)
    output = {
        "k_values": k_values, "snapshot_session_index": session_index.astype(np.int16),
        "snapshot_animal_ids": animals, "silhouette_subset_indices": subsets,
        "silhouette_animals": subset_animals, "silhouette_counts_by_animal": subset_counts,
    }
    prefixed(output, "actual", actual_models)
    prefixed(output, "temporal_null", null_models)
    for name, features in actual.items():
        print(f"actual: {name}", flush=True)
        sweep = cluster_sweep(features, profiles, subsets, k_values)
        prefixed(output, f"actual_{name}", sweep)
        probability, calls, consensus, stability = boundary_bootstrap(
            profiles, animals, sweep, k_values, n_bootstrap
        )
        output[f"actual_{name}_boundary_probability_by_k"] = probability
        output[f"actual_{name}_bootstrap_boundary_rows"] = calls
        output[f"actual_{name}_consensus_boundary_rows"] = consensus
        output[f"actual_{name}_consensus_stability"] = stability
    for name, features in null.items():
        print(f"temporal null: {name}", flush=True)
        prefixed(output, f"temporal_null_{name}",
                 cluster_sweep(features, shuffled_profiles, subsets, k_values))
    if not args.skip_nmf_rank_curve:
        output["nmf_rank1to20_reconstruction_r2"] = nmf_rank_curve(profiles)
    output["boundary_depth_um"] = DEPTH_OFFSET_UM + (np.arange(99)+1)*ROW_SPACING_UM
    output["elapsed_seconds"] = np.asarray(time.perf_counter()-started)
    output["smoke_test"] = np.asarray(args.smoke_test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    metadata = {
        "input_profiles": str(args.profiles), "input_index": str(args.index),
        "profile_definition": "previous-five-row-extrapolated double-z-scored 100-row profiles",
        "representations": ["full_100d", "pc1_5", "signed_nmf_rank5"],
        "k_values": k_values.tolist(),
        "pca": {"fit_components": 20, "cluster_components": 5, "svd_solver": "full", "whiten": False},
        "nmf": {"rank": 5, "signed_split": True, "init": "nndsvda", "solver": "cd", "max_iter": 1000, "tol": 0.0001},
        "kmeans": {"algorithm": "Lloyd", "n_init": 50, "seed_formula": "K*1009"},
        "silhouette": {"animal_balanced_sample_size": sample_size, "repeats": repeats, "without_replacement": True},
        "temporal_null": "each depth row independently permuted within session; all representations and K-means refitted",
        "boundary": {"bootstrap_unit": "animal", "draws": n_bootstrap, "assignments_refitted": False,
                     "motif_strength_ratio": 0.35, "post_average_profile_zscore": False,
                     "evidence_sigma_rows": 1.25, "probability_sigma_rows": 1.5,
                     "minimum_separation_rows": 8, "stability_window_rows": 3},
        "smoke_test": bool(args.smoke_test),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()

