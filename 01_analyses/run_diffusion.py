"""Anisotropic PC-space diffusion null and its Figure 3/SupFig6 metrics.

The null is a pooled Gaussian VAR(1) in PC1--5.  It preserves animal means,
session lengths and each session's initial PC position, but contains no motif-
specific transition rule.  Fixed observed K=5 centroids assign simulated
snapshots to motifs.  Reported metrics include PC-space occupancy overlap,
transition probability/enrichment, total-variation distance and enrichment
RMSE for short (1--2 snapshot) and sustained (3--20 snapshot) runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis_common import FIG3, find_runs, load_solution, pca_scores, save_npz_json

SEED = 20261114
PATTERN_SEED = 20261121
REPETITIONS = 1000
RUN_LIMITS = ((1, 2), (3, 20))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIG3 / "diffusion_model.npz")
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    return parser.parse_args()


def fit_var(scores, solution):
    animals = np.unique(solution["animals"])
    means = {animal: scores[solution["animals"] == animal].mean(0) for animal in animals}
    x, y = [], []
    offset = 0
    for session_id, count, animal in zip(solution["session_ids"],
                                          solution["per_session_counts"],
                                          solution["session_animals"]):
        block = scores[offset:offset+count] - means[str(animal)]
        x.append(block[:-1]); y.append(block[1:]); offset += count
    x, y = np.vstack(x), np.vstack(y)
    a = np.linalg.lstsq(x, y, rcond=None)[0].T
    residual = y - x @ a.T
    q = np.cov(residual, rowvar=False)
    return a, q, means


def centroids(scores, labels):
    return np.vstack([scores[labels == motif].mean(0) for motif in range(5)])


def assign(scores, centers):
    return np.argmin(np.sum((scores[:, None] - centers[None])**2, axis=2), axis=1).astype(np.int16)


def simulate(scores, solution, a, q, means, rng):
    out = np.empty_like(scores)
    offset = 0
    for count, animal in zip(solution["per_session_counts"], solution["session_animals"]):
        count = int(count); mean = means[str(animal)]
        out[offset] = scores[offset]
        noise = rng.multivariate_normal(np.zeros(5), q, size=max(0, count-1))
        for t in range(1, count):
            out[offset+t] = mean + a @ (out[offset+t-1] - mean) + noise[t-1]
        offset += count
    return out


def run_category_matrices(labels, solution):
    output = np.zeros((2, len(np.unique(solution["animals"])), 5, 5), float)
    animals = np.unique(solution["animals"]); lookup = {a:i for i,a in enumerate(animals)}
    temp = dict(solution); temp["labels"] = labels
    runs = find_runs(labels, solution["sessions"], solution["animals"])
    for category, (minimum, maximum) in enumerate(RUN_LIMITS):
        for source, target in zip(runs[:-1], runs[1:]):
            if (source.session == target.session and source.animal == target.animal and
                    minimum <= source.length <= maximum and minimum <= target.length <= maximum and
                    source.label != target.label):
                output[category, lookup[source.animal], source.label, target.label] += 1
    denominator = output.sum(-1, keepdims=True)
    probability = np.divide(output, denominator, out=np.full_like(output, np.nan), where=denominator>0)
    # Destination baseline pooled across source motifs, per animal/category.
    baseline = np.nanmean(probability, axis=2, keepdims=True)
    return output, probability, probability-baseline


def transition_distances(observed, null):
    # dimensions: category, animal, source, target
    mask = ~np.eye(5, dtype=bool)
    tv = .5 * np.nanmean(np.nansum(np.where(mask, np.abs(observed-null), 0), axis=-1), axis=-1)
    rmse = np.sqrt(np.nanmean(np.where(mask, (observed-null)**2, np.nan), axis=(-2,-1)))
    return tv, rmse


def occupancy_overlap(observed_scores, observed_labels, simulated_scores, simulated_labels,
                      solution, bins=6):
    animals = np.unique(solution["animals"])
    limits = [(np.percentile(observed_scores[:, pc], .5), np.percentile(observed_scores[:, pc], 99.5))
              for pc in range(5)]
    overlap = np.full((2, len(animals), 5), np.nan)
    observed_runs = find_runs(observed_labels, solution["sessions"], solution["animals"])
    simulated_runs = find_runs(simulated_labels, solution["sessions"], solution["animals"])
    for category, (minimum, maximum) in enumerate(RUN_LIMITS):
        for ai, animal in enumerate(animals):
            for motif in range(5):
                obs_idx = np.concatenate([np.arange(r.start,r.stop) for r in observed_runs
                    if r.animal==animal and r.label==motif and minimum<=r.length<=maximum] or [np.array([],int)])
                sim_idx = np.concatenate([np.arange(r.start,r.stop) for r in simulated_runs
                    if r.animal==animal and r.label==motif and minimum<=r.length<=maximum] or [np.array([],int)])
                if obs_idx.size and sim_idx.size:
                    h1 = np.histogramdd(observed_scores[obs_idx], bins=bins, range=limits)[0]
                    h2 = np.histogramdd(simulated_scores[sim_idx], bins=bins, range=limits)[0]
                    h1 /= h1.sum(); h2 /= h2.sum()
                    overlap[category,ai,motif] = np.sum(np.minimum(h1,h2))
    return overlap


def empirical_p(observed_value, null_values):
    return (np.sum(np.asarray(null_values) >= observed_value) + 1) / (len(null_values) + 1)


def main() -> None:
    args = parse_args()
    solution = load_solution(k=5); scores = pca_scores(solution, 5)
    centers = centroids(scores, solution["labels"])
    a, q, means = fit_var(scores, solution)
    observed_count, observed_probability, observed_enrichment = run_category_matrices(solution["labels"], solution)
    probability_reps = np.full((args.repetitions, *observed_probability.shape), np.nan, np.float32)
    enrichment_reps = np.full_like(probability_reps, np.nan)
    overlap_reps = np.full((args.repetitions, 2, len(np.unique(solution["animals"])), 5), np.nan, np.float32)
    rng = np.random.default_rng(SEED)
    for repetition in range(args.repetitions):
        simulated = simulate(scores, solution, a, q, means, rng)
        labels = assign(simulated, centers)
        _, probability_reps[repetition], enrichment_reps[repetition] = run_category_matrices(labels, solution)
        overlap_reps[repetition] = occupancy_overlap(scores, solution["labels"], simulated, labels, solution)
        if (repetition+1) % 100 == 0: print(f"diffusion {repetition+1}/{args.repetitions}", flush=True)
    null_probability = np.nanmean(probability_reps, axis=0)
    null_enrichment = np.nanmean(enrichment_reps, axis=0)
    animal_tv, animal_rmse = transition_distances(observed_probability, null_probability)
    # Group-null distributions use replicate-average null patterns compared with their grand null.
    null_tv = np.array([transition_distances(rep, null_probability)[0].mean(1) for rep in probability_reps])
    null_rmse = np.array([transition_distances(rep, null_enrichment)[1].mean(1) for rep in enrichment_reps])
    observed_tv = np.nanmean(animal_tv, axis=1); observed_rmse = np.nanmean(animal_rmse, axis=1)
    save_npz_json(args.output, {
        "animal_ids": np.unique(solution["animals"]), "run_limits": RUN_LIMITS,
        "var_transition_matrix": a, "innovation_covariance": q,
        "observed_counts": observed_count, "observed_probability": observed_probability,
        "observed_enrichment": observed_enrichment,
        "diffusion_probability_replicates": probability_reps,
        "diffusion_enrichment_replicates": enrichment_reps,
        "diffusion_probability_mean": null_probability,
        "diffusion_enrichment_mean": null_enrichment,
        "occupancy_overlap_replicates": overlap_reps,
        "occupancy_overlap_mean": np.nanmean(overlap_reps, axis=0),
        "animal_transition_total_variation": animal_tv,
        "animal_enrichment_rmse": animal_rmse,
        "null_group_transition_total_variation": null_tv,
        "null_group_enrichment_rmse": null_rmse,
        "transition_tv_empirical_p": [empirical_p(observed_tv[c], null_tv[:,c]) for c in range(2)],
        "enrichment_rmse_empirical_p": [empirical_p(observed_rmse[c], null_rmse[:,c]) for c in range(2)],
        "centroids_pc1to5": centers,
    }, {
        "model": "animal-centered pooled Gaussian VAR(1) in PC1-5",
        "equation": "x[t+1]-mu_animal = A@(x[t]-mu_animal) + epsilon; epsilon~N(0,Q)",
        "preserved": ["session lengths", "animal PC means", "initial PC position of every session"],
        "motif_assignment": "nearest fixed observed K=5 centroid in PC1-5",
        "repetitions": args.repetitions, "seed": SEED,
        "run_categories_snapshots": [list(v) for v in RUN_LIMITS],
        "occupancy_overlap": "intersection of normalized 5D PC histograms (6 bins/PC; sum of binwise minima)",
        "transition_total_variation": "0.5*sum_j!=i |Pobs-Pdiff|, averaged across source motifs",
        "enrichment_distance": "RMSE over the 20 directed off-diagonal enrichment entries",
        "empirical_p": "(1 + number of null statistics >= observed)/(1 + repetitions)",
    })
    print(args.output)


if __name__ == "__main__": main()
