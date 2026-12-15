"""Motif-transition enrichment and transition-geometry analysis for Figure 3.

Only transitions whose source and target runs each last 3--20 snapshots are
eligible.  The transition null independently permutes complete (label,
duration) run blocks within each session.  The optional number-balanced
analysis rarefies every source motif to the smallest pooled outgoing count.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t

from analysis_common import (
    EDGE_SNAPSHOTS, FIG3, MAX_RUN, MIN_RUN, eligible_transitions, load_solution,
    pca_scores, pooled_raw_dff, save_npz_json,
)

NULL_REPETITIONS = 5000
BALANCE_REPETITIONS = 10000
NULL_SEED = 7319
BALANCE_SEED = 104729


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIG3 / "transition_enrichment.npz")
    parser.add_argument("--null-repetitions", type=int, default=NULL_REPETITIONS)
    parser.add_argument("--balance-repetitions", type=int, default=BALANCE_REPETITIONS)
    return parser.parse_args()


def row_probability(counts: np.ndarray) -> np.ndarray:
    denominator = counts.sum(axis=-1, keepdims=True)
    output = np.divide(counts, denominator, out=np.full_like(counts, np.nan, float),
                       where=denominator > 0)
    diagonal = np.arange(output.shape[-1])
    output[..., diagonal, diagonal] = np.nan
    return output


def count_by_animal(pairs, animal_ids) -> np.ndarray:
    output = np.zeros((len(animal_ids), 5, 5), float)
    lookup = {animal: i for i, animal in enumerate(animal_ids)}
    for source, target in pairs:
        if source.label != target.label:
            output[lookup[source.animal], source.label, target.label] += 1
    return output


def session_run_blocks(solution):
    from analysis_common import find_runs
    grouped: dict[int, list] = {}
    for run in find_runs(solution["labels"], solution["sessions"], solution["animals"]):
        grouped.setdefault(run.session, []).append(run)
    return grouped


def permuted_null(solution, animals, repetitions):
    grouped = session_run_blocks(solution)
    lookup = {animal: i for i, animal in enumerate(animals)}
    result = np.zeros((repetitions, len(animals), 5, 5), np.float32)
    for repetition in range(repetitions):
        rng = np.random.default_rng(NULL_SEED + repetition)
        for runs in grouped.values():
            order = rng.permutation(len(runs))
            permuted = [runs[i] for i in order]
            for source, target in zip(permuted[:-1], permuted[1:]):
                if (MIN_RUN <= source.length <= MAX_RUN and
                        MIN_RUN <= target.length <= MAX_RUN and source.label != target.label):
                    result[repetition, lookup[source.animal], source.label, target.label] += 1
    return row_probability(result)


def sign_flip_p(values: np.ndarray) -> float:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not values.size:
        return np.nan
    observed = abs(values.mean())
    if values.size <= 16:
        codes = np.arange(1 << values.size, dtype=np.uint32)[:, None]
        signs = 1 - 2 * ((codes >> np.arange(values.size)) & 1)
        return float((np.sum(np.abs((signs * values).mean(axis=1)) >= observed) + 1) /
                     (signs.shape[0] + 1))
    rng = np.random.default_rng(9921)
    null = np.mean(values * rng.choice((-1, 1), (100000, values.size)), axis=1)
    return float((np.sum(np.abs(null) >= observed) + 1) / (null.size + 1))


def rarefied_enrichment(observed_counts, null_probability, repetitions):
    """Exact publication source-balanced, animal-identity-preserving rarefaction."""
    n_animals,k,_=observed_counts.shape
    source_totals=observed_counts.sum((0,2)).astype(int); depth=int(source_totals.min())
    event_animals=[]; event_destinations=[]
    for source in range(k):
        aa=[];dd=[]
        for animal in range(n_animals):
            for destination in range(k):
                count=int(observed_counts[animal,source,destination])
                if count: aa.append(np.full(count,animal));dd.append(np.full(count,destination))
        event_animals.append(np.concatenate(aa).astype(int));event_destinations.append(np.concatenate(dd).astype(int))
    rng=np.random.default_rng(BALANCE_SEED)
    pooled=np.full((repetitions,k,k),np.nan,np.float32)
    animal_enrichment=np.full((repetitions,n_animals,k,k),np.nan,np.float32)
    for repetition in range(repetitions):
        for source in range(k):
            chosen=rng.choice(event_animals[source].size,depth,replace=False)
            animals=event_animals[source][chosen];destinations=event_destinations[source][chosen]
            animal_counts=np.bincount(animals,minlength=n_animals)
            sampled=np.zeros((n_animals,k),int);np.add.at(sampled,(animals,destinations),1)
            contributing=animal_counts>0
            animal_enrichment[repetition,contributing,source]=sampled[contributing]/animal_counts[contributing,None]-null_probability[contributing,source]
            animal_enrichment[repetition,:,source,source]=np.nan
            observed=np.bincount(destinations,minlength=k)/depth
            weighted_null=(animal_counts@np.nan_to_num(null_probability[:,source]))/depth
            pooled[repetition,source]=observed-weighted_null;pooled[repetition,source,source]=np.nan
    n=np.sum(np.isfinite(animal_enrichment),axis=1);mean=np.nanmean(animal_enrichment,axis=1);sd=np.nanstd(animal_enrichment,axis=1,ddof=1)
    statistic=mean/(sd/np.sqrt(n));pvalue=2*t.sf(abs(statistic),df=n-1);statistic[n<2]=np.nan;pvalue[n<2]=np.nan
    return pooled,animal_enrichment,statistic,pvalue,depth


def geometry(solution, pairs, animals):
    scores = pca_scores(solution, 5)
    raw = pooled_raw_dff(solution)
    lookup = {animal: i for i, animal in enumerate(animals)}
    centroids = np.full((len(animals), 5, 5), np.nan)
    for ai, animal in enumerate(animals):
        for motif in range(5):
            use = (solution["animals"] == animal) & (solution["labels"] == motif)
            if np.any(use): centroids[ai, motif] = np.mean(scores[use], axis=0)
    centroid_distance = np.linalg.norm(centroids[:, :, None] - centroids[:, None, :], axis=-1)
    travel = [[[] for _ in range(5)] for _ in range(5)]
    dff_change = [[[] for _ in range(5)] for _ in range(5)]
    for source, target in pairs:
        pre = slice(source.stop - EDGE_SNAPSHOTS, source.stop)
        post = slice(target.start, target.start + EDGE_SNAPSHOTS)
        travel[source.label][target.label].append(
            (lookup[source.animal], np.linalg.norm(scores[post].mean(0) - scores[pre].mean(0))))
        dff_change[source.label][target.label].append(
            (lookup[source.animal], np.nanmean(raw[post]) - np.nanmean(raw[pre])))
    def animal_matrix(records):
        out = np.full((len(animals), 5, 5), np.nan)
        for source in range(5):
            for target in range(5):
                for ai in range(len(animals)):
                    values = [v for a, v in records[source][target] if a == ai]
                    if values: out[ai, source, target] = np.mean(values)
        return out
    return centroid_distance, animal_matrix(travel), animal_matrix(dff_change)


def main() -> None:
    args = parse_args()
    solution = load_solution(k=5)
    animals = np.unique(solution["animals"])
    pairs = eligible_transitions(solution)
    observed_count = count_by_animal(pairs, animals)
    observed_probability = row_probability(observed_count)
    null_probability = permuted_null(solution, animals, args.null_repetitions)
    animal_enrichment = observed_probability - np.nanmean(null_probability, axis=0)
    null_mean = np.nanmean(null_probability, axis=0)
    rarefied, rarefied_animals, rare_t, rare_p, rare_depth = rarefied_enrichment(
        observed_count, null_mean, args.balance_repetitions
    )
    centroid_distance, travel_distance, dff_change = geometry(solution, pairs, animals)
    edge_p = np.full((5, 5), np.nan)
    for source in range(5):
        for target in range(5):
            if source != target: edge_p[source, target] = sign_flip_p(animal_enrichment[:, source, target])
    save_npz_json(args.output, {
        "animal_ids": animals, "observed_counts": observed_count,
        "observed_probability": observed_probability,
        "null_probability_replicates": null_probability,
        "animal_enrichment": animal_enrichment,
        "enrichment_mean": np.nanmean(animal_enrichment, axis=0),
        "enrichment_sign_flip_p": edge_p,
        "number_balanced_enrichment_replicates": rarefied,
        "number_balanced_animal_enrichment": rarefied_animals,
        "number_balanced_enrichment_mean": np.nanmean(rarefied, axis=0),
        "number_balanced_t_statistic": rare_t,
        "number_balanced_t_p": rare_p,
        "rarefaction_depth": rare_depth,
        "centroid_distance_pc1to5": centroid_distance,
        "travel_distance_pc1to5": travel_distance,
        "dff_post_minus_pre": dff_change,
    }, {
        "eligible_runs_snapshots": [MIN_RUN, MAX_RUN],
        "edge_window_snapshots": EDGE_SNAPSHOTS,
        "transition_null": "complete label-duration run blocks independently permuted within session",
        "transition_null_repetitions": args.null_repetitions,
        "transition_null_seed": NULL_SEED,
        "number_balancing": "without-replacement source-wise rarefaction to the smallest pooled outgoing count",
        "number_balance_repetitions": args.balance_repetitions,
        "number_balance_seed": BALANCE_SEED,
        "centroid_distance": "Euclidean distance between animal motif centroids in PC1-5",
        "travel_distance": "Euclidean PC1-5 displacement between last-three-source and first-three-target means",
        "dff_change": "global mean dF/F(first three target) - global mean dF/F(last three source)",
    })
    print(args.output)


if __name__ == "__main__":
    main()
