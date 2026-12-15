"""Transition-aligned dF/F changes and reliability ceiling for Fig3/SupFig7.

For every eligible 3--20-snapshot transition, the change profile is the mean
of the first three target snapshots minus the mean of the last three source
snapshots.  Events are averaged within session, sessions within animal, and
animals with equal weight.  The same event table produces global,
superficial, middle and deep matrices, middle-minus-superficial and
deep-minus-superficial matrices, and the correlation-versus-reliability
ceiling comparison.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

from analysis_common import EDGE_SNAPSHOTS, FIG3, eligible_transitions, load_solution, pooled_raw_dff, save_npz_json, sem

BOUNDARY_ROWS = (30, 69)  # 270 and 504 um for rows beginning at 90 um.
SPLITS = 1000
BOOTSTRAPS = 10000
SEED = 20261128


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIG3 / "transition_fluorescence.npz")
    parser.add_argument("--splits", type=int, default=SPLITS)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAPS)
    return parser.parse_args()


def event_table(solution, raw):
    table = []
    for source, target in eligible_transitions(solution):
        if source.label == target.label: continue
        pre = raw[source.stop-EDGE_SNAPSHOTS:source.stop].mean(0)
        post = raw[target.start:target.start+EDGE_SNAPSHOTS].mean(0)
        table.append((source.animal, source.session, source.label, target.label, post-pre))
    return table


def hierarchical_profiles(table, animals):
    output = np.full((len(animals), 5, 5, 100), np.nan)
    event_counts = np.zeros((5,5), int)
    for ai, animal in enumerate(animals):
        sessions = sorted({s for a,s,_,_,_ in table if a == animal})
        for source in range(5):
            for target in range(5):
                session_means=[]
                for session in sessions:
                    values=[v for a,s,i,j,v in table if a==animal and s==session and i==source and j==target]
                    if values: session_means.append(np.mean(values,axis=0))
                    event_counts[source,target] += len(values)
                if session_means: output[ai,source,target]=np.mean(session_means,axis=0)
    return output, event_counts


def compartment_values(profiles):
    a,b=BOUNDARY_ROWS
    return np.stack([np.nanmean(profiles[...,:a],-1),
                     np.nanmean(profiles[...,a:b],-1),
                     np.nanmean(profiles[...,b:],-1)], axis=1)


def off_diagonal_correlation(first, second):
    mask=~np.eye(5,dtype=bool)
    valid=mask & np.isfinite(first) & np.isfinite(second)
    return pearsonr(first[valid],second[valid]).statistic if valid.sum() >= 3 else np.nan


def split_reliability(table, animals, repetitions):
    rng=np.random.default_rng(SEED)
    reliabilities=np.full((repetitions,len(animals),2),np.nan)
    for rep in range(repetitions):
        halves=[[],[]]
        # Split events separately within each animal/session/transition stratum.
        strata={}
        for record in table: strata.setdefault(record[:4],[]).append(record[4])
        for key,values in strata.items():
            order=rng.permutation(len(values)); cut=len(values)//2
            for half,indices in enumerate((order[:cut],order[cut:])):
                for index in indices: halves[half].append((*key,values[index]))
        half_values=[]
        for half in halves:
            p,_=hierarchical_profiles(half,animals); c=compartment_values(p)
            half_values.append(np.stack([c[:,1]-c[:,0],c[:,2]-c[:,0]],axis=1))
        for ai in range(len(animals)):
            for contrast in range(2):
                r=off_diagonal_correlation(half_values[0][ai,contrast],half_values[1][ai,contrast])
                reliabilities[rep,ai,contrast]=np.clip(2*r/(1+r),0,1) if np.isfinite(r) and r>-1 else np.nan
    ceiling=np.sqrt(np.nanmedian(reliabilities[:,:,0],axis=0)*np.nanmedian(reliabilities[:,:,1],axis=0))
    return reliabilities,ceiling


def main():
    args=parse_args(); solution=load_solution(k=5); animals=np.unique(solution["animals"])
    table=event_table(solution,pooled_raw_dff(solution))
    profiles,event_counts=hierarchical_profiles(table,animals)
    compartments=compartment_values(profiles)
    relative=np.stack([compartments[:,1]-compartments[:,0],
                       compartments[:,2]-compartments[:,0]],axis=1)
    observed=np.array([off_diagonal_correlation(relative[ai,0],relative[ai,1])
                       for ai in range(len(animals))])
    split_values,ceiling=split_reliability(table,animals,args.splits)
    rng=np.random.default_rng(SEED+1)
    bootstrap=np.full((args.bootstrap,2),np.nan)
    for b in range(args.bootstrap):
        draw=rng.integers(0,len(animals),len(animals))
        bootstrap[b]=[np.nanmean(observed[draw]),np.nanmean(ceiling[draw])]
    save_npz_json(args.output,{
        "animal_ids":animals,"boundary_rows":BOUNDARY_ROWS,"boundary_depth_um":[270,504],
        "animal_depth_change_profiles":profiles,"event_counts":event_counts,
        "animal_compartment_change":compartments,
        "global_change_matrix":np.nanmean(profiles,axis=-1),
        "superficial_change_matrix":compartments[:,0],"middle_change_matrix":compartments[:,1],
        "deep_change_matrix":compartments[:,2],
        "middle_minus_superficial":relative[:,0],"deep_minus_superficial":relative[:,1],
        "observed_relative_pattern_correlation":observed,
        "split_half_reliability":split_values,"reliability_ceiling":ceiling,
        "animal_bootstrap_observed_and_ceiling":bootstrap,
        "observed_mean_sem":[np.nanmean(observed),sem(observed)],
        "ceiling_mean_sem":[np.nanmean(ceiling),sem(ceiling)],
    },{
        "event_window":"first 3 target snapshots minus last 3 source snapshots",
        "aggregation":"events within session, sessions within animal, equal-weight animals",
        "compartments_um":{"superficial":"90-<270","middle":"270-<504","deep":"504-690"},
        "relative_matrices":["middle-superficial","deep-superficial"],
        "observed_correlation":"animal-wise Pearson r over 20 directed off-diagonal entries",
        "reliability":"within-stratum random event split; split-half Pearson; Spearman-Brown correction; geometric mean of the two relative-contrast reliabilities",
        "split_repetitions":args.splits,"animal_bootstraps":args.bootstrap,"seed":SEED,
    })
    print(args.output)


if __name__=="__main__":main()
