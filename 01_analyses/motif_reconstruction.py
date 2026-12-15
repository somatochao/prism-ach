"""Reconstruct spatial motifs from behavior kernels and quantify motif shuffles.

Frame-level z-scored behavior is convolved with each animal's depth-resolved
facial and pupil kernels.  Predictions are averaged into the same 15-frame
snapshots, z-scored across depth within snapshot and then across the pooled
dataset within depth.  All motif runs (short and sustained) contribute.
The null exhausts all 119 non-identity permutations of reconstructed motif
labels independently within each animal.
"""
from __future__ import annotations
import argparse
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.stats import ttest_rel
from analysis_common import FIG2, FIG4, SNAPSHOT_FRAMES, finite_zscore, frame_behavior, load_solution, save_npz_json


def convolve_lags(trace,lags,kernels):
    n=len(trace); out=np.zeros((n,kernels.shape[0]),float)
    for li,lag_s in enumerate(lags):
        lag=int(round(lag_s*15.44))
        if lag>0: out[lag:]+=trace[:-lag,None]*kernels[:,li]
        elif lag<0: out[:lag]+=trace[-lag:,None]*kernels[:,li]
        else: out+=trace[:,None]*kernels[:,li]
    return out


def correlation(a,b):
    valid=np.isfinite(a)&np.isfinite(b)
    return np.corrcoef(a[valid],b[valid])[0,1] if valid.sum()>2 else np.nan


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--encoding",type=Path,default=FIG4/"behavior_encoding.npz"); p.add_argument("--output",type=Path,default=FIG4/"motif_reconstruction.npz"); args=p.parse_args()
    solution=load_solution(k=5); observed=np.asarray(np.load(FIG2/"Fig2_clustering_profiles.npy",mmap_mode="r"),float)
    with np.load(args.encoding,allow_pickle=False) as z:
        animals=np.asarray(z["GRAB_animal_ids"]).astype(str); fl=np.asarray(z["GRAB_depth_facial_lags_s"]); pl=np.asarray(z["GRAB_depth_pupil_lags_s"])
        fk=np.asarray(z["GRAB_depth_facial_kernels"]); pk=np.asarray(z["GRAB_depth_pupil_kernels"])
    predicted=np.full_like(observed,np.nan); offset=0
    for session,count,animal in zip(solution["session_ids"],solution["per_session_counts"],solution["session_animals"]):
        ai=np.flatnonzero(animals==str(animal)); count=int(count)
        if not ai.size: offset+=count; continue
        facial,pupil=frame_behavior(str(session)); frames=count*SNAPSHOT_FRAMES; n=min(frames,len(facial),len(pupil)); n=(n//SNAPSHOT_FRAMES)*SNAPSHOT_FRAMES
        frame_prediction=convolve_lags(facial[:n],fl,fk[ai[0]])+convolve_lags(pupil[:n],pl,pk[ai[0]])
        snapshots=frame_prediction.reshape(-1,SNAPSHOT_FRAMES,100).mean(1)
        predicted[offset:offset+len(snapshots)]=snapshots; offset+=count
    valid=np.isfinite(predicted).all(1)
    predicted[valid]=finite_zscore(finite_zscore(predicted[valid],axis=1),axis=0)
    observed_motif=np.full((len(animals),5,100),np.nan); reconstructed=np.full_like(observed_motif,np.nan)
    for ai,animal in enumerate(animals):
        for motif in range(5):
            use=valid&(solution["animals"]==animal)&(solution["labels"]==motif)
            if np.any(use): observed_motif[ai,motif]=np.nanmean(observed[use],0); reconstructed[ai,motif]=np.nanmean(predicted[use],0)
    orders=np.asarray(list(permutations(range(5))),int); orders=orders[np.any(orders!=np.arange(5),axis=1)]
    actual=np.array([correlation(observed_motif[i],reconstructed[i]) for i in range(len(animals))])
    shuffle=np.array([[correlation(observed_motif[i],reconstructed[i,o]) for o in orders] for i in range(len(animals))])
    save_npz_json(args.output,{"animal_ids":animals,"valid_snapshot_mask":valid,"predicted_double_z":predicted,
        "observed_motif_profiles":observed_motif,"reconstructed_motif_profiles":reconstructed,
        "group_reconstructed_motif_profiles":np.nanmean(reconstructed,0),"animal_observed_correlation":actual,
        "animal_shuffle_correlations":shuffle,"animal_shuffle_mean_correlation":np.nanmean(shuffle,1),
        "paired_t_p":ttest_rel(actual,np.nanmean(shuffle,1),nan_policy="omit").pvalue},{
        "runs_included":"all snapshots/all motif runs, including short and sustained",
        "prediction":"sum of frame-level facial and pupil temporal-kernel convolutions",
        "snapshotting":"non-overlapping 15-frame means",
        "prediction_standardization":"within-snapshot z score across 100 depths, then pooled dataset z score within depth",
        "shuffle":"all 119 non-identity permutations of the five reconstructed motif profiles within animal",
        "statistic":"Pearson correlation over the flattened 5x100 observed and reconstructed maps; paired t test of animal observed r versus animal mean shuffled r"}); print(args.output)


if __name__=="__main__":main()
