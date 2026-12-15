"""Run-level pupil/facial modulation index for Figure 4 and SupFig8."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import ttest_1samp
from analysis_common import FIG4, MAX_RUN, MIN_RUN, find_runs, load_solution, save_npz_json, snapshot_behavior


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output",type=Path,default=FIG4/"modulation_index.npz")
    args=p.parse_args(); solution=load_solution(k=5); facial,pupil=snapshot_behavior(solution)
    animals=np.unique(solution["animals"]); values=np.full((len(animals),5),np.nan); counts=np.zeros((len(animals),5),int)
    for ai,animal in enumerate(animals):
        for motif in range(5):
            per_run=[]
            for run in find_runs(solution["labels"],solution["sessions"],solution["animals"]):
                if run.animal==animal and run.label==motif and MIN_RUN<=run.length<=MAX_RUN:
                    fm=np.nanmean(facial[run.start:run.stop]); pu=np.nanmean(pupil[run.start:run.stop])
                    denominator=abs(pu)+abs(fm)
                    if np.isfinite(denominator) and denominator>1e-12: per_run.append((pu-fm)/denominator)
            if per_run: values[ai,motif]=np.mean(per_run); counts[ai,motif]=len(per_run)
    tests=np.array([ttest_1samp(values[:,m],0,nan_policy="omit").pvalue for m in range(5)])
    save_npz_json(args.output,{"animal_ids":animals,"animal_motif_index":values,"run_counts":counts,
        "mean":np.nanmean(values,0),"sem":np.nanstd(values,0,ddof=1)/np.sqrt(np.sum(np.isfinite(values),0)),"p_vs_zero":tests},{
        "runs":"complete sustained motif runs lasting 3-20 snapshots",
        "per_run_equation":"(mean pupil z - mean facial z)/(abs(mean pupil z)+abs(mean facial z))",
        "aggregation":"runs within animal and motif, then equal-weight animals",
        "statistics":"two-sided one-sample t test across animals against zero"}); print(args.output)


if __name__=="__main__":main()
