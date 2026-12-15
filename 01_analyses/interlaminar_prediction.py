"""Interlaminar lagged-ridge prediction and low-pass sweep for SupFig10.

Separate models compare deep-to-superficial, deep-to-middle and
middle-to-superficial prediction with their reverse directions.  Each
compartment trace is the row mean followed by within-session z scoring.
Animal-specific held-out predictions use session-grouped folds.  The complete
analysis is repeated without an added low-pass and at 7.5, 6, 5, 4 and 3 Hz.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfiltfilt
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from analysis_common import DFF_ROOT, FIG4, FPS, dff_path, finite_zscore, load_solution, save_npz_json

ALPHA=100.; LAG_SECONDS=3.; CUTOFFS=(0.,7.5,6.,5.,4.,3.)
PAIRS=(("deep","superficial"),("deep","middle"),("middle","superficial"))


def lowpass(rows,cutoff):
    if cutoff<=0:return rows
    sos=butter(4,cutoff/(FPS/2),btype="lowpass",output="sos"); out=np.full_like(rows,np.nan,float)
    for i,trace in enumerate(rows):
        finite=np.isfinite(trace)
        if finite.sum()<12:continue
        filled=trace.copy(); filled[~finite]=np.interp(np.flatnonzero(~finite),np.flatnonzero(finite),trace[finite])
        out[i]=sosfiltfilt(sos,filled); out[i,~finite]=np.nan
    return out


def traces(session,cutoff):
    rows=np.asarray(np.load(dff_path(session),mmap_mode="r")[15:115],float); rows=lowpass(rows,cutoff); a,b=30,69
    return {"superficial":finite_zscore(np.nanmean(rows[:a],0)),"middle":finite_zscore(np.nanmean(rows[a:b],0)),"deep":finite_zscore(np.nanmean(rows[b:],0))}


def lag_matrix(trace,lags):
    out=np.full((len(trace),len(lags)),np.nan)
    for j,lag in enumerate(lags):
        if lag>0:out[lag:,j]=trace[:-lag]
        elif lag<0:out[:lag,j]=trace[-lag:]
        else:out[:,j]=trace
    return out


def animal_r2(session_ids,predictor,target,cutoff,lags):
    xb=[];yb=[];groups=[]
    for gi,session in enumerate(session_ids):
        values=traces(session,cutoff); x=lag_matrix(values[predictor],lags); y=values[target]; valid=np.isfinite(x).all(1)&np.isfinite(y)
        xb.append(x[valid]);yb.append(y[valid]);groups.append(np.full(valid.sum(),gi))
    x=np.vstack(xb);y=np.concatenate(yb);g=np.concatenate(groups); prediction=np.full_like(y,np.nan)
    splitter=GroupKFold(n_splits=min(5,len(session_ids)))
    for train,test in splitter.split(x,y,g):
        model=Ridge(alpha=ALPHA,solver="lsqr").fit(x[train],y[train]);prediction[test]=model.predict(x[test])
    session_values=[r2_score(y[g==gi],prediction[g==gi]) for gi in np.unique(g)]
    return np.mean(session_values)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,default=FIG4/"interlaminar_prediction.npz");args=p.parse_args()
    solution=load_solution(); animals=np.unique(solution["session_animals"]); lags=np.arange(-round(LAG_SECONDS*FPS),round(LAG_SECONDS*FPS)+1)
    result=np.full((len(PAIRS),len(CUTOFFS),len(animals),2),np.nan)
    for pi,(source,target) in enumerate(PAIRS):
        for ci,cutoff in enumerate(CUTOFFS):
            for ai,animal in enumerate(animals):
                sessions=solution["session_ids"][solution["session_animals"]==animal].tolist()
                result[pi,ci,ai,0]=animal_r2(sessions,source,target,cutoff,lags)
                result[pi,ci,ai,1]=animal_r2(sessions,target,source,cutoff,lags)
    difference=result[...,0]-result[...,1]
    save_npz_json(args.output,{"animal_ids":animals,"comparisons":[f"{a}->{b}" for a,b in PAIRS],"cutoffs_hz":CUTOFFS,
        "lags_s":lags/FPS,"heldout_r2_forward_reverse":result,"forward_minus_reverse_r2":difference,
        "mean_forward_minus_reverse_r2":np.nanmean(difference,2),"sem_forward_minus_reverse_r2":np.nanstd(difference,2,ddof=1)/np.sqrt(len(animals))},{
        "compartments_um":{"superficial":"90-<270","middle":"270-<504","deep":"504-690"},
        "trace_preprocessing":"compartment row mean, optional zero-phase 4th-order Butterworth low-pass, within-session z score",
        "model":"separate lagged Ridge models for each direction; alpha=100; lags -3 to +3 s",
        "cross_validation":"animal-specific GroupKFold grouped by imaging session; session R2 values averaged within animal",
        "cutoffs_hz":["unfiltered",7.5,6,5,4,3],"forward_minus_reverse":"held-out R2(source->target)-held-out R2(target->source)"});print(args.output)


if __name__=="__main__":main()
