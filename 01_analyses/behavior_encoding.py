"""Raised-cosine generalized-ridge behavior encoding for Figure 4.

This is the publication model for both GRAB-ACh and mutant animals.  Models
are fit separately per animal and evaluated by leave-one-session-out CV at
100 individual depths and at superficial/middle/deep compartment resolution.
Full R2 and drop-one-predictor unique delta-R2 are accumulated from held-out
SSE/SST.  Descriptive temporal kernels are refit to all sessions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from analysis_common import (DFF_ROOT, FIG4, FPS, ROW_MIN, ROW_MAX_EXCLUSIVE,
                             dff_path, finite_zscore, frame_behavior, load_solution,
                             save_npz_json)

ALPHA=.001
BOUNDARY_ROWS=(30,69)


def log_cosines(n_basis,offset,end,direction):
    n=int(round(end*FPS))+1; u=np.arange(n)/FPS; y=np.log(u+offset)
    spacing=(np.log(end+offset)-np.log(offset))/(n_basis+1)
    centers=np.log(offset)+spacing*np.arange(n_basis)
    basis=.5*(1+np.cos(np.clip((y[:,None]-centers)*np.pi/(2*spacing),-np.pi,np.pi)))
    basis/=np.maximum(basis.max(0,keepdims=True),1e-12)
    return basis,direction*np.arange(n)


def linear_bumps(centers,half=.5):
    lo=int(np.floor((min(centers)-half)*FPS)); hi=int(np.ceil((max(centers)+half)*FPS)); lags=np.arange(lo,hi+1)
    time=lags/FPS; basis=.5*(1+np.cos(np.clip((time[:,None]-np.asarray(centers))*np.pi/half,-np.pi,np.pi)))
    basis/=np.maximum(basis.max(0,keepdims=True),1e-12); return basis,lags


def basis_spec():
    fm_main=log_cosines(9,.2,12.5,1); fm_margin=linear_bumps((-1.,-.5))
    pu_back=log_cosines(8,.5,6.,-1); pu_margin=linear_bumps((.5,1.))
    pu_forward=log_cosines(4,1.,5.,1)
    # Omit lag zero from the extra pupil-forward block.
    pu_forward=(pu_forward[0][1:],pu_forward[1][1:])
    return {"facial_main":fm_main,"facial_margin":fm_margin,
            "pupil_backward":pu_back,"pupil_margin":pu_margin,"pupil_forward":pu_forward}


def lag_project(trace,basis,lags):
    trace=np.asarray(trace,float); order=np.argsort(lags); lags=np.asarray(lags)[order]; basis=basis[order]
    out=np.full((trace.size,basis.shape[1]),np.nan); lo=int(lags[0]); indices=np.arange(trace.size)-lo
    for j in range(basis.shape[1]):
        full=fftconvolve(trace,basis[:,j],mode="full"); ok=(indices>=0)&(indices<full.size); out[ok,j]=full[indices[ok]]
    active=np.any(abs(basis)>1e-14,axis=1); first=max(0,int(lags[active].max())); last=min(trace.size,trace.size+int(lags[active].min()))
    out[:first]=np.nan; out[last:]=np.nan; return out


def design(facial,pupil):
    spec=basis_spec(); blocks=[]; slices={}; cursor=0
    for name,trace in (("facial",facial),("pupil",pupil)):
        keys=("facial_main","facial_margin") if name=="facial" else ("pupil_backward","pupil_margin","pupil_forward")
        for key in keys:
            block=lag_project(trace,*spec[key]); blocks.append(block); slices[key]=slice(cursor,cursor+block.shape[1]); cursor+=block.shape[1]
    blocks.append(np.ones((min(len(facial),len(pupil)),1))); slices["intercept"]=slice(cursor,cursor+1)
    x=np.hstack([b[:blocks[-1].shape[0]] for b in blocks])
    penalty=np.zeros((x.shape[1],x.shape[1]))
    for key,(basis,_) in spec.items(): penalty[slices[key],slices[key]]=basis.T@basis
    return x,slices,spec,penalty


def session_ids():
    suffix="_og_downsample4_dff_f0lowpass0p001Hz_reflectionPad300s_prism_rows.npy"
    return sorted(p.name[:-len(suffix)] for p in DFF_ROOT.glob(f"*{suffix}"))


def target_rows(session):
    rows=np.asarray(np.load(dff_path(session),mmap_mode="r")[ROW_MIN:ROW_MAX_EXCLUSIVE],np.float32).T
    return finite_zscore(rows,axis=0)


def prepare():
    grab=set(load_solution()["session_ids"].tolist()); blocks=[]
    for session in session_ids():
        face_file=Path(r"A:\Data\FaceMap outputs")/f"{session}_face_proc.npy"
        if not face_file.exists(): continue
        facial,pupil=frame_behavior(session); y=target_rows(session); n=min(len(facial),len(pupil),y.shape[0])
        x,slices,spec,penalty=design(facial[:n],pupil[:n]); valid=np.isfinite(x).all(1)
        if valid.sum()<=x.shape[1]+20: continue
        a,b=BOUNDARY_ROWS; layers=np.column_stack([np.nanmean(y[:n,:a],1),np.nanmean(y[:n,a:b],1),np.nanmean(y[:n,b:],1)])
        layers=finite_zscore(layers,axis=0)
        blocks.append({"session":session,"animal":session.split("_")[0],"group":"GRAB" if session in grab else "Mutant",
                       "X":x[valid],"depth":y[:n][valid],"layer":layers[valid],"slices":slices,"spec":spec,"penalty":penalty})
    return blocks


def solve(x,y,penalty):
    lam=ALPHA*np.trace(x.T@x)/x.shape[1]
    return np.linalg.solve(x.T@x+lam*penalty,x.T@y)


def predictor_columns(slices,name):
    keys=("facial_main","facial_margin") if name=="facial" else ("pupil_backward","pupil_margin","pupil_forward")
    return np.concatenate([np.arange(slices[k].start,slices[k].stop) for k in keys])


def fit_animal(sessions,target_name):
    p=sessions[0]["X"].shape[1]; q=sessions[0][target_name].shape[1]; penalty=sessions[0]["penalty"]; slices=sessions[0]["slices"]
    removed=[predictor_columns(slices,n) for n in ("facial","pupil")]
    kept=[np.delete(np.arange(p),r) for r in removed]
    sst=np.zeros(q); sse=np.zeros(q); drop=np.zeros((2,q))
    for test in range(len(sessions)):
        train=[s for i,s in enumerate(sessions) if i!=test]; te=sessions[test]
        xtr=np.vstack([s["X"] for s in train]); ytr=np.vstack([s[target_name] for s in train]); xte=te["X"]; yte=te[target_name]
        for depth in range(q):
            tr=np.isfinite(ytr[:,depth]); tst=np.isfinite(yte[:,depth])
            if tr.sum()<=p+20 or tst.sum()<2: continue
            mean=ytr[tr,depth].mean(); sst[depth]+=np.sum((yte[tst,depth]-mean)**2)
            w=solve(xtr[tr],ytr[tr,depth],penalty); sse[depth]+=np.sum((yte[tst,depth]-xte[tst]@w)**2)
            for pi,k in enumerate(kept):
                w0=solve(xtr[tr][:,k],ytr[tr,depth],penalty[np.ix_(k,k)])
                drop[pi,depth]+=np.sum((yte[tst,depth]-xte[tst][:,k]@w0)**2)
    full=np.divide(sst-sse,sst,out=np.full(q,np.nan),where=sst>0)
    unique=np.divide(drop-sse[None],sst[None],out=np.full((2,q),np.nan),where=sst[None]>0)
    x=np.vstack([s["X"] for s in sessions]); y=np.vstack([s[target_name] for s in sessions]); weights=np.full((p,q),np.nan)
    for depth in range(q):
        valid=np.isfinite(y[:,depth])
        if valid.sum()>p+20: weights[:,depth]=solve(x[valid],y[valid,depth],penalty)
    return full,unique,weights


def kernel(weights,slices,spec,predictor):
    keys=("facial_main","facial_margin") if predictor=="facial" else ("pupil_backward","pupil_margin","pupil_forward")
    lo=min(spec[k][1].min() for k in keys); hi=max(spec[k][1].max() for k in keys); lags=np.arange(lo,hi+1); out=np.zeros((len(lags),weights.shape[1]))
    for k in keys: out[spec[k][1]-lo]+=spec[k][0]@weights[slices[k]]
    return lags/FPS,out.T


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output",type=Path,default=FIG4/"behavior_encoding.npz"); args=p.parse_args()
    blocks=prepare(); arrays={"alpha":ALPHA,"boundary_rows":BOUNDARY_ROWS}; metadata={}
    for group in ("GRAB","Mutant"):
        ids=sorted({b["animal"] for b in blocks if b["group"]==group}); arrays[f"{group}_animal_ids"]=ids
        for target in ("depth","layer"):
            full=[]; unique=[]; fk=[]; pk=[]
            for animal in ids:
                sessions=[b for b in blocks if b["group"]==group and b["animal"]==animal]
                if len(sessions)<2: continue
                f,u,w=fit_animal(sessions,target); full.append(f); unique.append(u)
                fl,fv=kernel(w,sessions[0]["slices"],sessions[0]["spec"],"facial")
                pl,pv=kernel(w,sessions[0]["slices"],sessions[0]["spec"],"pupil"); fk.append(fv); pk.append(pv)
            arrays[f"{group}_{target}_full_r2"]=full; arrays[f"{group}_{target}_unique_delta_r2"]=unique
            arrays[f"{group}_{target}_facial_lags_s"]=fl; arrays[f"{group}_{target}_pupil_lags_s"]=pl
            arrays[f"{group}_{target}_facial_kernels"]=fk; arrays[f"{group}_{target}_pupil_kernels"]=pk
    save_npz_json(args.output,arrays,{
        "targets":"within-session z-scored 100 depth rows and z-scored superficial/middle/deep means",
        "boundaries_um":[270,504],"evaluation":"animal-specific leave-one-session-out",
        "facial_basis":"9 log raised cosines, +0.2 to +12.5 s, plus -0.5 and -1.0 s margin bumps",
        "pupil_basis":"8 backward log raised cosines to -6 s, +0.5/+1.0 s margin bumps, and 4 forward bases to +5 s with lag zero omitted",
        "ridge_penalty":"block diagonal B_basis.T @ B_basis; intercept unpenalized",
        "lambda":"alpha * trace(X.T @ X) / number_of_columns","alpha":ALPHA,
        "full_r2":"1 - summed held-out SSE/summed held-out SST",
        "unique_delta_r2":"full R2 - R2 from separately refit drop-one-predictor model",
        "kernel":"basis matrix multiplied by all-session fitted basis weights"}); print(args.output)


if __name__=="__main__":main()
