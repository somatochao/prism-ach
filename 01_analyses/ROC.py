"""Animal-level five-model ROC analysis for Figure 4.

Each eligible sustained transition contributes behavior from the final three
source-motif snapshots.  Multiclass models are fitted separately in each
animal and evaluated by macro one-vs-rest ROC/AUC using the same events.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp, ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

from analysis_common import EDGE_SNAPSHOTS, FIG4, eligible_transitions, load_solution, save_npz_json, snapshot_behavior

MODEL_NAMES=("Facial motion","Pupil","Combined behavior","Source motif","Source + behavior")


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=FIG4/"ROC_analysis.npz")
    return p.parse_args()


def event_features(solution,facial,pupil):
    rows=[]
    for source,target in eligible_transitions(solution):
        start=source.stop-EDGE_SNAPSHOTS; stop=source.stop
        fm=facial[start:stop]; pu=pupil[start:stop]
        rows.append((source.animal,target.label,np.mean(fm),(fm[-1]-fm[0])/(EDGE_SNAPSHOTS-1),
                     np.mean(pu),(pu[-1]-pu[0])/(EDGE_SNAPSHOTS-1),source.label))
    return rows


def macro_curve(y,probabilities,classes,grid):
    binary=label_binarize(y,classes=classes)
    curves=[]
    for col in range(len(classes)):
        fpr,tpr,_=roc_curve(binary[:,col],probabilities[:,col]); curves.append(np.interp(grid,fpr,tpr))
    mean=np.mean(curves,axis=0); mean[0]=0; mean[-1]=1
    return mean,auc(grid,mean)


def main():
    args=parse_args(); solution=load_solution(k=5); facial,pupil=snapshot_behavior(solution)
    events=event_features(solution,facial,pupil); animals=np.unique(solution["animals"]); grid=np.linspace(0,1,201)
    curves=np.full((len(animals),5,grid.size),np.nan); aucs=np.full((len(animals),5),np.nan)
    for ai,animal in enumerate(animals):
        data=[row for row in events if row[0]==animal and np.all(np.isfinite(row[2:6]))]; y=np.array([r[1] for r in data]); classes=np.unique(y)
        base=np.array([[r[2],r[3],r[4],r[5]] for r in data]); source=np.array([r[6] for r in data])
        onehot=np.eye(5)[source]
        features=(base[:,:2],base[:,2:],base,onehot,np.c_[onehot,base])
        for mi,x in enumerate(features):
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight="balanced",solver="lbfgs",max_iter=2000,random_state=17))
            model.fit(x,y); probability=model.predict_proba(x)
            curves[ai,mi],aucs[ai,mi]=macro_curve(y,probability,model[-1].classes_,grid)
    vs_chance=np.array([ttest_1samp(aucs[:,m],.5,nan_policy="omit").pvalue for m in range(5)])
    pairwise=np.full((5,5),np.nan)
    for i in range(5):
        for j in range(i+1,5): pairwise[i,j]=pairwise[j,i]=ttest_rel(aucs[:,i],aucs[:,j],nan_policy="omit").pvalue
    save_npz_json(args.output,{
        "animal_ids":animals,"model_names":MODEL_NAMES,"fpr":grid,"animal_tpr":curves,
        "mean_tpr":np.nanmean(curves,axis=0),"sem_tpr":np.nanstd(curves,axis=0,ddof=1)/np.sqrt(len(animals)),
        "animal_auc":aucs,"mean_auc":np.nanmean(aucs,axis=0),
        "sem_auc":np.nanstd(aucs,axis=0,ddof=1)/np.sqrt(len(animals)),
        "p_vs_chance":vs_chance,"pairwise_p":pairwise,
    },{
        "event_selection":"source and target motif runs each 3-20 snapshots",
        "behavior_window":"last three source snapshots",
        "behavior_features":"mean and linear endpoint slope for facial motion and pupil",
        "source_feature":"five-column one-hot encoding",
        "classifier":"StandardScaler + multinomial logistic regression; C=1; balanced classes; LBFGS; max_iter=2000",
        "evaluation":"within-animal in-sample macro one-vs-rest ROC/AUC",
        "statistics":"one-sample t tests against AUC=0.5 and paired t tests across animals",
    }); print(args.output)


if __name__=="__main__":main()
