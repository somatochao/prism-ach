from __future__ import annotations
import csv
import matplotlib.pyplot as plt
import numpy as np
from common import *
def main():
    configure();rows=list(csv.DictReader(open(DATA/"SupFig10_direction_data.csv",encoding="utf-8-sig")));cut=load("SupFig10_cutoff_data.npz");fig,axes=plt.subplots(1,2,figsize=(4,1),dpi=600)
    comparisons=[]
    for row in rows:
        if row["comparison"] not in comparisons:comparisons.append(row["comparison"])
    for i,name in enumerate(comparisons):
        subset=[r for r in rows if r["comparison"]==name];ids=sorted(set(r["animal_id"] for r in subset));forward=[];reverse=[]
        for animal in ids:
            rr=[r for r in subset if r["animal_id"]==animal];forward.append(float(next(r["held_out_r2"] for r in rr if r["direction_label"]=="Forward")));reverse.append(float(next(r["held_out_r2"] for r in rr if r["direction_label"]=="Reverse")))
        for f,r in zip(forward,reverse):axes[0].plot([2*i,2*i+1],[f,r],color=".75",lw=.5)
        axes[0].scatter(np.full(len(forward),2*i),forward,s=6,color=("#d95f5f","#377eb8","#55a868")[i]);axes[0].scatter(np.full(len(reverse),2*i+1),reverse,s=6,color=".55")
    axes[0].set(xticks=np.arange(len(comparisons))*2+.5,xticklabels=["D→S","D→M","M→S"],ylabel=r"Held-out $R^2$");style(axes[0])
    for i,label in enumerate(cut["comparisons"]):
        m=cut["mean_forward_minus_reverse_r2"][i];e=cut["sem_forward_minus_reverse_r2"][i];axes[1].fill_between(cut["cutoffs_hz"],m-e,m+e,color=("#d95f5f","#377eb8","#55a868")[i],alpha=.16,lw=0);axes[1].plot(cut["cutoffs_hz"],m,color=("#d95f5f","#377eb8","#55a868")[i],label=str(label))
    axes[1].axhline(0,color=".55",ls="--",lw=.5);axes[1].set(xlabel="Low-pass cutoff (Hz)",ylabel=r"Forward − reverse $R^2$");axes[1].legend(frameon=False);style(axes[1]);fig.tight_layout();save(fig,"SupFig10_scripted");plt.close(fig)
if __name__=="__main__":main()

