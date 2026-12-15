from __future__ import annotations
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from common import COLORS,configure,load,save,style
def main():
    configure();flow=load("SupFig6_flow_data.npz");occ=load("SupFig6_occupancy_data.npz");over=load("SupFig6_overlap_data.npz");pat=load("SupFig6_pattern_data.npz")
    fig=plt.figure(figsize=(6,6),dpi=600,facecolor="white");gs=fig.add_gridspec(3,2,left=.08,right=.97,bottom=.07,top=.95,hspace=.55,wspace=.45)
    ax=fig.add_subplot(gs[0,0]);xy=flow["centroids_pc1_pc2"]
    for i,(x,y) in enumerate(xy):ax.scatter(x,y,s=90,color=COLORS[i],edgecolor="black",zorder=3);ax.text(x,y,f"C{i+1}",ha="center",va="center",fontsize=5,weight="bold")
    delta=flow["enrichment_observed_minus_null"][0]
    for i in range(5):
        for j in range(5):
            if i!=j and np.isfinite(delta[i,j]):ax.annotate("",xy[j],xytext=xy[i],arrowprops=dict(arrowstyle="->",lw=.4+4*abs(delta[i,j]),color=plt.cm.coolwarm((delta[i,j]+.3)/.6),alpha=.75))
    ax.set_title("Short-run transition flow");ax.axis("off")
    sub=gs[0,1].subgridspec(2,5,wspace=.08,hspace=.08);ext=(occ["x_edges"][0],occ["x_edges"][-1],occ["y_edges"][0],occ["y_edges"][-1])
    for row in range(2):
        for motif in range(5):
            ax=fig.add_subplot(sub[row,motif]);ax.imshow(occ["observed_minus_null"][row,motif].T,origin="lower",extent=ext,cmap="coolwarm",norm=TwoSlopeNorm(vmin=-1.5,vcenter=0,vmax=1.5),aspect="auto",rasterized=True);ax.set_xticks([]);ax.set_yticks([]);style(ax,True)
            if row==0:ax.set_title(f"C{motif+1}",color=COLORS[motif],pad=1)
    ax=fig.add_subplot(gs[1,0]);v=over["animal_mean_available_motifs"]
    for animal in range(v.shape[1]):ax.plot([0,1],v[:,animal],color=".75",lw=.6);ax.scatter([0,1],v[:,animal],s=7,color=["#6a51a3","#238b8d"])
    ax.set(xticks=[0,1],xticklabels=["Short","Sustained"],ylabel="PC1–5 overlap");style(ax)
    ax=fig.add_subplot(gs[1,1]);v=pat["animal_transition_tv"]
    for animal in range(v.shape[0]):ax.plot([0,1],v[animal],color=".75",lw=.6);ax.scatter([0,1],v[animal],s=7,color=["#6a51a3","#238b8d"])
    ax.set(xticks=[0,1],xticklabels=["Short","Sustained"],ylabel="Transition probability distance");style(ax)
    ax=fig.add_subplot(gs[2,0]);v=pat["animal_enrichment_rmse"]
    for animal in range(v.shape[0]):ax.plot([0,1],v[animal],color=".75",lw=.6);ax.scatter([0,1],v[animal],s=7,color=["#6a51a3","#238b8d"])
    ax.set(xticks=[0,1],xticklabels=["Short","Sustained"],ylabel="Transition enrichment RMSE");style(ax)
    ax=fig.add_subplot(gs[2,1]);
    for row,label in enumerate(("Short runs","Sustained runs")):
        vals=pat["null_group_transition_tv"][:,row];ax.hist(vals,bins=35,density=True,alpha=.35,label=label);ax.axvline(np.nanmean(pat["animal_transition_tv"][:,row]),lw=1)
    ax.set(xlabel="Null transition distance",ylabel="Density");ax.legend(frameon=False);style(ax)
    save(fig,"SupFig6_scripted");plt.close(fig)
if __name__=="__main__":main()

