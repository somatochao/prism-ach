from __future__ import annotations
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
import numpy as np
from common import COLORS,LABEL_COLORS,configure,load,save,style

def main():
    configure();d=load("Fig3_plot_data.npz")
    fig=plt.figure(figsize=(7,6.4),dpi=600,facecolor="white")
    gs=fig.add_gridspec(3,4,left=.06,right=.98,bottom=.07,top=.96,hspace=.62,wspace=.55)
    ax=fig.add_subplot(gs[0,:3]);p=d["example_profiles"].T;labels=d["example_labels"]
    ax.imshow(p,cmap="coolwarm",vmin=-3,vmax=3,aspect="auto",extent=(0,p.shape[1],690,90),rasterized=True)
    ax.set(ylabel="Depth (µm)",xticks=[]);style(ax,True)
    band=ax.inset_axes([0,1.04,1,.07]);band.imshow(labels[None,:],aspect="auto",cmap=ListedColormap(COLORS),vmin=0,vmax=4);band.axis("off")
    ax=fig.add_subplot(gs[0,3]);m=d["enrichment_mean"]
    im=ax.imshow(np.ma.masked_invalid(m),cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-.35,vcenter=0,vmax=.35))
    ax.set(xticks=range(5),yticks=range(5),xticklabels=[f"C{i}" for i in range(1,6)],yticklabels=[f"C{i}" for i in range(1,6)],xlabel="To motif",ylabel="From motif",title="Transition enrichment")
    for ticks in (ax.get_xticklabels(),ax.get_yticklabels()):
        for tick,color in zip(ticks,LABEL_COLORS):tick.set_color(color)
    for i in range(5):
        for j in range(5):
            if i!=j:ax.text(j,i,f"{m[i,j]:.2f}",ha="center",va="center",fontsize=4,color="white" if abs(m[i,j])>.2 else "black")
    style(ax,True);fig.colorbar(im,ax=ax,fraction=.05,pad=.03,label="Enrichment (ΔP)")
    for col,(prefix,title,color) in enumerate((("c4_to_c3","C4→C3",COLORS[3]),("c2_to_c1","C2→C1",COLORS[1]))):
        ax=fig.add_subplot(gs[1,col]);hm=d[f"{prefix}_mean_heatmap"].T;t=d[f"{prefix}_relative_time"]
        ax.imshow(hm,cmap="coolwarm",vmin=-.09,vmax=.09,aspect="auto",extent=(t[0],t[-1],690,90),rasterized=True)
        ax.axvline(0,color="black",ls="--",lw=.6);ax.set(title=title,xlabel="Time from target onset (s)",ylabel="Depth (µm)" if col==0 else "")
        if col:ax.tick_params(labelleft=False)
        style(ax,True)
        ax=fig.add_subplot(gs[1,col+2]);depth=np.arange(100)*6+90;mean=d[f"{prefix}_mean_change"];err=d[f"{prefix}_sem_change"]
        ax.fill_betweenx(depth,mean-err,mean+err,color=color,alpha=.2,lw=0);ax.plot(mean,depth,color=color)
        ax.axvline(0,color=".5",ls="--",lw=.6);ax.set(title=title,xlabel="ΔF/F post-pre",ylim=(690,90))
        if col==0:ax.set_ylabel("Depth (µm)")
        else:ax.tick_params(labelleft=False)
        style(ax)
    comps=("Global","Middle","Deep");matrix=d["compartment_transition_change_mean"]
    for col in range(3):
        ax=fig.add_subplot(gs[2,col]);ax.imshow(matrix[col],cmap="coolwarm",norm=TwoSlopeNorm(vmin=-.06,vcenter=0,vmax=.10))
        ax.set(title=comps[col],xticks=range(5),yticks=range(5),xticklabels=[f"C{i}" for i in range(1,6)],yticklabels=[f"C{i}" for i in range(1,6)],xlabel="To motif")
        if col==0:ax.set_ylabel("From motif")
        else:ax.tick_params(labelleft=False)
        style(ax,True)
    ax=fig.add_subplot(gs[2,3]);obs=d["relative_observed_animal_pearson_r"];ceil=d["relative_animal_reliability_ceiling"]
    for a,b in zip(obs,ceil):ax.plot([0,1],[a,b],color=".75",lw=.6);ax.scatter([0,1],[a,b],s=8,color="#2b8c8c")
    ax.errorbar([0,1],[np.nanmean(obs),np.nanmean(ceil)],yerr=[np.nanstd(obs,ddof=1)/3,np.nanstd(ceil,ddof=1)/3],fmt="o",mfc="white",mec="black",color="black",capsize=2)
    ax.set(xticks=[0,1],xticklabels=["Observed","Reliability\nceiling"],ylabel="Correlation");style(ax)
    save(fig,"Fig3_dff_scripted");plt.close(fig)
if __name__=="__main__":main()

