from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from common import LABEL_COLORS,configure,load,save,style
def main():
    configure();d=load("SupFig5_plot_data.npz");fig,axes=plt.subplots(1,2,figsize=(6,4),dpi=600,gridspec_kw={"width_ratios":[1.2,1]})
    m=d["number_balanced_enrichment_mean"];im=axes[0].imshow(m,cmap="RdBu_r",vmin=-.35,vmax=.35)
    axes[0].set(title="Number-balanced transition pattern",xticks=range(5),yticks=range(5),xticklabels=[f"C{i}" for i in range(1,6)],yticklabels=[f"C{i}" for i in range(1,6)],xlabel="To motif",ylabel="From motif")
    for i in range(5):
        for j in range(5):
            if i!=j:axes[0].text(j,i,f"{m[i,j]:.2f}",ha="center",va="center",fontsize=4)
    style(axes[0],True);fig.colorbar(im,ax=axes[0],fraction=.05,pad=.03,label="Enrichment (ΔP)")
    axes[1].bar(np.arange(5),d["outgoing_transition_counts"],color=LABEL_COLORS)
    axes[1].set(xticks=range(5),xticklabels=[f"C{i}" for i in range(1,6)],ylabel="Eligible source runs",title=f"Rarefaction depth={int(d['number_balanced_rarefaction_depth'])}");style(axes[1])
    fig.tight_layout();save(fig,"SupFig5_scripted");plt.close(fig)
if __name__=="__main__":main()

