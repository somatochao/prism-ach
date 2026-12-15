from __future__ import annotations
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from common import COLORS,LABEL_COLORS,configure,load,save,style
def main():
    configure();a=load("SupFig7_activity_data.npz");r=load("SupFig7_compartment_data.npz")
    fig=plt.figure(figsize=(6,4),dpi=600,facecolor="white");top=fig.add_gridspec(1,5,left=.08,right=.97,bottom=.61,top=.94,wspace=.1)
    occ=a["density"]*np.diff(a["edges"])[None,:]
    for m in range(5):
        ax=fig.add_subplot(top[0,m]);ax.fill_between(a["centers"],0,occ[m],color=COLORS[m],alpha=.3,lw=0);ax.plot(a["centers"],occ[m],color=COLORS[m]);ax.axvline(0,color=".55",ls="--",lw=.6);ax.set_title(f"C{m+1}",color=LABEL_COLORS[m]);
        if m==0:ax.set_ylabel("Normalized occupancy")
        else:ax.tick_params(labelleft=False);ax.spines["left"].set_visible(False)
        style(ax)
    fig.text(.52,.54,"Overall ACh activity (ΔF/F)",ha="center",fontsize=6)
    bottom=fig.add_gridspec(1,4,width_ratios=(1,1,1,.05),left=.08,right=.92,bottom=.08,top=.36,wspace=.25);im=None
    for layer,title in enumerate(("Superficial","Middle","Deep")):
        ax=fig.add_subplot(bottom[0,layer]);im=ax.imshow(r["mean"][layer],cmap="coolwarm",norm=TwoSlopeNorm(vmin=-.05,vcenter=0,vmax=.15),aspect="equal");ax.set_title(title);ax.set_xticks(range(5),[f"C{i}" for i in range(1,6)]);ax.set_yticks(range(5),[f"C{i}" for i in range(1,6)]);ax.set_xlabel("To motif")
        if layer==0:ax.set_ylabel("From motif")
        else:ax.tick_params(labelleft=False)
        style(ax,True)
    cax=fig.add_subplot(bottom[0,3]);fig.colorbar(im,cax=cax,label="ΔF/F post-pre")
    save(fig,"SupFig7_scripted");plt.close(fig)
if __name__=="__main__":main()

