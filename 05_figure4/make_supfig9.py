from __future__ import annotations
import matplotlib.pyplot as plt
from common import *
def main():
    configure();d=load("SupFig9_plot_data.npz");fig,axes=plt.subplots(1,3,figsize=(3,1),dpi=600,sharey=True)
    for ax,title,color in zip(axes,("Full model","Facial motion","Pupil"),(FULL,FACIAL,PUPIL)):
        for group,ls in(("GRAB","-"),("Mutant","--")):
            m=d[f"{group}_{title}_mean"];e=d[f"{group}_{title}_sem"];c=color if group=="GRAB" else MUTANT;ax.fill_betweenx(d["depths_um"],m-e,m+e,color=c,alpha=.16,lw=0);ax.plot(m,d["depths_um"],color=c,ls=ls,label=group)
        ax.set(title=title,xlabel=r"$R^2$" if title=="Full model" else r"$\Delta R^2$",ylim=(690,90),yticks=[90,390,690]);style(ax)
    axes[0].set_ylabel("Depth (µm)");axes[-1].legend(frameon=False);fig.tight_layout();save(fig,"SupFig9_scripted");plt.close(fig)
if __name__=="__main__":main()

