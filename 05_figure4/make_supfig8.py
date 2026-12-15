from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from common import *
def main():
    configure();d=load("SupFig8_plot_data.npz");t=d["time_s"];limit=max(1,np.ceil(np.nanmax(np.abs([d["facial_mean"],d["pupil_mean"]]))*5)/5)
    fig,axes=plt.subplots(5,5,figsize=(4,4),dpi=600,sharex=True,sharey=True)
    for i in range(5):
        for j in range(5):
            ax=axes[i,j]
            if i==j:ax.set_facecolor("#f2f2f2");ax.text(.5,.5,"—",transform=ax.transAxes,ha="center",va="center")
            else:
                for prefix,color in(("facial",FACIAL),("pupil",PUPIL)):
                    m=d[f"{prefix}_mean"][i,j];e=d[f"{prefix}_sem"][i,j];ax.fill_between(t,m-e,m+e,color=color,alpha=.16,lw=0);ax.plot(t,m,color=color)
            ax.axvline(0,color=".5",ls="--",lw=.5);ax.axhline(0,color=".75",ls="--",lw=.5);ax.set(xlim=(-5,5),ylim=(-limit,limit));style(ax)
            if (i,j)==(1,0):
                for s in ax.spines.values():s.set_visible(True);s.set_color(COLORS[1]);s.set_linewidth(1)
            if (i,j)==(3,2):
                for s in ax.spines.values():s.set_visible(True);s.set_color(COLORS[3]);s.set_linewidth(1)
            if i==0:ax.set_title(f"To C{j+1}",color=COLORS[j])
            if j==0:ax.set_ylabel(f"From C{i+1}",color=COLORS[i])
    fig.supxlabel("Time from transition onset (s)");fig.supylabel("Behavior (z)");fig.subplots_adjust(left=.11,right=.99,bottom=.09,top=.94,wspace=.16,hspace=.16);save(fig,"SupFig8_scripted");plt.close(fig)
if __name__=="__main__":main()

