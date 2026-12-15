from __future__ import annotations
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from common import *

def paired(ax,grab,mutant,title,ylabel,ymax,color):
    x=np.arange(3)
    for row in grab:ax.plot(x,row,color=color,alpha=.18,lw=.45)
    for row in mutant:ax.plot(x,row,color=MUTANT,alpha=.18,lw=.45,ls="--")
    for values,c,ls,label in((grab,color,"-","GRAB"),(mutant,MUTANT,"--","Mutant")):
        m=np.nanmean(values,0);e=sem(values,0);ax.fill_between(x,m-e,m+e,color=c,alpha=.15,lw=0);ax.plot(x,m,color=c,ls=ls,label=label)
    ax.set(title=title,xticks=x,xticklabels=["Superficial","Middle","Deep"],ylabel=ylabel,ylim=(0,ymax));ax.tick_params(axis="x",rotation=35);style(ax)

def main():
    configure();d=load("Fig4_plot_data.npz");model=load("Fig4_depth_model_data.npz")
    fig=plt.figure(figsize=(6,5.5),dpi=600,facecolor="white");outer=fig.add_gridspec(4,1,height_ratios=(1.05,.9,1.0,1.45),left=.055,right=.992,bottom=.065,top=.972,hspace=.72)
    row=outer[0].subgridspec(1,6,width_ratios=(.8,.8,.8,.8,.8,1.8),wspace=.38);t=d["onset_time_s"]
    for motif in range(5):
        ax=fig.add_subplot(row[0,motif]);
        for arr,color in((d["onset_facial_by_animal"][motif],FACIAL),(d["onset_pupil_by_animal"][motif],PUPIL)):
            m=np.nanmean(arr,0);e=sem(arr,0);ax.fill_between(t,m-e,m+e,color=color,alpha=.16,lw=0);ax.plot(t,m,color=color)
        ax.axvline(0,color=COLORS[motif],ls="--",lw=.7);ax.axhline(0,color=".6",ls="--",lw=.5);ax.set(xlim=(-3,5),title=f"C{motif+1}")
        if motif==0:ax.set_ylabel("Behavior (z)")
        else:ax.tick_params(labelleft=False)
        style(ax)
    ax=fig.add_subplot(row[0,5]);auc=d["roc_mouse_auc"]
    for animal in auc:ax.plot(range(5),animal,color=".75",lw=.5)
    for i,c in enumerate((FACIAL,PUPIL,FULL,SOURCE,SOURCE_BOTH)):ax.scatter(np.full(auc.shape[0],i),auc[:,i],s=7,color=c,alpha=.55);ax.errorbar(i,np.mean(auc[:,i]),yerr=sem(auc[:,i]),fmt="o",mfc=c,mec="black",color="black",capsize=2)
    ax.axhline(.5,color=".55",ls="--");ax.set(xticks=range(5),xticklabels=["FM","Pupil","Both","Source","Source+\nboth"],ylabel="ROC AUC",ylim=(.35,1.2));style(ax)
    row=outer[1].subgridspec(1,6,width_ratios=(.8,.8,.8,.8,.8,1.65),wspace=.38)
    for motif in range(5):
        ax=fig.add_subplot(row[0,motif]);z=d["behavior_occupancy"][motif];ax.imshow(z,origin="lower",extent=(-2.5,4,-2.5,3.5),cmap="Greys",aspect="auto",alpha=.55,rasterized=True);ax.contour(np.linspace(-2.5,4,z.shape[1]),np.linspace(-2.5,3.5,z.shape[0]),z,levels=4,colors=[COLORS[motif]],linewidths=.5);ax.plot([-3,4],[-3,4],color=".55",ls="--",lw=.5);ax.scatter(*d["behavior_centroids"][motif],s=18,color=COLORS[motif],edgecolor="black");ax.set(xlim=(-2.5,4),ylim=(-2.5,4),aspect="equal")
        if motif==0:ax.set_ylabel("Facial motion (z)")
        else:ax.tick_params(labelleft=False)
        style(ax)
    ax=fig.add_subplot(row[0,5]);m=d["modulation_index"]
    for animal in m:ax.plot(range(5),animal,color=".75",lw=.5)
    for i,c in enumerate(COLORS):ax.scatter(np.full(m.shape[0],i),m[:,i],s=7,color=c,alpha=.6);ax.errorbar(i,np.nanmean(m[:,i]),yerr=sem(m[:,i]),fmt="o",mfc=c,mec="black",color="black",capsize=2)
    ax.axhline(0,color=".55",ls="--");ax.set(xticks=range(5),xticklabels=[f"C{i}" for i in range(1,6)],ylabel="Modulation index");style(ax)
    row=outer[2].subgridspec(1,4,width_ratios=(1.1,1.1,1.15,.85),wspace=.55)
    for col,(key,lags,title) in enumerate((("facial_animal_kernels","facial_lags_s","Facial-motion kernel"),("pupil_animal_kernels","pupil_lags_s","Pupil kernel"))):
        ax=fig.add_subplot(row[0,col]);arr=np.nanmean(model[key],0);im=ax.imshow(arr,cmap="coolwarm",norm=TwoSlopeNorm(vmin=-.025,vcenter=0,vmax=.025),aspect="auto",extent=(model[lags][0],model[lags][-1],690,90),rasterized=True);ax.axvline(0,color=".4",ls="--",lw=.6);ax.set(title=title,xlabel="Behavior lag (s)")
        if col==0:ax.set_ylabel("Depth (µm)")
        else:ax.tick_params(labelleft=False)
        style(ax,True)
    ax=fig.add_subplot(row[0,2])
    for key,lags,color,label in(("facial_animal_depth_averaged_kernels","facial_lags_s",FACIAL,"FM"),("pupil_animal_depth_averaged_kernels","pupil_lags_s",PUPIL,"Pupil")):
        arr=model[key];mm=np.nanmean(arr,0);ee=sem(arr,0);ax.fill_between(model[lags],mm-ee,mm+ee,color=color,alpha=.16,lw=0);ax.plot(model[lags],mm,color=color,label=label)
    ax.axhline(0,color=".55",ls="--");ax.axvline(0,color=".55",ls="--");ax.set(xlabel="Behavior lag (s)",ylabel="Depth-averaged kernel");ax.legend(frameon=False);style(ax)
    ax=fig.add_subplot(row[0,3]);ax.imshow(d["reconstructed_motif_profiles"].T,cmap="coolwarm",vmin=-2,vmax=2,aspect="auto",extent=(-.5,4.5,690,90));ax.set(xticks=range(5),xticklabels=[f"C{i}" for i in range(1,6)],ylabel="Depth (µm)");style(ax,True)
    row=outer[3].subgridspec(1,4,wspace=.55)
    paired(fig.add_subplot(row[0,0]),d["grab_layer_full_r2"],d["mutant_layer_full_r2"],"Full model",r"Held-out $R^2$",1,FULL)
    paired(fig.add_subplot(row[0,1]),d["grab_layer_unique_delta_r2"][0],d["mutant_layer_unique_delta_r2"][0],"Facial motion",r"Unique $\Delta R^2$",.4,FACIAL)
    paired(fig.add_subplot(row[0,2]),d["grab_layer_unique_delta_r2"][1],d["mutant_layer_unique_delta_r2"][1],"Pupil",r"Unique $\Delta R^2$",.1,PUPIL)
    ax=fig.add_subplot(row[0,3]);a=d["reconstruction_actual_r"];b=d["reconstruction_shuffle_mean_r"]
    for x,y in zip(a,b):ax.plot([0,1],[x,y],color=".75",lw=.6);ax.scatter([0,1],[x,y],s=8,color="#2c7fb8")
    ax.errorbar([0,1],[np.mean(a),np.mean(b)],yerr=[sem(a),sem(b)],fmt="o",mfc="white",mec="black",color="black",capsize=2);ax.set(xticks=[0,1],xticklabels=["Observed","Shuffled"],ylabel="Reconstructed vs observed r");style(ax)
    save(fig,"Fig4_dff_scripted");plt.close(fig)
if __name__=="__main__":main()

