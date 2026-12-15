from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from common import COLORS, configure, load, save, style


def main() -> None:
    configure(); d = load("SupFig4_plot_data.npz")
    fig = plt.figure(figsize=(7, 3.5), dpi=600, facecolor="white")
    gs = fig.add_gridspec(2, 5, height_ratios=(.75, 1.25), left=.06, right=.97,
                          bottom=.1, top=.94, hspace=.55, wspace=.55)
    ax = fig.add_subplot(gs[0, 0]); ax.plot(d["pca_components"], d["pca_cumulative_variance_percent"], "o-", ms=2)
    ax.axvline(5, color=".55", ls="--"); ax.set(title="PCA", xlabel="PC", ylabel="Cumulative variance (%)"); style(ax)
    ax = fig.add_subplot(gs[0, 1]); ax.plot(d["nmf_ranks"], d["nmf_reconstruction_r2_percent"], "o-", ms=2, color="#d97706")
    ax.axvline(5, color=".55", ls="--"); ax.set(title="NMF variance explained", xlabel="NMF rank"); style(ax)
    ax = fig.add_subplot(gs[0, 2]); k=d["k_values"]
    m,e=d["kmeans_three_space_silhouette_mean"],d["kmeans_three_space_silhouette_sem"]
    n,ne=d["kmeans_three_space_temporal_null_silhouette_mean"],d["kmeans_three_space_temporal_null_silhouette_sem"]
    ax.fill_between(k,m-e,m+e,alpha=.18); ax.plot(k,m,"o-",ms=2,label="dF/F")
    ax.fill_between(k,n-ne,n+ne,color=".55",alpha=.18); ax.plot(k,n,"o-",ms=2,color=".55",label="Temporal shuffle")
    ax.set(title="K-means: mean ± SEM", xlabel="K", ylabel="Silhouette"); ax.legend(frameon=False); style(ax)
    for col, mean_key, sem_key, title in [
        (3,"kmeans_three_space_boundary_k2to10_mean","kmeans_three_space_boundary_k2to10_sem","Boundary P: K=2–10"),
        (4,"kmeans_three_space_boundary_k5_mean","kmeans_three_space_boundary_k5_sem","Boundary P: K=5"),
    ]:
        ax=fig.add_subplot(gs[0,col]); y=d["boundary_depth_um"]
        mean=d[mean_key]; sem=d[sem_key]
        ax.fill_betweenx(y,mean-sem,mean+sem,color=".45",alpha=.2,lw=0); ax.plot(mean,y,color="black")
        ax.set(title=title,xlim=(0,1),ylim=(690,90));
        if col==3: ax.set_ylabel("Depth (µm)")
        else: ax.tick_params(labelleft=False)
        style(ax)
    order=[2,3,4,6,7,8,9,10,5]
    sub=gs[1,:].subgridspec(2,5,wspace=.28,hspace=.28)
    image=None
    for pos,kval in enumerate(order):
        row=0 if pos<5 else 1; col=pos if pos<5 else pos-5
        if kval==5: col=4
        ax=fig.add_subplot(sub[row,col]); arr=d[f"kmeans_k{kval}_occupancy_ordered_motif_profiles"]
        image=ax.imshow(arr,aspect="auto",cmap="coolwarm",vmin=-2,vmax=2,extent=(-.5,arr.shape[1]-.5,690,90))
        ax.set_title(f"K={kval}",pad=1); ax.set_xticks([])
        if col==0: ax.set_ylabel("Depth (µm)")
        else: ax.tick_params(labelleft=False)
        style(ax,True)
    cax=fig.add_subplot(sub[1,4]) if False else None
    save(fig,"SupFig4_scripted"); plt.close(fig)


if __name__ == "__main__": main()

