from __future__ import annotations
from pathlib import Path
import io
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(r"A:\Data\Figure 3")
OUTPUT = Path(r"A:\Figures v4.0\Figure 3")
COLORS = ("#d66b6b", "#dfb83f", "#58a65c", "#6487b8", "#8d70b3")
LABEL_COLORS = ("#d93636", "#bf8c00", "#258f37", "#306bb2", "#7336ac")

def configure():
    plt.rcdefaults(); plt.rcParams.update({"font.family":"Arial","font.size":6,
        "axes.labelsize":6,"axes.titlesize":6,"xtick.labelsize":5,"ytick.labelsize":5,
        "legend.fontsize":4,"axes.linewidth":.65,"lines.linewidth":.8,"svg.fonttype":"none"})

def load(name):
    with np.load(DATA/name,allow_pickle=True) as z: return {k:np.asarray(z[k]) for k in z.files}

def style(ax,frame=False):
    if not frame: ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(length=2,width=.65,pad=1)

def save(fig,stem,dpi=600):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for ext in ("png","svg"):
        target=OUTPUT/f"{stem}.{ext}"
        with io.BytesIO() as b:
            fig.savefig(b,format=ext,dpi=dpi,facecolor="white")
            tmp=target.with_name(target.name+".tmp");tmp.write_bytes(b.getvalue());tmp.replace(target)

def sem(a,axis=0):
    a=np.asarray(a,float);n=np.sum(np.isfinite(a),axis=axis);sd=np.nanstd(a,axis=axis,ddof=1)
    return np.divide(sd,np.sqrt(n),out=np.full_like(sd,np.nan),where=n>1)

