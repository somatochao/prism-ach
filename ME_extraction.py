import os
import numpy as np
import h5py
from scipy.io import savemat
import matplotlib.pyplot as plt

folder = r"D:\Spont facial tracking"
suffix = "_faceDLC_resnet50_FaceTrackingJun12shuffle1_100000_filtered.h5"

# Find all matching files
files = [f for f in os.listdir(folder) if f.endswith(suffix)]

if len(files) == 0:
    raise RuntimeError("No matching .h5 files found.")

for fname_h5 in files:

    h5_path = os.path.join(folder, fname_h5)
    fname = fname_h5.replace(suffix, "")

    # --- Load DLC data ---
    with h5py.File(h5_path, "r") as f:
        data = f["df_with_missing"]["table"]

        values = data["values_block_0"][:]   # shape: (coords, frames)
        index  = data["index"][:]             # frame index

    n_frames = index.shape[0]

    # --- Allocate arrays ---
    pupil   = np.zeros(n_frames - 1)
    saccade = np.zeros(n_frames - 1)
    jaw     = np.zeros(n_frames - 1)
    nose    = np.zeros(n_frames - 1)
    w1      = np.zeros(n_frames - 1)
    w2      = np.zeros(n_frames - 1)
    w3      = np.zeros(n_frames - 1)
    w4      = np.zeros(n_frames - 1)

    # --- Main loop ---
    for i in range(1, n_frames):

        # pupil diameter
        d1 = np.hypot(values[i,18] - values[i,24],
                      values[i,19] - values[i,25])

        d2 = np.hypot(values[i,21] - values[i,27],
                      values[i,22] - values[i,28])
        
        pupil[i-1] = (d1 + d2) / 2

        # saccade
        x = np.mean(values[i, [18, 24, 21, 27]])
        y = np.mean(values[i, [19, 25, 22, 28]])
        x0 = np.mean(values[i-1, [18, 24, 21, 27]])
        y0 = np.mean(values[i-1, [19, 25, 22, 28]])

        saccade[i-1] = np.hypot(x - x0, y - y0)

        # nose
        nose[i-1] = np.hypot(values[i,0] - values[i-1,0],
                             values[i,1] - values[i-1,1])

        # jaw
        jaw[i-1] = np.hypot(values[i,3] - values[i-1,3],
                            values[i,4] - values[i-1,4])

        # whiskers
        w1[i-1] = np.hypot(values[i,6]  - values[i-1,6],
                           values[i,7]  - values[i-1,7])
        w2[i-1] = np.hypot(values[i,9]  - values[i-1,9],
                           values[i,10]  - values[i-1,10])
        w3[i-1] = np.hypot(values[i,12]  - values[i-1,12],
                           values[i,13] - values[i-1,13])
        w4[i-1] = np.hypot(values[i,15] - values[i-1,15],
                           values[i,16] - values[i-1,16])

    # --- Combine ---
    orofacial = np.column_stack([pupil, saccade, jaw, nose, w1, w2, w3, w4])

    # --- Save MATLAB-compatible file ---
    outfolder = r"D:\Spontaneous"
    out_path = os.path.join(outfolder, f"{fname}_orofacial.mat")
    savemat(out_path, {"orofacial": orofacial})

    print(f"Saved: {out_path}")
