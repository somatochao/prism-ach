# build_dataset.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import pandas as pd

import scipy.io as sio
from scipy import ndimage, signal
import xarray as xr
import zarr
import h5py

SESSION_RE = re.compile(r"^(?P<session>.+)_(data|orofacial|ROI_ME)\.mat$")
FS_FLUOR = 15.44  # consistent sampling rate in fps

# ---------------- I/O helpers ----------------
def load_matfile(filepath: Path):
    """Load .mat file, handling both v7.2 and v7.3 formats."""
    filepath = Path(filepath)
    try:
        # Try standard scipy approach (v7.2)
        return sio.loadmat(filepath, simplify_cells=True)
    except NotImplementedError:
        # Fall back to h5py for v7.3 format
        def _recursively_load_h5(h5group):
            """Recursively load h5 group into dict."""
            data = {}
            for key in h5group.keys():
                item = h5group[key]
                if isinstance(item, h5py.Dataset):
                    data[key] = np.array(item[()])
                elif isinstance(item, h5py.Group):
                    data[key] = _recursively_load_h5(item)
            return data
        
        with h5py.File(filepath, 'r') as f:
            return _recursively_load_h5(f)

# ---------------- Fluor preprocessing ----------------
@dataclass
class FluorPreprocConfig:
    baseline_window_s: float = 60.0
    baseline_percentile: float = 10.0
    highpass_hz: float = 0.01        # set None to disable
    lowpass_hz: float | None = None  # e.g., 6-12 Hz if you want
    filt_order: int = 2

def rolling_percentile_baseline(F_tl: np.ndarray, fs: float, window_s: float, prct: float):
    win = max(3, int(round(window_s * fs)))
    # percentile_filter runs along time; keep layers independent via size=(win,1)
    F0 = ndimage.percentile_filter(F_tl, percentile=prct, size=(win, 1), mode="nearest")
    # avoid divide-by-zero
    eps = np.finfo(np.float64).eps
    F0 = np.maximum(F0, eps)
    return F0

def butter_sos(fs: float, highpass_hz=None, lowpass_hz=None, order=2):
    nyq = 0.5 * fs
    if highpass_hz and lowpass_hz:
        wn = [highpass_hz / nyq, lowpass_hz / nyq]
        return signal.butter(order, wn, btype="bandpass", output="sos")
    if highpass_hz:
        return signal.butter(order, highpass_hz / nyq, btype="highpass", output="sos")
    if lowpass_hz:
        return signal.butter(order, lowpass_hz / nyq, btype="lowpass", output="sos")
    return None

def preprocess_fluor(F_layers, fs: float, cfg: FluorPreprocConfig):
    F = np.asarray(F_layers, dtype=np.float64)  # (time, layer)
    F0 = rolling_percentile_baseline(F, fs, cfg.baseline_window_s, cfg.baseline_percentile)
    F_dff = (F - F0) / F0

    sos = butter_sos(fs, cfg.highpass_hz, cfg.lowpass_hz, cfg.filt_order)
    if sos is not None:
        # filter each layer (axis=0 is time); padlen=0 avoids padding errors on short signals
        F_filt = signal.sosfiltfilt(sos, F_dff, axis=0, padlen=0)
    else:
        F_filt = F_dff

    # z-score per layer
    mu = np.nanmean(F_filt, axis=0, keepdims=True)
    sd = np.nanstd(F_filt, axis=0, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    F_z = (F_filt - mu) / sd

    return {
        "F_raw": F,
        "F0": F0,
        "F_dff": F_dff,
        "F_proc": F_filt,  # filtered+detrended version
        "F_z": F_z,
    }

# ---------------- Session building ----------------
def build_session_dataset(session_id: str, data_path: Path, orof_path: Path, roi_path: Path,
                          sensor_type: str, out_zarr: Path,
                          cfg: FluorPreprocConfig,
                          fs_fluor_default: float | None = None,
                          fs_beh_default: float | None = None):

    d_data = load_matfile(data_path)
    d_orof = load_matfile(orof_path)
    d_roi  = load_matfile(roi_path)

    F_layers = d_data["F_layers"]
    # F_layers comes in as (layers, time), transpose to (time, layers)
    if F_layers.shape[0] < F_layers.shape[1]:
        F_layers = F_layers.T
    fs_fluor = FS_FLUOR

    fluor = preprocess_fluor(F_layers, fs_fluor, cfg)
    T, L = fluor["F_raw"].shape
    time = np.arange(T) / fs_fluor

    orofacial = np.asarray(d_orof["orofacial"], dtype=np.float64)
    # ROI ME
    results = d_roi["results"]
    roi_me = np.asarray(results["motionEnergy"], dtype=np.float64)
    roi_me_z = np.asarray(results.get("motionEnergyZ"), dtype=np.float64) if "motionEnergyZ" in results else None

    ds = xr.Dataset(
        data_vars=dict(
            F_raw=(("time", "layer"), fluor["F_raw"]),
            F0=(("time", "layer"), fluor["F0"]),
            F_dff=(("time", "layer"), fluor["F_dff"]),
            F_proc=(("time", "layer"), fluor["F_proc"]),
            F_z=(("time", "layer"), fluor["F_z"]),
            orofacial=(("time_beh", "feat"), orofacial),
            roi_me=(("time_beh_roi", "roi"), roi_me),
        ),
        coords=dict(
            time=time,
            layer=np.arange(L),
            time_beh=np.arange(orofacial.shape[0]) / (fs_beh_default or 1.0),
            feat=np.arange(orofacial.shape[1]),
            time_beh_roi=np.arange(roi_me.shape[0]) / (fs_beh_default or 1.0),
            roi=np.arange(roi_me.shape[1]),
        ),
        attrs=dict(
            session_id=session_id,
            mouse_id=session_id.split("_")[0],
            sensor_type=sensor_type,
            fs_fluor=float(fs_fluor),
            fs_beh=float(fs_beh_default) if fs_beh_default else None,
            source_files=dict(data=str(data_path), orofacial=str(orof_path), roi=str(roi_path)),
        )
    )
    if roi_me_z is not None:
        ds["roi_me_z"] = (("time_beh_roi", "roi"), roi_me_z)

    # Don't store session-specific attributes (will be preserved in coordinates)
    # Individual session attributes are redundant and cause issues during concatenation

    out_zarr.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(out_zarr, mode="w")
    return ds

def discover_sessions(root: Path):
    files = list(root.glob("*.mat"))
    sessions = {}
    for f in files:
        m = SESSION_RE.match(f.name)
        if not m:
            continue
        sid = m.group("session")
        sessions.setdefault(sid, {})[f.name.split("_")[-1].replace(".mat","")] = f
    # normalize keys to expected names
    out = {}
    for sid, parts in sessions.items():
        # parts keys end up like "data", "orofacial", "ROI", "ME" depending on split;
        # safer: directly look up by suffix:
        d = root / f"{sid}_data.mat"
        o = root / f"{sid}_orofacial.mat"
        r = root / f"{sid}_ROI_ME.mat"
        if d.exists() and o.exists() and r.exists():
            out[sid] = (d, o, r)
    return out

def build_all(root_dir: str, out_dir: str, sensor_map: dict[str, str],
              cfg: FluorPreprocConfig,
              fs_fluor_default: float | None = None,
              fs_beh_default: float | None = None):

    root = Path(root_dir)
    outroot = Path(out_dir)
    sess = discover_sessions(root)

    datasets = []
    rows = []
    for sid, (d, o, r) in sorted(sess.items()):
        mouse = sid.split("_")[0]
        sensor = sensor_map[mouse]  # must exist

        # Create temporary zarr path (won't actually save individual sessions)
        out_zarr = outroot / "temp" / f"{sid}.zarr"

        ds = build_session_dataset(
            sid, d, o, r,
            sensor_type=sensor,
            out_zarr=out_zarr,
            cfg=cfg,
            fs_fluor_default=fs_fluor_default,
            fs_beh_default=fs_beh_default,
        )
        datasets.append(ds)
        rows.append(dict(
            mouse_id=mouse,
            session_id=sid,
            sensor_type=sensor,
            T=int(ds.sizes["time"]),
            L=int(ds.sizes["layer"]),
            beh_T=int(ds.sizes["time_beh"]),
        ))

    # Concatenate all datasets along a new "session" dimension
    ds_combined = xr.concat(datasets, dim="session")
    ds_combined = ds_combined.assign_coords(
        session=("session", [row["session_id"] for row in rows])
    )

    # Set global dataset attributes (not session-specific)
    ds_combined.attrs.update(dict(
        description="Combined fluorescence and behavioral dataset across 48 spontaneous sessions",
        n_sessions=len(datasets),
        sensor_types=list(set(row["sensor_type"] for row in rows)),
        mouse_ids=list(set(row["mouse_id"] for row in rows)),
        fs_fluor=FS_FLUOR,
        preprocessing=dict(
            baseline_window_s=215.14,  # FluorPreprocConfig default
            baseline_percentile=10.0,
            highpass_hz=0.01,
            lowpass_hz=None,
            filt_order=2,
        )
    ))

    # Save combined dataset
    outroot.mkdir(parents=True, exist_ok=True)
    combined_zarr = outroot / "combined_dataset.zarr"
    ds_combined.to_zarr(combined_zarr, mode="w")

    # Save manifest
    manifest = pd.DataFrame(rows)
    manifest_path = outroot / "manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)
    
    return combined_zarr

if __name__ == "__main__":
    # YOU fill this in once:
    sensor_map = {
        "1402": "GRAB",
        "1403": "GRAB",
        "1404": "GRAB",
        "1406": "GRAB",
        "1419": "GRAB",
        "1420": "GRAB",
        "1423": "Mutant",
        "1424": "Mutant",
        "1434": "GRAB",
        "1435": "Mutant",
        "1436": "GRAB",
        "1437": "Mutant",
        "1450": "GRAB",
        "1451": "GRAB",
        "1453": "GRAB",
        "1454": "Mutant"
    }

    cfg = FluorPreprocConfig(
        baseline_window_s=60.0,
        baseline_percentile=10.0,
        highpass_hz=0.01,
        lowpass_hz=None,
        filt_order=2,
    )

    build_all(
        root_dir=r"D:\Spontaneous\Preprocessed data",
        out_dir=r"D:\Spontaneous\ZarrDataset",
        sensor_map=sensor_map,
        cfg=cfg,
        fs_fluor_default=None,  # set if your .mat don’t store fs
        fs_beh_default=None,    # set if you know behavior fps
    )
