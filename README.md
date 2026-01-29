# Spontaneous Facial Imaging Dataset Pipeline

Fluorescence imaging and behavioral analysis pipeline for spontaneous facial movements in mice.

## Data Structure

### Input Data
- Raw fluorescence: `D:\Spontaneous\Preprocessed data\{session}_data.mat`
- Orofacial features: `D:\Spontaneous\Preprocessed data\{session}_orofacial.mat`
- ROI motion energy: `D:\Spontaneous\Preprocessed data\{session}_ROI_ME.mat`

### Output
- Combined zarr dataset: `D:\Spontaneous\ZarrDataset\combined_dataset.zarr/`
- Session manifest: `D:\Spontaneous\ZarrDataset\manifest.parquet`

## Preprocessing Pipeline

### Fluorescence (F)
1. **Baseline subtraction**: Rolling 10th percentile (60-second window)
2. **dF/F0 normalization**: (F - F0) / F0
3. **High-pass filtering**: Butterworth 0.01 Hz cutoff
4. **Z-scoring**: Per-layer standardization (mean=0, std=1)

**Output variables:**
- `F_raw`: Original fluorescence (time × layer)
- `F0`: Baseline fluorescence
- `F_dff`: ΔF/F0
- `F_proc`: Filtered dF/F0 
- `F_z`: Z-scored fluorescence

### Behavioral Data (No preprocessing)
- `orofacial`: DeepLabCut facial features (raw)
- `roi_me`: Region-of-interest motion energy (raw)

## Usage

### Generate Dataset
```bash
python build_dataset.py
```

Modify `sensor_map` dictionary in `build_dataset.py` to map mouse IDs to sensor types (GRAB or Mutant).

### Load Data
```python
import xarray as xr
import pandas as pd

# Load combined dataset
ds = xr.open_zarr("D:/Spontaneous/ZarrDataset/combined_dataset.zarr")

# Access fluorescence
f_z = ds["F_z"].compute()  # (session, time, layer)

# Load session metadata
manifest = pd.read_parquet("D:/Spontaneous/ZarrDataset/manifest.parquet")
```

## Dataset Info
- **48 sessions** across 16 mice
- **~32,464 time points** per session @ 15.44 fps (~35 min)
- **5-6 cortical layers**
- Sensor types: GRAB (12 mice) and Mutant (4 mice)

## File Descriptions

- `build_dataset.py`: Main pipeline - loads .mat files, preprocesses fluorescence, concatenates into zarr
- `Notebook.ipynb`: Exploratory analysis and validation

## Requirements

```
numpy>=1.26
pandas>=2.2
scipy
xarray>=2025.12.0
zarr>=3.1.5
h5py
scikit-image (optional, for advanced analysis)
```

Install with:
```bash
pip install xarray zarr h5py scipy
```
