"""
Correct DLC behavioral outliers using IQR detection + linear interpolation.
Works with xarray zarr data structure.
Does NOT modify original zarr — returns corrected arrays.
"""

import numpy as np
import pandas as pd
import xarray as xr


def detect_outliers_iqr(x, multiplier=1.5):
    """
    Detect outliers using interquartile range method.
    
    Parameters
    ----------
    x : array-like
        1D array of values
    multiplier : float, default 1.5
        IQR multiplier (1.5 is standard, higher = more lenient)
    
    Returns
    -------
    mask : bool array
        True where values are outliers
    """
    Q1 = np.nanpercentile(x, 25)
    Q3 = np.nanpercentile(x, 75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    return (x < lower_bound) | (x > upper_bound)


def interpolate_outliers(x):
    """
    Replace outliers with NaN and linearly interpolate.
    
    Parameters
    ----------
    x : array-like
        1D array of values (may contain NaN)
    
    Returns
    -------
    corrected : array
        Interpolated array (no outliers, no NaN)
    """
    x_copy = x.astype(float).copy()
    # Mark outliers as NaN
    outlier_mask = detect_outliers_iqr(x_copy)
    x_copy[outlier_mask] = np.nan
    # Interpolate
    s = pd.Series(x_copy)
    return s.interpolate(method='linear').values


def correct_dlc_features(dlc_array, features_to_correct=None):
    """
    Correct DLC behavioral data (multiple sessions and features).
    
    Parameters
    ----------
    dlc_array : array, shape (n_sessions, n_frames, n_features)
        Raw DLC tracking data
    features_to_correct : list of int, optional
        Feature indices to correct. If None, correct all.
    
    Returns
    -------
    corrected : array, same shape as dlc_array
        Corrected DLC data with outliers interpolated
    outlier_counts : dict
        Number of outliers detected per feature
    """
    corrected = dlc_array.copy()
    outlier_counts = {}
    
    n_features = dlc_array.shape[2]
    if features_to_correct is None:
        features_to_correct = range(n_features)
    
    for feat in features_to_correct:
        n_outliers = 0
        for sess in range(dlc_array.shape[0]):
            x = dlc_array[sess, :, feat]
            outlier_mask = detect_outliers_iqr(x)
            n_outliers += np.sum(outlier_mask)
            corrected[sess, :, feat] = interpolate_outliers(x)
        
        outlier_counts[feat] = n_outliers
    
    return corrected, outlier_counts


def main():
    """Load zarr, correct orofacial (DLC), return corrected arrays (no modification to zarr)."""
    
    # Load data structure
    ds = xr.open_zarr("D:/Spontaneous/ZarrDataset/combined_dataset.zarr")
    orofacial_raw = ds['orofacial'].values  # shape: (48, 32468, 8)
    
    print(f"Loaded orofacial (DLC) data: {orofacial_raw.shape}")
    print(f"Features: {orofacial_raw.shape[2]}")
    
    # Correct all features
    orofacial_corrected, outlier_summary = correct_dlc_features(orofacial_raw)
    
    print("\nOutliers detected and corrected:")
    feature_names = ['Ppupil', 'Saccade', 'Jaw', 'Nose', 'W1', 'W2', 'W3', 'W4']
    for feat_idx, n_outliers in outlier_summary.items():
        fname = feature_names[feat_idx] if feat_idx < len(feature_names) else f"feat_{feat_idx}"
        pct = 100 * n_outliers / (orofacial_raw.shape[0] * orofacial_raw.shape[1])
        print(f"  {fname:10s}: {n_outliers:6d} outliers ({pct:.3f}%)")
    
    print(f"\nCorrected orofacial shape: {orofacial_corrected.shape}")
    print("✓ Data structure NOT modified")
    print("✓ Return corrected arrays to notebook for further analysis")
    
    return orofacial_corrected, outlier_summary


if __name__ == "__main__":
    dlc_corrected, outlier_summary = main()
