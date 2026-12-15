from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import correlate, correlation_lags
from sklearn.decomposition import PCA


ROW_SUFFIX = "_og_downsample4_dff_f0lowpass0p001Hz_reflectionPad300s_prism_rows.npy"
META_SUFFIX = "_og_downsample4_dff_f0lowpass0p001Hz_reflectionPad300s_prism_rows_metadata.json"


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    config["data_root"] = Path(config["data_root"])
    config["output_root"] = Path(config["output_root"])
    return config


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def session_id_from_row_path(path: Path) -> str:
    if not path.name.endswith(ROW_SUFFIX):
        raise ValueError(f"Unexpected row-resolved filename: {path.name}")
    return path.name[: -len(ROW_SUFFIX)]


def available_sessions(data_root: Path) -> list[str]:
    return sorted(session_id_from_row_path(path) for path in data_root.rglob(f"*{ROW_SUFFIX}"))


def sessions_for_animals(data_root: Path, animals: list[str]) -> dict[str, list[str]]:
    available = available_sessions(data_root)
    result = {animal: [] for animal in animals}
    for session in available:
        animal = session.split("_", 1)[0]
        if animal in result:
            result[animal].append(session)
    missing = [animal for animal, sessions in result.items() if not sessions]
    if missing:
        raise FileNotFoundError(f"No row-resolved sessions in {data_root} for: {', '.join(missing)}")
    return result


def row_path(data_root: Path, session: str) -> Path:
    filename = f"{session}{ROW_SUFFIX}"
    matches = list(data_root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename} below {data_root}; found {len(matches)}")
    return matches[0]


def metadata_path(data_root: Path, session: str) -> Path:
    filename = f"{session}{META_SUFFIX}"
    matches = list(data_root.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename} below {data_root}; found {len(matches)}")
    return matches[0]


def facemap_path(data_root: Path, session: str) -> Path:
    path = data_root / "FaceMap outputs" / f"{session}_face_proc.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def validate_row_metadata(data_root: Path, session: str) -> dict:
    metadata = json.loads(metadata_path(data_root, session).read_text(encoding="utf-8"))
    if metadata.get("signal_mode") != "dff":
        raise ValueError(f"{session}: expected signal_mode='dff'")
    if float(metadata.get("reflection_pad_s", -1)) != 300.0:
        raise ValueError(f"{session}: expected 300-s reflection padding")
    if metadata.get("temporal_noise_lowpass_hz") is not None:
        raise ValueError(f"{session}: unexpected temporal noise low-pass")
    return metadata


def load_facemap(data_root: Path, session: str) -> dict:
    return np.load(facemap_path(data_root, session), allow_pickle=True).item()


def extrapolate_terminal_rows(profiles: np.ndarray, fit_rows: int = 5) -> tuple[np.ndarray, list[int]]:
    """Fill a terminal run of wholly missing depth rows using prior-five-row lines."""
    corrected = np.asarray(profiles, dtype=np.float32).copy()
    missing = np.flatnonzero(~np.isfinite(corrected).any(axis=0))
    if missing.size == 0:
        if not np.isfinite(corrected).all():
            raise ValueError("Non-terminal nonfinite values remain in depth profiles")
        return corrected, []
    expected = np.arange(missing[0], corrected.shape[1])
    if not np.array_equal(missing, expected):
        raise ValueError("Missing depth rows are not a terminal run")
    fit = np.arange(max(0, int(missing[0]) - fit_rows), int(missing[0]))
    values = corrected[:, fit].astype(np.float64)
    if fit.size < 2 or not np.isfinite(values).all():
        raise ValueError("Previous-five-row extrapolation window is invalid")
    x = fit.astype(np.float64)
    xc = x - x.mean()
    y_mean = values.mean(axis=1, keepdims=True)
    slope = ((values - y_mean) @ xc) / np.sum(xc**2)
    corrected[:, missing] = (
        y_mean + slope[:, None] * (missing[None, :] - x.mean())
    ).astype(np.float32)
    if not np.isfinite(corrected).all():
        raise ValueError("Nonfinite values remain after terminal-row extrapolation")
    return corrected, missing.tolist()


def load_depth_profiles(
    data_root: Path, session: str, row_min: int = 15, row_max: int = 114
) -> tuple[np.ndarray, list[int]]:
    validate_row_metadata(data_root, session)
    row_time = np.load(row_path(data_root, session), mmap_mode="r")
    if row_time.ndim != 2 or row_time.shape[0] <= row_max:
        raise ValueError(f"{session}: expected row x time matrix covering row {row_max}; got {row_time.shape}")
    profiles = np.asarray(row_time[row_min : row_max + 1].T, dtype=np.float32)
    return extrapolate_terminal_rows(profiles)


def load_mean_depth_signal(
    data_root: Path, session: str, row_min: int = 15, row_max: int = 114
) -> np.ndarray:
    validate_row_metadata(data_root, session)
    row_time = np.load(row_path(data_root, session), mmap_mode="r")
    if row_time.ndim != 2 or row_time.shape[0] <= row_min:
        raise ValueError(f"{session}: cannot supply physical row {row_min}; got {row_time.shape}")
    effective_max = min(row_max, int(row_time.shape[0]) - 1)
    return np.nanmean(
        np.asarray(row_time[row_min : effective_max + 1], dtype=np.float64), axis=0
    )


def animal_pca(
    data_root: Path, sessions_by_animal: dict[str, list[str]], n_components: int = 100
) -> dict[str, np.ndarray]:
    maps, ratios, frame_counts, audits = [], [], [], []
    for animal, sessions in sessions_by_animal.items():
        blocks = []
        for session in sessions:
            block, filled = load_depth_profiles(data_root, session)
            blocks.append(block)
            if filled:
                audits.append({"session": session, "matrix_columns_zero_based_filled": filled})
        values = np.concatenate(blocks, axis=0).astype(np.float64, copy=False)
        centered = values - values.mean(axis=0, keepdims=True)
        covariance = centered.T @ centered / (values.shape[0] - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[order], 0.0)
        components = eigenvectors[:, order]
        # The displayed PC1-PC5 maps in the current figure used deterministic
        # randomized sklearn PCA. Preserve those maps while retaining the exact
        # covariance eigenspectrum for the PC1-PC100 variance curve.
        displayed = PCA(n_components=5, svd_solver="randomized", random_state=0)
        displayed.fit(values)
        components[:, :5] = displayed.components_.T
        maps.append(components[:, :n_components].astype(np.float32))
        ratios.append((eigenvalues[:n_components] / eigenvalues.sum()).astype(np.float32))
        frame_counts.append(values.shape[0])
        print(f"[PCA] {animal}: {values.shape[0]} frames", flush=True)
    return {
        "animals": np.asarray(list(sessions_by_animal)),
        "components": np.stack(maps),
        "explained_variance_ratio": np.stack(ratios),
        "n_frames": np.asarray(frame_counts, dtype=np.int32),
        "extrapolation_audit": np.asarray(audits, dtype=object),
    }


def lagged_pearson(x: np.ndarray, y: np.ndarray, max_lag: int, min_count: int = 128):
    """Pearson r[x(t), y(t+lag)] with overlap-specific moments."""
    n = min(np.size(x), np.size(y))
    x = np.asarray(x, dtype=np.float64).ravel()[:n]
    y = np.asarray(y, dtype=np.float64).ravel()[:n]
    mx, my = np.isfinite(x).astype(float), np.isfinite(y).astype(float)
    xf, yf = np.where(np.isfinite(x), x, 0.0), np.where(np.isfinite(y), y, 0.0)
    kwargs = {"mode": "full", "method": "fft"}
    count = correlate(my, mx, **kwargs)
    sx, sy = correlate(my, xf, **kwargs), correlate(yf, mx, **kwargs)
    sxy = correlate(yf, xf, **kwargs)
    sx2, sy2 = correlate(my, xf * xf, **kwargs), correlate(yf * yf, mx, **kwargs)
    lags = correlation_lags(y.size, x.size, mode="full")
    keep = np.abs(lags) <= max_lag
    count, sx, sy, sxy, sx2, sy2 = [array[keep] for array in (count, sx, sy, sxy, sx2, sy2)]
    count = np.maximum(0.0, np.rint(count))
    cov = sxy - sx * sy / np.maximum(count, 1)
    vx = sx2 - sx * sx / np.maximum(count, 1)
    vy = sy2 - sy * sy / np.maximum(count, 1)
    denominator = np.sqrt(np.maximum(0.0, vx * vy))
    valid = (count >= min_count) & (denominator > np.finfo(float).eps)
    r = np.full(count.shape, np.nan)
    r[valid] = np.clip(cov[valid] / denominator[valid], -1, 1)
    return lags[keep].astype(int), r


def fisher_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    z = np.arctanh(np.clip(np.asarray(values, dtype=float), -0.999999, 0.999999))
    return np.tanh(np.nanmean(z, axis=axis))


def animal_curves(session_curves: list[np.ndarray], session_animals: list[str]):
    animals = sorted(set(session_animals))
    curves = np.stack(session_curves)
    ids = np.asarray(session_animals)
    return np.asarray(animals), np.stack([fisher_mean(curves[ids == animal]) for animal in animals])


def group_mean_sem(curves: np.ndarray):
    z = np.arctanh(np.clip(np.asarray(curves, dtype=float), -0.999999, 0.999999))
    mean = np.nanmean(z, axis=0)
    sem = np.nanstd(z, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(z), axis=0))
    return np.tanh(mean), np.tanh(mean - sem), np.tanh(mean + sem)


def configure_matplotlib() -> None:
    import matplotlib

    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 6,
        "axes.labelsize": 6,
        "axes.titlesize": 6,
        "xtick.labelsize": 5,
        "ytick.labelsize": 5,
        "axes.linewidth": 0.7,
        "svg.fonttype": "none",
    })


def clean_axis(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(length=2.5, width=0.7, pad=1.5)
