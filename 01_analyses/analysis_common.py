"""Shared data alignment utilities for the publication analyses.

All paths point to the released files in ``A:\Data``.  A snapshot is the mean
of 15 consecutive imaging/behavior frames.  Depth rows 15--114 (90--684 um at
6 um/row; displayed extent through 690 um) are retained.  Missing depth values
are filled by linear extrapolation from the preceding five finite rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np


DATA = Path(r"A:\Data")
FIG2 = DATA / "Figure 2"
FIG3 = DATA / "Figure 3"
FIG4 = DATA / "Figure 4"
DFF_ROOT = DATA / "dff time series"
FACEMAP_ROOT = DATA / "FaceMap outputs"
PROFILES = FIG2 / "Fig2_clustering_profiles.npy"
INDEX = FIG2 / "Fig2_clustering_index.npz"
CLUSTERING = FIG2 / "Fig2_clustering_recomputed.npz"
FROZEN_FIG3 = FIG3 / "Fig3_plot_data.npz"

FPS = 15.44
SNAPSHOT_FRAMES = 15
SNAPSHOT_SECONDS = SNAPSHOT_FRAMES / FPS
ROW_MIN = 15
ROW_MAX_EXCLUSIVE = 115
ROW_SPACING_UM = 6.0
DEPTHS_UM = np.arange(ROW_MIN, ROW_MAX_EXCLUSIVE) * ROW_SPACING_UM
MIN_RUN = 3
MAX_RUN = 20
EDGE_SNAPSHOTS = 3
MOTIF_COUNT = 5


@dataclass(frozen=True)
class Run:
    start: int
    stop: int
    label: int
    session: int
    animal: str

    @property
    def length(self) -> int:
        return self.stop - self.start


def finite_zscore(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    values = np.asarray(values, float)
    mean = np.nanmean(values, axis=axis, keepdims=True)
    scale = np.nanstd(values, axis=axis, keepdims=True)
    return np.divide(values - mean, scale, out=np.full_like(values, np.nan),
                     where=np.isfinite(scale) & (scale > 1e-12))


def sem(values: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.asarray(values, float)
    n = np.sum(np.isfinite(values), axis=axis)
    sd = np.nanstd(values, axis=axis, ddof=1)
    return np.divide(sd, np.sqrt(n), out=np.full_like(sd, np.nan), where=n > 1)


def load_index(path: Path = INDEX) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as saved:
        return {key: np.asarray(saved[key]) for key in saved.files}


def load_solution(path: Path = CLUSTERING, k: int = 5) -> dict[str, np.ndarray]:
    """Load occupancy-ordered K-means labels, with a frozen-data fallback."""
    index = load_index()
    sessions = np.asarray(index["snapshot_session_index"], int)
    session_ids = np.asarray(index["session_ids"]).astype(str)
    session_animals = np.asarray(index["animal_ids"]).astype(str)
    animals = session_animals[sessions]
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            k_values = np.asarray(saved["k_values"], int)
            column = int(np.flatnonzero(k_values == int(k))[0])
            labels = np.asarray(saved["actual_pc1_5_display_labels_by_k"][:, column], int)
            mean = np.asarray(saved["actual_pca_mean"], float)
            components = np.asarray(saved["actual_pca_components"], float)
    else:
        if int(k) != 5:
            raise FileNotFoundError(
                f"{path} is required for K={k}; run run_clustering.py first"
            )
        with np.load(FROZEN_FIG3, allow_pickle=False) as saved:
            labels = np.asarray(saved["labels"], int)
        matrix = np.load(PROFILES, mmap_mode="r")
        from sklearn.decomposition import PCA
        pca = PCA(n_components=20, svd_solver="full").fit(matrix)
        mean, components = pca.mean_, pca.components_
    if labels.size != sessions.size:
        raise ValueError("Clustering labels and released index differ in length")
    return {
        "labels": labels,
        "sessions": sessions,
        "animals": animals,
        "session_ids": session_ids,
        "session_animals": session_animals,
        "per_session_counts": np.asarray(index["per_session_n_snapshots"], int),
        "pca_mean": mean,
        "pca_components": components,
    }


def pca_scores(solution: dict[str, np.ndarray], n_components: int = 5) -> np.ndarray:
    matrix = np.load(PROFILES, mmap_mode="r")
    return (
        (np.asarray(matrix, np.float32) - solution["pca_mean"])
        @ solution["pca_components"][:n_components].T
    ).astype(np.float32)


def find_runs(labels: np.ndarray, sessions: np.ndarray, animals: np.ndarray) -> list[Run]:
    labels, sessions, animals = np.asarray(labels), np.asarray(sessions), np.asarray(animals)
    boundaries = (
        (labels[1:] != labels[:-1])
        | (sessions[1:] != sessions[:-1])
        | (animals[1:] != animals[:-1])
    )
    starts = np.r_[0, np.flatnonzero(boundaries) + 1]
    stops = np.r_[starts[1:], labels.size]
    return [Run(int(a), int(b), int(labels[a]), int(sessions[a]), str(animals[a]))
            for a, b in zip(starts, stops)]


def eligible_transitions(solution: dict[str, np.ndarray], minimum: int = MIN_RUN,
                         maximum: int = MAX_RUN) -> list[tuple[Run, Run]]:
    runs = find_runs(solution["labels"], solution["sessions"], solution["animals"])
    return [(source, target) for source, target in zip(runs[:-1], runs[1:])
            if source.session == target.session and source.animal == target.animal
            and minimum <= source.length <= maximum
            and minimum <= target.length <= maximum]


def previous_five_row_extrapolation(matrix: np.ndarray) -> np.ndarray:
    """Fill missing depth values from a line fit to up to five prior rows."""
    output = np.asarray(matrix, np.float32).copy()
    if output.ndim != 2:
        raise ValueError("Expected snapshots x depth rows")
    depth = np.arange(output.shape[1], dtype=float)
    for row in range(output.shape[1]):
        missing = ~np.isfinite(output[:, row])
        if not np.any(missing):
            continue
        candidates = np.arange(max(0, row - 5), row)
        for snapshot in np.flatnonzero(missing):
            finite = candidates[np.isfinite(output[snapshot, candidates])]
            if finite.size >= 2:
                slope, intercept = np.polyfit(depth[finite], output[snapshot, finite], 1)
                output[snapshot, row] = slope * row + intercept
    return output


def dff_path(session_id: str) -> Path:
    return DFF_ROOT / (
        f"{session_id}_og_downsample4_dff_f0lowpass0p001Hz_"
        "reflectionPad300s_prism_rows.npy"
    )


def snapshot_mean_rows(session_id: str, expected: int) -> np.ndarray:
    rows = np.load(dff_path(session_id), mmap_mode="r")
    frames = min(rows.shape[1] // SNAPSHOT_FRAMES, int(expected)) * SNAPSHOT_FRAMES
    selected = np.asarray(rows[ROW_MIN:ROW_MAX_EXCLUSIVE, :frames], np.float32)
    with np.errstate(invalid="ignore"):
        snapshots = np.nanmean(
            selected.reshape(100, frames // SNAPSHOT_FRAMES, SNAPSHOT_FRAMES), axis=2
        ).T
    if snapshots.shape[0] != expected:
        raise ValueError(f"{session_id}: expected {expected} snapshots, found {snapshots.shape[0]}")
    return previous_five_row_extrapolation(snapshots)


def pooled_raw_dff(solution: dict[str, np.ndarray]) -> np.ndarray:
    return np.vstack([
        snapshot_mean_rows(session, count)
        for session, count in zip(solution["session_ids"], solution["per_session_counts"])
    ]).astype(np.float32)


def _largest_vector(value: object) -> np.ndarray | None:
    values = value if isinstance(value, (list, tuple)) else [value]
    candidates = []
    for item in values:
        try:
            array = np.asarray(item, float).squeeze()
        except (TypeError, ValueError):
            continue
        if array.ndim == 1 and array.size > 1:
            candidates.append(array)
    return max(candidates, key=lambda array: array.size) if candidates else None


def _motion_pc1(proc: dict) -> np.ndarray:
    raw = proc.get("motSVD", [])
    matrices = raw if isinstance(raw, list) else [raw]
    candidates = [np.asarray(value, float) for value in matrices
                  if np.asarray(value).ndim == 2 and np.asarray(value).size]
    if not candidates:
        raise ValueError("No Facemap motion-SVD matrix")
    return max(candidates, key=lambda value: value.size)[:, 0]


def _pupil(proc: dict) -> np.ndarray:
    raw = proc.get("pupil", [])
    records = [raw] if isinstance(raw, dict) else [v for v in raw if isinstance(v, dict)]
    for record in records:
        for key in ("area_smooth", "area", "diameter_smooth", "diameter"):
            if key in record:
                return np.asarray(record[key], float).reshape(-1)
    for key in ("pupil_area_smooth", "pupil_area", "pupil_trace", "pupil_diameter"):
        if key in proc:
            return np.asarray(proc[key], float).reshape(-1)
    raise ValueError("No Facemap pupil trace")


def frame_behavior(session_id: str) -> tuple[np.ndarray, np.ndarray]:
    proc = np.load(FACEMAP_ROOT / f"{session_id}_face_proc.npy", allow_pickle=True).item()
    facial = _motion_pc1(proc)
    motion = _largest_vector(proc.get("motion"))
    if motion is not None:
        n = min(facial.size, motion.size)
        valid = np.isfinite(facial[:n]) & np.isfinite(motion[:n])
        if valid.sum() > 2 and np.corrcoef(facial[:n][valid], motion[:n][valid])[0, 1] < 0:
            facial = -facial
    try:
        pupil = finite_zscore(_pupil(proc))
    except ValueError:
        # One released session has no tracked pupil ROI.  Preserve its facial
        # data and alignment, while downstream joint-behavior analyses omit
        # its non-finite pupil observations.
        pupil = np.full(facial.size, np.nan, dtype=float)
    return finite_zscore(facial), pupil


def snapshot_behavior(solution: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    facial_all, pupil_all = [], []
    for session, expected in zip(solution["session_ids"], solution["per_session_counts"]):
        facial, pupil = frame_behavior(str(session))
        frames = int(expected) * SNAPSHOT_FRAMES
        if min(facial.size, pupil.size) < frames:
            raise ValueError(f"{session}: behavior shorter than fluorescence snapshots")
        facial_all.append(np.nanmean(facial[:frames].reshape(expected, SNAPSHOT_FRAMES), axis=1))
        pupil_all.append(np.nanmean(pupil[:frames].reshape(expected, SNAPSHOT_FRAMES), axis=1))
    return np.concatenate(facial_all), np.concatenate(pupil_all)


def save_npz_json(path: Path, arrays: dict[str, object], metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: np.asarray(value) for key, value in arrays.items()})
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
