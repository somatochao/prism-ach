from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import signal


def write_row_time_matrix(movie_path: Path, row_path: Path, frame_chunk_size: int) -> tuple[int, int]:
    movie = np.load(movie_path, mmap_mode="r")
    n_frames, n_rows, _ = movie.shape
    rows = np.lib.format.open_memmap(
        row_path, mode="w+", dtype=np.float32, shape=(n_rows, n_frames)
    )
    for start in range(0, n_frames, frame_chunk_size):
        stop = min(n_frames, start + frame_chunk_size)
        block = np.asarray(movie[start:stop], dtype=np.float32)
        finite = np.isfinite(block)
        sums = np.where(finite, block, 0).sum(axis=2, dtype=np.float32)
        counts = finite.sum(axis=2)
        rows[:, start:stop] = np.divide(
            sums,
            counts,
            out=np.full_like(sums, np.nan),
            where=counts > 0,
        ).T
    rows.flush()
    return n_rows, n_frames


def interpolate_missing(traces: np.ndarray) -> np.ndarray:
    frame_index = np.arange(traces.shape[0])
    for column in range(traces.shape[1]):
        finite = np.isfinite(traces[:, column])
        if finite.all():
            continue
        if finite.sum() < 2:
            traces[:, column] = np.nan
            continue
        traces[~finite, column] = np.interp(
            frame_index[~finite], frame_index[finite], traces[finite, column]
        )
    return traces


def estimate_f0(
    traces: np.ndarray,
    sampling_rate: float,
    cutoff_hz: float,
    order: int,
    reflection_pad_seconds: float,
) -> np.ndarray:
    sos = signal.butter(order, cutoff_hz / (sampling_rate / 2), btype="lowpass", output="sos")
    pad = min(round(reflection_pad_seconds * sampling_rate), traces.shape[0] - 1)
    padded = np.pad(traces, ((pad, pad), (0, 0)), mode="reflect")
    baseline = signal.sosfiltfilt(sos, padded, axis=0, padlen=0)
    return baseline[pad : pad + traces.shape[0]].astype(np.float32)


def process_session(input_path: Path, args: argparse.Namespace) -> Path:
    session_id = input_path.name.removesuffix("_og_downsample4_raw_prism.npy")
    mask_path = input_path.with_name(f"{input_path.stem}_mask.npy")
    output_dir = (
        args.data_root
        / session_id
        / "downsample4_dff_f0lowpass0p001Hz_reflectionPad300s_prism"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"{session_id}_og_downsample4_dff_f0lowpass0p001Hz_"
        "reflectionPad300s_prism.npy"
    )
    metadata_path = output_path.with_name(f"{output_path.stem}_metadata.json")
    row_path = output_path.with_name(f"{output_path.stem}_rows.npy")
    row_metadata_path = row_path.with_name(f"{row_path.stem}_metadata.json")
    if output_path.exists() and row_path.exists() and row_metadata_path.exists() and not args.overwrite:
        return output_path
    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    if output_path.exists() and not args.overwrite:
        n_rows, n_frames = write_row_time_matrix(output_path, row_path, args.frame_chunk_size)
        row_metadata = {
            "session_id": session_id,
            "source": str(output_path),
            "output": str(row_path),
            "shape_row_time": [n_rows, n_frames],
            "signal_mode": "dff",
            "reflection_pad_s": args.reflection_pad_seconds,
            "temporal_noise_lowpass_hz": None,
            "operation": "column-wise nanmean of the pixelwise dF/F movie",
            "row_order": "prism row 0 is superficial",
        }
        row_metadata_path.write_text(json.dumps(row_metadata, indent=2), encoding="utf-8")
        return output_path

    raw = np.load(input_path, mmap_mode="r")
    mask = np.load(mask_path).astype(bool)
    if raw.ndim != 3 or raw.shape[1:] != mask.shape:
        raise ValueError(f"Movie/mask mismatch for {session_id}")
    n_frames, n_rows, n_columns = map(int, raw.shape)
    flat = raw.reshape(n_frames, -1)
    mask_pixels = np.flatnonzero(mask.ravel())

    finite_count = np.zeros(mask_pixels.size, dtype=np.int32)
    for start in range(0, n_frames, args.frame_chunk_size):
        stop = min(n_frames, start + args.frame_chunk_size)
        finite_count += np.isfinite(flat[start:stop, mask_pixels]).sum(0)
    retained = mask_pixels[finite_count >= np.ceil(args.valid_fraction * n_frames)]

    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=raw.shape,
    )
    output[:] = np.nan
    output_flat = output.reshape(n_frames, -1)
    started = time.perf_counter()
    for start in range(0, retained.size, args.pixel_chunk_size):
        stop = min(retained.size, start + args.pixel_chunk_size)
        pixels = retained[start:stop]
        fluorescence = interpolate_missing(np.asarray(flat[:, pixels], dtype=np.float32))
        baseline = estimate_f0(
            fluorescence,
            args.sampling_rate,
            args.f0_cutoff,
            args.filter_order,
            args.reflection_pad_seconds,
        )
        delta = fluorescence - baseline
        valid_baseline = np.abs(baseline) > np.finfo(np.float32).eps
        dff = np.divide(delta, baseline, out=np.full_like(delta, np.nan), where=valid_baseline)
        output_flat[:, pixels] = dff
        print(f"{session_id}: {stop}/{retained.size} pixels", flush=True)
    output.flush()

    metadata = {
        "session_id": session_id,
        "source": str(input_path),
        "mask": str(mask_path),
        "output": str(output_path),
        "shape_tyx": [n_frames, n_rows, n_columns],
        "sampling_rate_hz": args.sampling_rate,
        "f0_lowpass_hz": args.f0_cutoff,
        "filter_order": args.filter_order,
        "reflection_pad_s": args.reflection_pad_seconds,
        "signal_mode": "dff",
        "signal": "dF/F = (F - F0) / F0",
        "valid_fraction_required_for_f0": args.valid_fraction,
        "n_mask_pixels": int(mask_pixels.size),
        "n_retained_pixels": int(retained.size),
        "missing_value_handling": "linear interpolation in time for retained pixels",
        "temporal_noise_lowpass_hz": None,
        "outside_mask_value": "nan",
        "elapsed_seconds": time.perf_counter() - started,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    row_n, row_frames = write_row_time_matrix(output_path, row_path, args.frame_chunk_size)
    row_metadata = {
        "session_id": session_id,
        "source": str(output_path),
        "output": str(row_path),
        "shape_row_time": [row_n, row_frames],
        "signal_mode": "dff",
        "reflection_pad_s": args.reflection_pad_seconds,
        "temporal_noise_lowpass_hz": None,
        "operation": "column-wise nanmean of the pixelwise dF/F movie",
        "row_order": "prism row 0 is superficial",
    }
    row_metadata_path.write_text(json.dumps(row_metadata, indent=2), encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--session", action="append", default=[])
    parser.add_argument("--sampling-rate", type=float, default=15.44)
    parser.add_argument("--f0-cutoff", type=float, default=0.001)
    parser.add_argument("--filter-order", type=int, default=2)
    parser.add_argument("--reflection-pad-seconds", type=float, default=300.0)
    parser.add_argument("--valid-fraction", type=float, default=0.90)
    parser.add_argument("--pixel-chunk-size", type=int, default=512)
    parser.add_argument("--frame-chunk-size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pattern = "*_og_downsample4_raw_prism.npy"
    inputs = sorted(args.data_root.glob(f"*/downsample4_raw/{pattern}"))
    if args.session:
        requested = set(args.session)
        inputs = [path for path in inputs if path.name.split("_og_", 1)[0] in requested]
    if not inputs:
        raise FileNotFoundError(f"No {pattern} files under {args.data_root}")
    for input_path in inputs:
        print(f"saved {process_session(input_path, args)}")


if __name__ == "__main__":
    main()
