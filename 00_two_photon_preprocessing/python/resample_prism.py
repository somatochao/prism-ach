from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import align_sessions as alignment
import make_common_movie as common


def process_session(
    session: common.Session,
    sessions_by_id: dict[str, common.Session],
    args: argparse.Namespace,
) -> Path:
    raw_dir = args.data_root / session.session_id / f"downsample{args.factor}_raw"
    input_path = raw_dir / f"{session.session_id}_og_downsample{args.factor}_raw.npy"
    output_path = raw_dir / f"{session.session_id}_og_downsample{args.factor}_raw_prism.npy"
    mask_path = output_path.with_name(f"{output_path.stem}_mask.npy")
    grid_path = output_path.with_name(f"{output_path.stem}_grid.npz")
    metadata_path = output_path.with_name(f"{output_path.stem}_metadata.json")
    if output_path.exists() and mask_path.exists() and not args.overwrite:
        return output_path
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    context = common.load_reference_context(session, sessions_by_id, args.alignment_dir)
    reference_mask = np.asarray(context["mask"], dtype=bool)
    downsampled_mask, _ = common.downsample_mask(reference_mask, args.factor)
    axis = np.asarray(context["axis"], dtype=float)
    xq, yq, inside = alignment._build_prism_grid(downsampled_mask, axis)

    movie = np.load(input_path, mmap_mode="r")
    if movie.shape[1:] != downsampled_mask.shape:
        raise ValueError(f"Movie/mask mismatch: {movie.shape[1:]} vs {downsampled_mask.shape}")
    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(movie.shape[0], *inside.shape),
    )
    started = time.perf_counter()
    for start in range(0, movie.shape[0], args.chunk_size):
        stop = min(movie.shape[0], start + args.chunk_size)
        block = np.empty((stop - start, *inside.shape), dtype=np.float32)
        for index, frame in enumerate(movie[start:stop]):
            values = ndimage.map_coordinates(
                np.asarray(frame, dtype=np.float32),
                [yq, xq],
                order=1,
                mode="constant",
                cval=np.nan,
                prefilter=False,
            ).astype(np.float32)
            values[~inside] = np.nan
            block[index] = values
        output[start:stop] = block
        print(f"{session.session_id}: {stop}/{movie.shape[0]}", flush=True)
    output.flush()

    np.save(mask_path, inside)
    np.savez_compressed(
        grid_path,
        xq=xq.astype(np.float32),
        yq=yq.astype(np.float32),
        inside=inside,
        axis_xy=axis.astype(np.float32),
    )
    metadata = {
        "session_id": session.session_id,
        "source": str(input_path),
        "output": str(output_path),
        "mask": str(mask_path),
        "grid": str(grid_path),
        "source_coordinate_space": "reference_full",
        "coordinate_space": "prism_aligned",
        "interpolation": "bilinear",
        "scipy_order": 1,
        "row_order": "row 0 is superficial",
        "outside_mask_value": "nan",
        "downsample_factor": args.factor,
        "shape_tyx": list(map(int, output.shape)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--alignment-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--session", action="append", default=[])
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions = common.read_manifest(args.manifest)
    sessions_by_id = {session.session_id: session for session in sessions}
    selected = sessions if not args.session else [sessions_by_id[sid] for sid in args.session]
    for session in selected:
        print(f"saved {process_session(session, sessions_by_id, args)}")


if __name__ == "__main__":
    main()
