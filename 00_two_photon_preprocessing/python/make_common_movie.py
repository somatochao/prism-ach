from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from scipy.io import loadmat

import align_sessions as alignment

try:
    from sbxreader import sbx_memmap
except ImportError:
    sbx_memmap = None


@dataclass(frozen=True)
class Session:
    session_id: str
    animal: str
    group: str
    data_mat: Path
    sbx_path: Path


def read_manifest(path: Path) -> list[Session]:
    sessions: list[Session] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            session_id = row["session_id"].strip()
            sessions.append(
                Session(
                    session_id=session_id,
                    animal=row.get("animal", session_id.split("_", 1)[0]).strip(),
                    group=row.get("group", "").strip(),
                    data_mat=Path(row["data_mat"]),
                    sbx_path=Path(row["sbx_path"]),
                )
            )
    if not sessions:
        raise RuntimeError(f"No sessions in {path}")
    return sessions


def original_sbx(session: Session) -> Path:
    path = session.sbx_path
    if path.name.endswith("_rigid.sbx"):
        candidate = path.with_name(path.name.replace("_rigid.sbx", ".sbx"))
        if candidate.exists():
            return candidate
    if path.exists() and not path.name.endswith("_rigid.sbx"):
        return path
    candidates = [
        path.parent / f"{session.session_id}.sbx",
        path.parent.parent / session.animal / f"{session.session_id}.sbx",
        path.parent.parent / f"{session.session_id}.sbx",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Original SBX not found for {session.session_id}")


def load_geometry(data_mat: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        data = loadmat(data_mat)
        mask = np.asarray(data["mask_final"], dtype=bool)
        axis = np.asarray(data["main_axis_vector"], dtype=float).reshape(-1)
    except NotImplementedError:
        with h5py.File(data_mat, "r") as handle:
            mask = np.asarray(handle["mask_final"][()]).T.astype(bool)
            axis = np.asarray(handle["main_axis_vector"][()]).reshape(-1)
    axis = axis[:2]
    norm = np.linalg.norm(axis)
    if axis.size != 2 or not np.isfinite(norm) or norm == 0:
        raise ValueError(f"Invalid main_axis_vector in {data_mat}")
    return mask, axis / norm


def load_reference_context(
    session: Session,
    sessions_by_id: dict[str, Session],
    alignment_dir: Path,
) -> dict[str, object]:
    final_path = alignment._final_master_mask_path(alignment_dir, session.animal)
    final = np.load(final_path, allow_pickle=True)
    if str(np.asarray(final["coordinate_space"]).item()) != "reference_full":
        raise ValueError(f"Unexpected coordinate space in {final_path}")
    reference_id = str(np.asarray(final["reference_session_id"]).item())
    reference = sessions_by_id[reference_id]
    reference_alignment_path = alignment._alignment_path(alignment_dir, reference)
    reference_alignment = np.load(reference_alignment_path, allow_pickle=True)
    _, reference_axis = load_geometry(reference.data_mat)
    return {
        "mask": np.asarray(final["final_master_mask"], dtype=bool),
        "reference_id": reference_id,
        "axis": reference_axis,
        "patch_shape": tuple(map(int, reference_alignment["reference_mask"].shape)),
        "patch_origin_yx": alignment._reference_patch_origin_from_alignment(
            reference_alignment, argparse.Namespace(reference_pad_px=8)
        ),
        "final_mask_path": final_path,
        "reference_alignment_path": reference_alignment_path,
    }


def sbx_to_tyx(block: np.ndarray, channel: int, plane: int) -> np.ndarray:
    array = np.asarray(block)
    if array.ndim == 5:
        return array[:, channel, plane]
    if array.ndim == 4:
        return array[:, channel] if array.shape[1] > channel else array[:, plane]
    if array.ndim == 3:
        return array
    raise ValueError(f"Unsupported SBX array shape: {array.shape}")


def center_crop_or_pad(video: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    output = np.full((video.shape[0], *output_shape), np.nan, np.float32)
    h, w = video.shape[1:]
    oh, ow = output_shape
    src_y, src_x = max(0, (h - oh) // 2), max(0, (w - ow) // 2)
    dst_y, dst_x = max(0, (oh - h) // 2), max(0, (ow - w) // 2)
    copy_h, copy_w = min(h, oh), min(w, ow)
    output[:, dst_y : dst_y + copy_h, dst_x : dst_x + copy_w] = video[
        :, src_y : src_y + copy_h, src_x : src_x + copy_w
    ]
    return output


def rotate_to_alignment_space(
    video: np.ndarray, axis: np.ndarray, output_shape: tuple[int, int]
) -> np.ndarray:
    angle = alignment._axis_rotation_degrees(axis)
    rotated = np.stack(
        [ndimage.rotate(f, angle, reshape=True, order=1, mode="constant", cval=np.nan) for f in video]
    )
    return center_crop_or_pad(rotated, output_shape)


def reference_mapping(
    target_shape: tuple[int, int],
    reference_shape: tuple[int, int],
    reference_origin_yx: np.ndarray,
    reference_patch_shape: tuple[int, int],
    offset_xy: np.ndarray,
    rotation_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = reference_shape
    patch_h, patch_w = reference_patch_shape
    origin_y, origin_x = np.asarray(reference_origin_yx, dtype=float).reshape(-1)[:2]
    yy, xx = np.indices((height, width), dtype=np.float32)
    patch_x = xx - origin_x
    patch_y = yy - origin_y
    offset_x, offset_y = map(float, offset_xy[:2])
    if abs(rotation_deg) >= 1e-6:
        dummy = np.ones(reference_patch_shape, np.float32)
        _, rotated_mask = alignment._rotate_patch(dummy, dummy > 0, rotation_deg)
        rot_h, rot_w = rotated_mask.shape
        theta = np.deg2rad(rotation_deg)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        dx = patch_x - (patch_w - 1) / 2
        dy = patch_y - (patch_h - 1) / 2
        target_x = np.rint(offset_x + (rot_w - 1) / 2 + cos_t * dx + sin_t * dy).astype(np.int32)
        target_y = np.rint(offset_y + (rot_h - 1) / 2 - sin_t * dx + cos_t * dy).astype(np.int32)
    else:
        target_x = np.rint(patch_x + offset_x).astype(np.int32)
        target_y = np.rint(patch_y + offset_y).astype(np.int32)
    valid = (
        (target_y >= 0)
        & (target_y < target_shape[0])
        & (target_x >= 0)
        & (target_x < target_shape[1])
    )
    return target_y, target_x, valid


def map_to_reference(
    video: np.ndarray,
    target_y: np.ndarray,
    target_x: np.ndarray,
    valid: np.ndarray,
    output_shape: tuple[int, int],
) -> np.ndarray:
    output = np.full((video.shape[0], *output_shape), np.nan, np.float32)
    valid_flat = valid.ravel()
    output.reshape(video.shape[0], -1)[:, valid_flat] = video[
        :, target_y.ravel()[valid_flat], target_x.ravel()[valid_flat]
    ]
    return output


def downsample_mask(mask: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask.shape[0] // factor, mask.shape[1] // factor
    trimmed = mask[: h * factor, : w * factor]
    counts = trimmed.reshape(h, factor, w, factor).sum((1, 3)).astype(np.float32)
    return counts > (factor * factor * 0.25), counts


def downsample_movie(video: np.ndarray, factor: int, valid_counts: np.ndarray) -> np.ndarray:
    h, w = valid_counts.shape
    blocks = video[:, : h * factor, : w * factor].reshape(video.shape[0], h, factor, w, factor)
    sums = np.sum(blocks, axis=(2, 4), dtype=np.float32)
    return np.divide(
        sums,
        valid_counts[None],
        out=np.full_like(sums, np.nan),
        where=valid_counts[None] > 0,
    )


def process_session(session: Session, sessions_by_id: dict[str, Session], args: argparse.Namespace) -> Path:
    if sbx_memmap is None:
        raise ImportError("Install sbxreader before processing SBX files")
    output_dir = args.output_root / session.session_id / f"downsample{args.factor}_raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{session.session_id}_og_downsample{args.factor}_raw.npy"
    if output_path.exists() and not args.overwrite:
        return output_path

    alignment_path = alignment._alignment_path(args.alignment_dir, session)
    aligned = np.load(alignment_path, allow_pickle=True)
    context = load_reference_context(session, sessions_by_id, args.alignment_dir)
    reference_mask = np.asarray(context["mask"], bool)
    output_mask, valid_counts = downsample_mask(reference_mask, args.factor)

    movie_path = original_sbx(session)
    movie = sbx_memmap(str(movie_path))
    n_frames = int(movie.shape[0])
    first = sbx_to_tyx(movie[:1], args.channel, args.plane).astype(np.float32)
    first = first[:, args.crop_top_rows :]
    target_shape = tuple(map(int, aligned["target_frame"].shape))
    _, native_axis = load_geometry(session.data_mat)
    rotate = first.shape[1:] != target_shape
    status = str(np.asarray(aligned["status"]).item())
    mapping = None
    if status != "reference":
        rotation_deg = float(np.asarray(aligned["rotation_deg"]).item()) if "rotation_deg" in aligned else 0.0
        mapping = reference_mapping(
            target_shape,
            reference_mask.shape,
            np.asarray(context["patch_origin_yx"]),
            tuple(context["patch_shape"]),
            np.asarray(aligned["offset_xy"], np.float32),
            rotation_deg,
        )

    output = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float32, shape=(n_frames, *output_mask.shape)
    )
    started = time.perf_counter()
    for start in range(0, n_frames, args.chunk_size):
        stop = min(n_frames, start + args.chunk_size)
        block = sbx_to_tyx(movie[start:stop], args.channel, args.plane).astype(np.float32)
        block = block[:, args.crop_top_rows :]
        if rotate:
            block = rotate_to_alignment_space(block, native_axis, target_shape)
        common = center_crop_or_pad(block, reference_mask.shape) if status == "reference" else map_to_reference(
            block, *mapping, reference_mask.shape  # type: ignore[arg-type]
        )
        common[:, ~reference_mask] = 0.0
        downsampled = downsample_movie(common, args.factor, valid_counts)
        downsampled[:, ~output_mask] = np.nan
        output[start:stop] = downsampled
        print(f"{session.session_id}: {stop}/{n_frames}", flush=True)
    output.flush()

    metadata = {
        "session_id": session.session_id,
        "animal": session.animal,
        "group": session.group,
        "source_sbx_path": str(movie_path),
        "source_sbx_mode": "original",
        "alignment_path": str(alignment_path),
        "final_master_mask_path": str(context["final_mask_path"]),
        "reference_session": str(context["reference_id"]),
        "coordinate_space": "reference_full",
        "downsample_factor": args.factor,
        "channel": args.channel,
        "plane": args.plane,
        "crop_top_rows": args.crop_top_rows,
        "n_frames": n_frames,
        "common_shape": list(reference_mask.shape),
        "downsampled_shape": list(output_mask.shape),
        "outside_mask_value": "nan",
        "output": str(output_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_path.with_name(f"{output_path.stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--alignment-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--session", action="append", default=[])
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--plane", type=int, default=0)
    parser.add_argument("--crop-top-rows", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions = read_manifest(args.manifest)
    sessions_by_id = {session.session_id: session for session in sessions}
    selected = sessions if not args.session else [sessions_by_id[sid] for sid in args.session]
    for session in selected:
        print(f"saved {process_session(session, sessions_by_id, args)}")


if __name__ == "__main__":
    main()
