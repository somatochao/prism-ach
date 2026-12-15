from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button
from scipy import ndimage
from scipy.io import loadmat

try:
    from sbxreader import sbx_memmap
except Exception:  # pragma: no cover
    sbx_memmap = None


DATASETS: dict[str, dict[str, object]] = {}

SESSION_RE = re.compile(r"^(\d{4})_(\d{4})_(\d{3})$")
MUTANT_ANIMALS: set[str] = set()


@dataclass
class SessionRow:
    session_id: str
    animal: str
    date: str
    run: str
    dataset: str
    dataset_label: str
    type_order: int
    data_mat: Path
    sbx_path: Path
    group: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Interactive GUI for longitudinal FOV landmark matching. For each animal, "
            "the script chooses the mask with the longest projection on the rotation axis, "
            "then lets the user drag that reference masked average onto each unmasked session average."
        )
    )
    p.add_argument("--dataset-config", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--out-stem", type=str, default="longitudinal_session_landmark_manual_3000")
    p.add_argument("--n-average-frames", type=int, default=3000)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--channel", type=int, default=0, help="Zero-based SBX channel used for structural landmark averages.")
    p.add_argument("--plane", type=int, default=0)
    p.add_argument("--crop-top-rows", type=int, default=5)
    p.add_argument("--align-axis", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--overwrite", action="store_true", help="Revisit sessions with existing accepted alignment files.")
    p.add_argument("--animal-id", action="append", default=None)
    p.add_argument("--session-id", action="append", default=None)
    p.add_argument("--reference-session-id", type=str, default=None, help="Optional fixed reference session for the selected animal.")
    p.add_argument("--max-sessions-per-animal", type=int, default=0, help="0 keeps all sessions.")
    p.add_argument("--reference-pad-px", type=int, default=8)
    p.add_argument("--initial-offset-x", type=float, default=0.0)
    p.add_argument("--initial-offset-y", type=float, default=0.0)
    p.add_argument("--initial-rotation-deg", type=float, default=0.0)
    p.add_argument("--rotation-step-deg", type=float, default=2.0)
    p.add_argument("--rotation-fine-step-deg", type=float, default=0.25)
    p.add_argument("--overlay-alpha", type=float, default=0.5)
    p.add_argument("--gui-display-percentiles", type=float, nargs=2, default=[1.0, 99.5], help="GUI-only contrast stretch for display; saved arrays remain min-max normalized.")
    p.add_argument("--fig-width-in", type=float, default=7.5)
    p.add_argument("--fig-height-in", type=float, default=6.5)
    p.add_argument("--edit-master-mask", action=argparse.BooleanOptionalAction, default=True, help="Open final animal master-mask editor after session alignment.")
    p.add_argument("--master-axis-step-px", type=int, default=2, help="Expansion step along the rotation axis in the master-mask editor.")
    p.add_argument("--master-perp-step-px", type=int, default=2, help="Expansion step along the axis-orthogonal direction in the master-mask editor.")
    p.add_argument("--master-brush-radius-px", type=int, default=6, help="Brush radius for direct edge editing in the master-mask editor.")
    p.add_argument("--master-smooth-radius-px", type=int, default=3, help="Cleanup radius for smoothing brushed final master masks.")
    p.add_argument("--master-close-px", type=int, default=2, help="Binary closing radius for animal master FOV mask.")
    p.add_argument("--master-dilate-px", type=int, default=0, help="Optional dilation radius for animal master FOV mask.")
    return p.parse_args()


def _load_dataset_config(path: Path) -> None:
    config = json.loads(path.read_text(encoding="utf-8"))
    DATASETS.clear()
    for name, values in config["datasets"].items():
        DATASETS[name] = {
            "label": values.get("label", name),
            "preproc_root": Path(values["preproc_root"]),
            "raw_root": Path(values["raw_root"]),
            "type_order": int(values.get("type_order", len(DATASETS))),
        }
    MUTANT_ANIMALS.clear()
    MUTANT_ANIMALS.update(map(str, config.get("mutant_animals", [])))


def _animal_group(animal: str) -> str:
    return "Mutant" if str(animal) in MUTANT_ANIMALS else "GRAB"


def _find_sbx_path(raw_root: Path, session_id: str) -> Path:
    mouse = str(session_id).split("_")[0]
    root = Path(raw_root)
    candidates = [
        root / mouse / f"{session_id}_rigid.sbx",
        root / f"{session_id}_rigid.sbx",
        root / mouse / f"{session_id}.sbx",
        root / f"{session_id}.sbx",
    ]
    for path in candidates:
        if path.exists():
            return path
    hits = list(root.rglob(f"{session_id}_rigid.sbx"))
    if not hits:
        hits = list(root.rglob(f"{session_id}.sbx"))
    if not hits:
        raise FileNotFoundError(f"Could not find SBX for {session_id} under {root}")
    return hits[0]


def _load_geometry(data_mat: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        d = loadmat(data_mat)
        mask = np.asarray(d["mask_final"]).astype(bool)
        axis = np.asarray(d.get("main_axis_vector", [0, 1]), dtype=float).reshape(-1)
    except NotImplementedError:
        with h5py.File(data_mat, "r") as f:
            mask = np.asarray(f["mask_final"][()]).T.astype(bool)
            if "main_axis_vector" in f:
                axis = np.asarray(f["main_axis_vector"][()]).reshape(-1).astype(float)
            else:
                axis = np.asarray([0.0, 1.0], dtype=float)
    if axis.size < 2:
        axis = np.asarray([0.0, 1.0], dtype=float)
    axis = axis[:2]
    n = float(np.linalg.norm(axis))
    if not np.isfinite(n) or n == 0:
        axis = np.asarray([0.0, 1.0], dtype=float)
    else:
        axis = axis / n
    return mask, axis


def _axis_projection_length(mask: np.ndarray, axis: np.ndarray) -> float:
    yy, xx = np.where(np.asarray(mask, dtype=bool))
    if yy.size == 0:
        return 0.0
    axis = np.asarray(axis, dtype=float).reshape(-1)[:2]
    n = float(np.linalg.norm(axis))
    if not np.isfinite(n) or n == 0:
        axis = np.asarray([0.0, 1.0], dtype=float)
    else:
        axis = axis / n
    proj = xx.astype(float) * float(axis[0]) + yy.astype(float) * float(axis[1])
    return float(np.nanmax(proj) - np.nanmin(proj))


def _scan_sessions(args: argparse.Namespace) -> list[SessionRow]:
    animal_filter = set(map(str, args.animal_id)) if args.animal_id else None
    session_filter = set(map(str, args.session_id)) if args.session_id else None
    rows: list[SessionRow] = []
    for dname, cfg in DATASETS.items():
        pre = Path(cfg["preproc_root"])
        if not pre.exists():
            continue
        for mat in sorted(pre.rglob("*_data.mat")):
            sid = mat.name[: -len("_data.mat")]
            m = SESSION_RE.match(sid)
            if not m:
                continue
            animal, date, run = m.group(1), m.group(2), m.group(3)
            if animal_filter is not None and animal not in animal_filter:
                continue
            if session_filter is not None and sid not in session_filter:
                continue
            try:
                sbx = _find_sbx_path(Path(cfg["raw_root"]), sid)
            except Exception as exc:
                print(f"[warn] skipping {sid}: {exc}", flush=True)
                continue
            rows.append(
                SessionRow(
                    session_id=sid,
                    animal=animal,
                    date=date,
                    run=run,
                    dataset=dname,
                    dataset_label=str(cfg["label"]),
                    type_order=int(cfg["type_order"]),
                    data_mat=mat,
                    sbx_path=sbx,
                    group=_animal_group(animal),
                )
            )
    rows.sort(key=lambda r: (r.animal, r.type_order, r.date, r.run, r.dataset))
    return rows


def _write_rows_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}", flush=True)


def _sbx_to_tyx(block, channel_index: int, plane_index: int) -> np.ndarray:
    arr = np.asarray(block)
    if arr.ndim == 5:
        if arr.shape[1] > int(channel_index):
            return arr[:, int(channel_index), int(plane_index), :, :]
        if arr.shape[2] > int(channel_index):
            return arr[:, int(plane_index), int(channel_index), :, :]
    if arr.ndim == 4:
        if arr.shape[1] <= 4 and arr.shape[1] > int(channel_index):
            return arr[:, int(channel_index), :, :]
        return arr[:, int(plane_index), :, :]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"Unsupported SBX array shape {arr.shape}")


def _movie_frame_count(movie) -> int:
    shape = tuple(int(x) for x in getattr(movie, "shape", ()))
    return shape[0] if shape else len(movie)


def _align_mask_to_frame(mask: np.ndarray, frame_hw: tuple[int, int], crop_top_rows: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    h, w = map(int, frame_hw)
    if m.shape == (h, w):
        return m
    if m.T.shape == (h, w):
        return m.T
    c = int(crop_top_rows)
    if c > 0 and m.shape == (h + c, w):
        return m[c:, :]
    if c > 0 and m.T.shape == (h + c, w):
        return m.T[c:, :]
    raise ValueError(f"mask shape {m.shape} does not match frame shape {(h, w)}")


def _normalize_minmax(img: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32).copy()
    if mask is None:
        vals = arr[np.isfinite(arr)]
    else:
        vals = arr[np.asarray(mask, dtype=bool) & np.isfinite(arr)]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo = float(np.nanmin(vals))
    hi = float(np.nanmax(vals))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)
    if mask is not None:
        out[~np.asarray(mask, dtype=bool)] = np.nan
    return out.astype(np.float32)


def _display_stretch(img: np.ndarray, percentiles: tuple[float, float] | list[float]) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    out = arr.copy()
    vals = out[np.isfinite(out)]
    if vals.size == 0:
        return out
    lo, hi = np.nanpercentile(vals, [float(percentiles[0]), float(percentiles[1])])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return out
    out = (out - float(lo)) / float(hi - lo)
    out = np.clip(out, 0.0, 1.0)
    out[~np.isfinite(arr)] = np.nan
    return out.astype(np.float32)


def _axis_rotation_degrees(axis: np.ndarray) -> float:
    v = np.asarray(axis, dtype=float).reshape(-1)[:2]
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n == 0:
        v = np.asarray([0.0, 1.0], dtype=float)
    else:
        v = v / n
    # scipy.ndimage.rotate uses image display coordinates here; the axis becomes
    # vertical when angle_after = angle_before - rot = 90 degrees.
    return float(np.degrees(np.arctan2(float(v[1]), float(v[0])))) - 90.0


def _center_crop_or_pad_bool(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    src = np.asarray(mask, dtype=bool)
    th, tw = map(int, target_shape)
    out = np.zeros((th, tw), dtype=bool)
    sh, sw = src.shape[:2]

    copy_h = min(sh, th)
    copy_w = min(sw, tw)
    src_y0 = max(0, (sh - copy_h) // 2)
    src_x0 = max(0, (sw - copy_w) // 2)
    dst_y0 = max(0, (th - copy_h) // 2)
    dst_x0 = max(0, (tw - copy_w) // 2)
    out[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = src[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
    return out


def _center_crop_or_pad_float(img: np.ndarray, target_shape: tuple[int, int], fill_value: float = np.nan) -> np.ndarray:
    src = np.asarray(img, dtype=np.float32)
    th, tw = map(int, target_shape)
    out = np.full((th, tw), fill_value, dtype=np.float32)
    sh, sw = src.shape[:2]

    copy_h = min(sh, th)
    copy_w = min(sw, tw)
    src_y0 = max(0, (sh - copy_h) // 2)
    src_x0 = max(0, (sw - copy_w) // 2)
    dst_y0 = max(0, (th - copy_h) // 2)
    dst_x0 = max(0, (tw - copy_w) // 2)
    out[dst_y0:dst_y0 + copy_h, dst_x0:dst_x0 + copy_w] = src[src_y0:src_y0 + copy_h, src_x0:src_x0 + copy_w]
    return out


def _build_prism_grid(mask: np.ndarray, axis_vec_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.where(np.asarray(mask, dtype=bool))
    if xx.size == 0:
        raise ValueError("Cannot build prism grid from an empty mask.")
    pts = np.column_stack([xx, yy]).astype(np.float64)
    center = pts.mean(axis=0)
    axis = np.asarray(axis_vec_xy, dtype=np.float64).reshape(-1)[:2]
    n = float(np.linalg.norm(axis))
    if not np.isfinite(n) or n == 0:
        axis = np.asarray([0.0, 1.0], dtype=np.float64)
    else:
        axis = axis / n
    perp = np.asarray([-axis[1], axis[0]], dtype=np.float64)

    proj_main = (pts - center) @ axis
    proj_perp = (pts - center) @ perp
    n_steps = int(np.ceil(proj_main.max() - proj_main.min())) + 1
    n_perp = int(np.ceil(proj_perp.max() - proj_perp.min())) + 1
    scan_centers = np.linspace(proj_main.min(), proj_main.max(), n_steps)

    xq = np.zeros((n_steps, n_perp), dtype=np.float64)
    yq = np.zeros((n_steps, n_perp), dtype=np.float64)
    for i, s in enumerate(scan_centers):
        p = center + s * axis
        xq[i, :] = np.linspace(p[0] - perp[0] * n_perp / 2.0, p[0] + perp[0] * n_perp / 2.0, n_perp)
        yq[i, :] = np.linspace(p[1] - perp[1] * n_perp / 2.0, p[1] + perp[1] * n_perp / 2.0, n_perp)

    # Match extract_equal_depth_layers.py: superficial depth at the top row.
    xq = np.flipud(xq)
    yq = np.flipud(yq)
    inside = ndimage.map_coordinates(mask.astype(float), [yq, xq], order=1, mode="constant", cval=0.0) > 0.5
    return xq, yq, inside


def _average_first_frames_unmasked_raw_coords(row: SessionRow, args: argparse.Namespace) -> np.ndarray:
    if sbx_memmap is None:
        raise ImportError("sbxreader is required for SBX averaging")
    movie = sbx_memmap(str(row.sbx_path))
    n_movie = _movie_frame_count(movie)
    n = min(int(args.n_average_frames), int(n_movie))
    if n <= 0:
        raise ValueError(f"No frames available in {row.sbx_path}")
    acc = None
    count = 0
    for st in range(0, n, int(args.chunk_size)):
        en = min(n, st + int(args.chunk_size))
        block = _sbx_to_tyx(movie[st:en], int(args.channel), int(args.plane)).astype(np.float32)
        if int(args.crop_top_rows) > 0:
            block = block[:, int(args.crop_top_rows):, :]
        if acc is None:
            acc = np.zeros(block.shape[1:], dtype=np.float64)
        acc += np.nansum(block, axis=0, dtype=np.float64)
        count += int(block.shape[0])
    return (acc / max(1, count)).astype(np.float32)


def _load_or_compute_summary_average(row: SessionRow, avg_cache_dir: Path, args: argparse.Namespace) -> np.ndarray:
    cache_path = avg_cache_dir / f"{row.session_id}_{row.dataset}_avg{int(args.n_average_frames)}_ch{int(args.channel)}_unmasked_rawcoords.npz"
    if bool(args.cache) and cache_path.exists():
        d = np.load(cache_path)
        return d["avg"].astype(np.float32)
    print(f"[summary-avg] {row.animal} {row.dataset} {row.session_id}: first {int(args.n_average_frames)} frames", flush=True)
    avg = _average_first_frames_unmasked_raw_coords(row, args)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        avg=avg.astype(np.float32),
        session_id=np.asarray(row.session_id),
        dataset=np.asarray(row.dataset),
        sbx_path=np.asarray(str(row.sbx_path)),
        n_average_frames=np.asarray(int(args.n_average_frames), dtype=np.int32),
        channel=np.asarray(int(args.channel), dtype=np.int32),
        crop_top_rows=np.asarray(int(args.crop_top_rows), dtype=np.int32),
        align_axis=np.asarray(False),
    )
    return avg.astype(np.float32)


def _crop_to_mask(img: np.ndarray, mask: np.ndarray, pad: int = 8) -> tuple[np.ndarray, np.ndarray]:
    y0, y1, x0, x1 = _mask_bounds(mask, img.shape, pad)
    return img[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def _mask_bounds(mask: np.ndarray, shape: tuple[int, int], pad: int = 8) -> tuple[int, int, int, int]:
    yy, xx = np.where(np.asarray(mask, dtype=bool))
    if yy.size == 0:
        return 0, int(shape[0]), 0, int(shape[1])
    y0 = max(0, int(yy.min()) - int(pad))
    y1 = min(int(shape[0]), int(yy.max()) + int(pad) + 1)
    x0 = max(0, int(xx.min()) - int(pad))
    x1 = min(int(shape[1]), int(xx.max()) + int(pad) + 1)
    return y0, y1, x0, x1


def _draw_mask_outline(ax, mask: np.ndarray, color: str = "#00cc44", linewidth: float = 1.0) -> None:
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return
    try:
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=float(linewidth), linestyles="solid", zorder=6)
    except Exception:
        yy, xx = np.where(m)
        if yy.size == 0:
            return
        ax.plot(
            [xx.min(), xx.max(), xx.max(), xx.min(), xx.min()],
            [yy.min(), yy.min(), yy.max(), yy.max(), yy.min()],
            color=color,
            linewidth=float(linewidth),
            linestyle="-",
            zorder=6,
        )


def _prepare_reference(row: SessionRow, avg_cache_dir: Path, args: argparse.Namespace) -> dict:
    mask_raw, axis = _load_geometry(row.data_mat)
    # GUI alignment is intentionally done in raw cropped-frame coordinates.
    # Reuse the raw-coordinate average cache when available.
    avg = _load_or_compute_summary_average(row, avg_cache_dir, args)
    rot_mask = _align_mask_to_frame(mask_raw, avg.shape, int(args.crop_top_rows))
    masked_avg = avg.copy()
    masked_avg[~rot_mask] = np.nan
    y0, _y1, x0, _x1 = _mask_bounds(rot_mask, masked_avg.shape, pad=int(args.reference_pad_px))
    ref_img, ref_mask = _crop_to_mask(masked_avg, rot_mask, pad=int(args.reference_pad_px))
    ref_norm = _normalize_minmax(ref_img, ref_mask)
    return {
        "row": row,
        "axis": axis,
        "full_avg": avg,
        "full_mask": rot_mask,
        "patch_img": ref_norm,
        "patch_mask": ref_mask,
        "patch_origin_yx": np.asarray([int(y0), int(x0)], dtype=np.int32),
        "projection_len": _axis_projection_length(mask_raw, axis),
    }


def _choose_reference(rows: list[SessionRow], reference_session_id: str | None = None, strict: bool = False) -> tuple[SessionRow, float]:
    if reference_session_id:
        for row in rows:
            if row.session_id == str(reference_session_id):
                mask, axis = _load_geometry(row.data_mat)
                return row, _axis_projection_length(mask, axis)
        if strict:
            raise ValueError(f"Requested reference session {reference_session_id!r} was not found for animal {rows[0].animal if rows else 'NA'}.")

    best = None
    best_len = -np.inf
    for row in rows:
        try:
            mask, axis = _load_geometry(row.data_mat)
            length = _axis_projection_length(mask, axis)
        except Exception as exc:
            print(f"[warn] cannot inspect mask {row.session_id}: {exc}", flush=True)
            continue
        if length > best_len:
            best = row
            best_len = length
    if best is None:
        raise RuntimeError("No valid masks found for animal")
    return best, float(best_len)


def _rotate_patch(patch: np.ndarray, mask: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    patch_arr = np.asarray(patch, dtype=np.float32)
    mask_arr = np.asarray(mask, dtype=bool)
    if abs(float(angle_deg)) < 1e-6:
        return patch_arr, mask_arr
    rot_patch = ndimage.rotate(patch_arr, float(angle_deg), reshape=True, order=1, mode="constant", cval=np.nan, prefilter=False)
    rot_mask = ndimage.rotate(mask_arr.astype(np.float32), float(angle_deg), reshape=True, order=0, mode="constant", cval=0.0, prefilter=False) > 0.5
    rot_patch[~rot_mask] = np.nan
    return rot_patch.astype(np.float32), rot_mask


def _overlay_patch(shape: tuple[int, int], patch: np.ndarray, mask: np.ndarray, x: float, y: float, angle_deg: float = 0.0) -> np.ndarray:
    patch, mask = _rotate_patch(patch, mask, angle_deg)
    out = np.full(shape, np.nan, dtype=np.float32)
    ph, pw = patch.shape[:2]
    x0 = int(round(float(x)))
    y0 = int(round(float(y)))
    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    dst_x1 = min(shape[1], x0 + pw)
    dst_y1 = min(shape[0], y0 + ph)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return out
    src_x0 = dst_x0 - x0
    src_y0 = dst_y0 - y0
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)
    sm = np.asarray(mask[src_y0:src_y1, src_x0:src_x1], dtype=bool)
    vals = np.asarray(patch[src_y0:src_y1, src_x0:src_x1], dtype=np.float32)
    region = out[dst_y0:dst_y1, dst_x0:dst_x1]
    region[sm] = vals[sm]
    out[dst_y0:dst_y1, dst_x0:dst_x1] = region
    return out


def _apply_shifted_mask(target_norm: np.ndarray, patch_mask: np.ndarray, x: float, y: float, angle_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    _dummy_patch = np.ones_like(patch_mask, dtype=np.float32)
    _rot_patch, patch_mask = _rotate_patch(_dummy_patch, patch_mask, angle_deg)
    out_mask = np.zeros(target_norm.shape, dtype=bool)
    ph, pw = patch_mask.shape[:2]
    x0 = int(round(float(x)))
    y0 = int(round(float(y)))
    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    dst_x1 = min(target_norm.shape[1], x0 + pw)
    dst_y1 = min(target_norm.shape[0], y0 + ph)
    if dst_x1 > dst_x0 and dst_y1 > dst_y0:
        src_x0 = dst_x0 - x0
        src_y0 = dst_y0 - y0
        src_x1 = src_x0 + (dst_x1 - dst_x0)
        src_y1 = src_y0 + (dst_y1 - dst_y0)
        out_mask[dst_y0:dst_y1, dst_x0:dst_x1] = np.asarray(patch_mask[src_y0:src_y1, src_x0:src_x1], dtype=bool)
    masked = np.asarray(target_norm, dtype=np.float32).copy()
    masked[~out_mask] = np.nan
    return masked, out_mask


def _save_alignment(out_path: Path, row: SessionRow, ref: dict, target_norm: np.ndarray, x: float, y: float, angle_deg: float, status: str) -> None:
    if status == "accepted":
        masked, mask = _apply_shifted_mask(target_norm, ref["patch_mask"], x, y, angle_deg)
    else:
        masked = np.full_like(target_norm, np.nan, dtype=np.float32)
        mask = np.zeros_like(target_norm, dtype=bool)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        masked_frame=masked.astype(np.float32),
        applied_mask=mask.astype(bool),
        target_frame=target_norm.astype(np.float32),
        reference_patch=ref["patch_img"].astype(np.float32),
        reference_mask=ref["patch_mask"].astype(bool),
        reference_full_mask=ref["full_mask"].astype(bool),
        reference_patch_origin_yx=np.asarray(ref["patch_origin_yx"], dtype=np.int32),
        offset_xy=np.asarray([float(x), float(y)], dtype=np.float32),
        rotation_deg=np.asarray(float(angle_deg), dtype=np.float32),
        status=np.asarray(status),
        session_id=np.asarray(row.session_id),
        animal=np.asarray(row.animal),
        group=np.asarray(row.group),
        dataset=np.asarray(row.dataset),
        reference_session_id=np.asarray(ref["row"].session_id),
        reference_dataset=np.asarray(ref["row"].dataset),
    )


def _alignment_path(align_dir: Path, row: SessionRow) -> Path:
    return align_dir / row.animal / f"{row.session_id}_{row.dataset}_manual_alignment.npz"


def _master_session_path(align_dir: Path, row: SessionRow) -> Path:
    return align_dir / row.animal / f"{row.session_id}_{row.dataset}_master_fov.npz"


def _final_master_mask_path(align_dir: Path, animal: str) -> Path:
    return align_dir / str(animal) / f"{animal}_final_master_mask.npz"


def _sample_session_to_master(target_frame: np.ndarray, master_shape: tuple[int, int], offset_xy: np.ndarray, rotation_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Map a session frame into reference/master coordinates.

    offset_xy follows the manual GUI convention: target_x = master_x + offset_x,
    target_y = master_y + offset_y. Pixels outside the session frame remain NaN.
    """
    target = np.asarray(target_frame, dtype=np.float32)
    h, w = map(int, master_shape)
    yy, xx = np.indices((h, w))
    ox, oy = float(offset_xy[0]), float(offset_xy[1])
    if abs(float(rotation_deg)) < 1e-6:
        tx = np.rint(xx + ox).astype(int)
        ty = np.rint(yy + oy).astype(int)
    else:
        # Match the GUI convention: rotate the reference mask about its center,
        # then place the rotated bounding box at offset_xy in the target frame.
        dummy = np.ones((h, w), dtype=np.float32)
        _rot_dummy, rot_mask = _rotate_patch(dummy, dummy > 0, float(rotation_deg))
        rh, rw = rot_mask.shape
        cx = (w - 1.0) / 2.0
        cy = (h - 1.0) / 2.0
        rcx = ox + (rw - 1.0) / 2.0
        rcy = oy + (rh - 1.0) / 2.0
        theta = np.deg2rad(float(rotation_deg))
        c = np.cos(theta)
        s = np.sin(theta)
        dx = xx.astype(float) - cx
        dy = yy.astype(float) - cy
        tx = np.rint(rcx + c * dx + s * dy).astype(int)
        ty = np.rint(rcy - s * dx + c * dy).astype(int)
    valid = (ty >= 0) & (ty < target.shape[0]) & (tx >= 0) & (tx < target.shape[1])
    out = np.full((h, w), np.nan, dtype=np.float32)
    out[valid] = target[ty[valid], tx[valid]]
    valid &= np.isfinite(out)
    return out, valid


def _reference_patch_origin_from_alignment(d: np.lib.npyio.NpzFile, args: argparse.Namespace) -> np.ndarray:
    if "reference_patch_origin_yx" in d:
        return d["reference_patch_origin_yx"].astype(np.int32).reshape(-1)[:2]
    if "reference_full_mask" in d:
        full_mask = d["reference_full_mask"].astype(bool)
    elif "applied_mask" in d:
        full_mask = d["applied_mask"].astype(bool)
    else:
        full_mask = d["reference_mask"].astype(bool)
    y0, _y1, x0, _x1 = _mask_bounds(full_mask, full_mask.shape, pad=int(args.reference_pad_px))
    return np.asarray([int(y0), int(x0)], dtype=np.int32)


def _reference_full_shape_from_alignment(d: np.lib.npyio.NpzFile) -> tuple[int, int]:
    if "reference_full_mask" in d:
        return tuple(map(int, d["reference_full_mask"].shape))
    if "applied_mask" in d:
        return tuple(map(int, d["applied_mask"].shape))
    if "target_frame" in d:
        return tuple(map(int, d["target_frame"].shape))
    return tuple(map(int, d["reference_patch"].shape))


def _sample_session_to_reference_full(
    target_frame: np.ndarray,
    reference_shape: tuple[int, int],
    patch_origin_yx: np.ndarray,
    patch_shape: tuple[int, int],
    offset_xy: np.ndarray,
    rotation_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a target session frame into the full reference-frame coordinate system."""
    target = np.asarray(target_frame, dtype=np.float32)
    h, w = map(int, reference_shape)
    ph, pw = map(int, patch_shape)
    oyx = np.asarray(patch_origin_yx, dtype=float).reshape(-1)[:2]
    origin_y, origin_x = float(oyx[0]), float(oyx[1])
    yy, xx = np.indices((h, w))
    patch_x = xx.astype(float) - origin_x
    patch_y = yy.astype(float) - origin_y
    ox, oy = float(offset_xy[0]), float(offset_xy[1])
    if abs(float(rotation_deg)) < 1e-6:
        tx = np.rint(patch_x + ox).astype(int)
        ty = np.rint(patch_y + oy).astype(int)
    else:
        dummy = np.ones((ph, pw), dtype=np.float32)
        _rot_dummy, rot_mask = _rotate_patch(dummy, dummy > 0, float(rotation_deg))
        rh, rw = rot_mask.shape
        cx = (pw - 1.0) / 2.0
        cy = (ph - 1.0) / 2.0
        rcx = ox + (rw - 1.0) / 2.0
        rcy = oy + (rh - 1.0) / 2.0
        theta = np.deg2rad(float(rotation_deg))
        c = np.cos(theta)
        s = np.sin(theta)
        dx = patch_x - cx
        dy = patch_y - cy
        tx = np.rint(rcx + c * dx + s * dy).astype(int)
        ty = np.rint(rcy - s * dx + c * dy).astype(int)
    valid = (ty >= 0) & (ty < target.shape[0]) & (tx >= 0) & (tx < target.shape[1])
    out = np.full((h, w), np.nan, dtype=np.float32)
    out[valid] = target[ty[valid], tx[valid]]
    valid &= np.isfinite(out)
    return out, valid


def _morph_master_mask(mask: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    out = np.asarray(mask, dtype=bool)
    out = ndimage.binary_fill_holes(out)
    close_px = max(0, int(args.master_close_px))
    dilate_px = max(0, int(args.master_dilate_px))
    if close_px > 0:
        struct = ndimage.generate_binary_structure(2, 1)
        struct = ndimage.iterate_structure(struct, close_px)
        out = ndimage.binary_closing(out, structure=struct)
    if dilate_px > 0:
        struct = ndimage.generate_binary_structure(2, 1)
        struct = ndimage.iterate_structure(struct, dilate_px)
        out = ndimage.binary_dilation(out, structure=struct)
    return np.asarray(out, dtype=bool)


def _line_structure(axis: np.ndarray, radius: int) -> np.ndarray:
    r = int(max(0, radius))
    if r <= 0:
        return np.ones((1, 1), dtype=bool)
    v = np.asarray(axis, dtype=float).reshape(-1)[:2]
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n == 0:
        v = np.asarray([0.0, 1.0], dtype=float)
    else:
        v = v / n
    size = 2 * r + 1
    c = r
    out = np.zeros((size, size), dtype=bool)
    for step in range(-r, r + 1):
        x = int(round(c + step * float(v[0])))
        y = int(round(c + step * float(v[1])))
        if 0 <= y < size and 0 <= x < size:
            out[y, x] = True
    out[c, c] = True
    return out


def _expand_mask_axis_perp(mask: np.ndarray, axis: np.ndarray, axis_radius: int, perp_radius: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool)
    axis_radius = int(max(0, axis_radius))
    perp_radius = int(max(0, perp_radius))
    if axis_radius > 0:
        out = ndimage.binary_dilation(out, structure=_line_structure(axis, axis_radius))
    if perp_radius > 0:
        v = np.asarray(axis, dtype=float).reshape(-1)[:2]
        if not np.all(np.isfinite(v)) or np.linalg.norm(v) == 0:
            v = np.asarray([0.0, 1.0], dtype=float)
        perp = np.asarray([-v[1], v[0]], dtype=float)
        out = ndimage.binary_dilation(out, structure=_line_structure(perp, perp_radius))
    return ndimage.binary_fill_holes(out).astype(bool)


def _smooth_binary_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool)
    r = int(max(0, radius))
    out = ndimage.binary_fill_holes(out)
    if r <= 0:
        return out.astype(bool)
    struct = ndimage.generate_binary_structure(2, 1)
    struct = ndimage.iterate_structure(struct, r)
    # Closing removes small inward dents; opening removes small outward brush bumps.
    out = ndimage.binary_closing(out, structure=struct)
    out = ndimage.binary_opening(out, structure=struct)
    out = ndimage.binary_fill_holes(out)
    return out.astype(bool)


def _display_overlay_frames(frames: list[np.ndarray], percentiles: tuple[float, float] | list[float]) -> np.ndarray:
    if not frames:
        return np.zeros((10, 10), dtype=np.float32)
    stack = []
    for frame in frames:
        stack.append(_display_stretch(frame, percentiles))
    return np.nanmean(np.stack(stack, axis=0), axis=0).astype(np.float32)


class MasterMaskEditor:
    def __init__(
        self,
        animal: str,
        overlay: np.ndarray,
        base_mask: np.ndarray,
        axis: np.ndarray,
        out_path: Path,
        reference_session_id: str,
        args: argparse.Namespace,
    ):
        self.animal = str(animal)
        self.overlay = np.asarray(overlay, dtype=np.float32)
        self.base_mask = np.asarray(base_mask, dtype=bool)
        self.axis = np.asarray(axis, dtype=float).reshape(-1)[:2]
        self.out_path = Path(out_path)
        self.reference_session_id = str(reference_session_id)
        self.args = args
        self.axis_expand = 0
        self.perp_expand = 0
        self.edited_mask = self.base_mask.copy()
        self.brush_radius = max(1, int(args.master_brush_radius_px))
        self.paint_mode: bool | None = None
        self.saved = False

        self.fig, self.ax = plt.subplots(figsize=(float(args.fig_width_in), float(args.fig_height_in)))
        self.fig.subplots_adjust(bottom=0.17)
        self.status_text = self.fig.text(0.01, 0.98, "", ha="left", va="top", fontsize=9)

        ax_a_plus = self.fig.add_axes([0.18, 0.035, 0.09, 0.055])
        ax_a_minus = self.fig.add_axes([0.28, 0.035, 0.09, 0.055])
        ax_p_plus = self.fig.add_axes([0.38, 0.035, 0.09, 0.055])
        ax_p_minus = self.fig.add_axes([0.48, 0.035, 0.09, 0.055])
        ax_smooth = self.fig.add_axes([0.58, 0.035, 0.10, 0.055])
        ax_save = self.fig.add_axes([0.69, 0.035, 0.09, 0.055])
        ax_reset = self.fig.add_axes([0.79, 0.035, 0.09, 0.055])
        ax_skip = self.fig.add_axes([0.89, 0.035, 0.08, 0.055])

        self.btn_a_plus = Button(ax_a_plus, "Axis +")
        self.btn_a_minus = Button(ax_a_minus, "Axis -")
        self.btn_p_plus = Button(ax_p_plus, "Perp +")
        self.btn_p_minus = Button(ax_p_minus, "Perp -")
        self.btn_smooth = Button(ax_smooth, "Smooth")
        self.btn_save = Button(ax_save, "Save")
        self.btn_reset = Button(ax_reset, "Reset")
        self.btn_skip = Button(ax_skip, "Skip")

        self.btn_a_plus.on_clicked(lambda _event: self.adjust(axis_delta=int(args.master_axis_step_px)))
        self.btn_a_minus.on_clicked(lambda _event: self.adjust(axis_delta=-int(args.master_axis_step_px)))
        self.btn_p_plus.on_clicked(lambda _event: self.adjust(perp_delta=int(args.master_perp_step_px)))
        self.btn_p_minus.on_clicked(lambda _event: self.adjust(perp_delta=-int(args.master_perp_step_px)))
        self.btn_smooth.on_clicked(lambda _event: self.smooth())
        self.btn_save.on_clicked(lambda _event: self.save())
        self.btn_reset.on_clicked(lambda _event: self.reset())
        self.btn_skip.on_clicked(lambda _event: self.skip())
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.draw()

    def current_mask(self) -> np.ndarray:
        return _expand_mask_axis_perp(self.edited_mask, self.axis, self.axis_expand, self.perp_expand)

    def materialize_current_mask(self) -> None:
        if self.axis_expand or self.perp_expand:
            self.edited_mask = self.current_mask()
            self.axis_expand = 0
            self.perp_expand = 0

    def draw(self) -> None:
        self.ax.clear()
        self.ax.imshow(self.overlay, cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="upper")
        _draw_mask_outline(self.ax, self.current_mask(), color="#00cc44", linewidth=1.0)
        self.ax.set_title(
            f"{self.animal} final master mask | reference {self.reference_session_id}\n"
            "left-drag add; right-drag erase; [/]=brush; m smooth; a/z axis +/-; s/x perp +/-; Enter save; r reset; q skip",
            fontsize=10,
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for sp in self.ax.spines.values():
            sp.set_visible(False)
        self.status_text.set_text(
            f"axis_expand={self.axis_expand}px, perp_expand={self.perp_expand}px, brush={self.brush_radius}px"
        )
        self.fig.canvas.draw_idle()

    def adjust(self, axis_delta: int = 0, perp_delta: int = 0) -> None:
        self.axis_expand = max(0, int(self.axis_expand + axis_delta))
        self.perp_expand = max(0, int(self.perp_expand + perp_delta))
        self.draw()

    def reset(self) -> None:
        self.axis_expand = 0
        self.perp_expand = 0
        self.edited_mask = self.base_mask.copy()
        self.draw()

    def smooth(self) -> None:
        self.materialize_current_mask()
        self.edited_mask = _smooth_binary_mask(self.edited_mask, int(self.args.master_smooth_radius_px))
        self.draw()

    def paint_at(self, x: float, y: float, add: bool) -> None:
        if not np.isfinite(x) or not np.isfinite(y):
            return
        self.materialize_current_mask()
        cx = int(round(float(x)))
        cy = int(round(float(y)))
        r = int(max(1, self.brush_radius))
        h, w = self.edited_mask.shape
        x0 = max(0, cx - r)
        x1 = min(w, cx + r + 1)
        y0 = max(0, cy - r)
        y1 = min(h, cy + r + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        patch = self.edited_mask[y0:y1, x0:x1]
        patch[disk] = bool(add)
        self.edited_mask[y0:y1, x0:x1] = patch

    @staticmethod
    def _is_left_button(button) -> bool:
        name = str(getattr(button, "name", button)).lower()
        return button == 1 or name in {"1", "mousebutton.left", "left"}

    @staticmethod
    def _is_right_button(button) -> bool:
        name = str(getattr(button, "name", button)).lower()
        return button == 3 or name in {"3", "mousebutton.right", "right"}

    def on_press(self, event) -> None:
        if event.inaxes is not self.ax:
            return
        if self._is_left_button(event.button):
            self.paint_mode = True
        elif self._is_right_button(event.button):
            self.paint_mode = False
        else:
            return
        self.paint_at(event.xdata, event.ydata, bool(self.paint_mode))
        self.draw()

    def on_motion(self, event) -> None:
        if self.paint_mode is None or event.inaxes is not self.ax:
            return
        self.paint_at(event.xdata, event.ydata, bool(self.paint_mode))
        self.draw()

    def on_release(self, _event) -> None:
        self.paint_mode = None

    def save(self) -> None:
        mask = self.current_mask()
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.out_path,
            final_master_mask=mask.astype(bool),
            base_mask=self.base_mask.astype(bool),
            edited_mask=self.edited_mask.astype(bool),
            overlay=self.overlay.astype(np.float32),
            axis=self.axis.astype(np.float32),
            coordinate_space=np.asarray("reference_full"),
            axis_expand_px=np.asarray(int(self.axis_expand), dtype=np.int32),
            perp_expand_px=np.asarray(int(self.perp_expand), dtype=np.int32),
            brush_radius_px=np.asarray(int(self.brush_radius), dtype=np.int32),
            smooth_radius_px=np.asarray(int(self.args.master_smooth_radius_px), dtype=np.int32),
            animal=np.asarray(self.animal),
            reference_session_id=np.asarray(self.reference_session_id),
        )
        png = self.out_path.with_suffix(".png")
        self.fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="none" if bool(self.args.transparent) else None)
        self.saved = True
        print(f"[master-mask] saved {self.out_path}", flush=True)
        print(f"[master-mask] saved {png}", flush=True)
        plt.close(self.fig)

    def skip(self) -> None:
        print(f"[master-mask] skipped {self.animal}", flush=True)
        plt.close(self.fig)

    def on_key(self, event) -> None:
        if event.key in {"enter", "return"}:
            self.save()
        elif event.key == "r":
            self.reset()
        elif event.key == "q":
            self.skip()
        elif event.key == "m":
            self.smooth()
        elif event.key == "a":
            self.adjust(axis_delta=int(self.args.master_axis_step_px))
        elif event.key == "z":
            self.adjust(axis_delta=-int(self.args.master_axis_step_px))
        elif event.key == "s":
            self.adjust(perp_delta=int(self.args.master_perp_step_px))
        elif event.key == "x":
            self.adjust(perp_delta=-int(self.args.master_perp_step_px))
        elif event.key in {"[", "braceleft"}:
            self.brush_radius = max(1, int(self.brush_radius - 1))
            self.draw()
        elif event.key in {"]", "braceright"}:
            self.brush_radius = int(self.brush_radius + 1)
            self.draw()

    def run(self) -> None:
        plt.show()


def _edit_final_master_mask(animal: str, rows: list[SessionRow], align_dir: Path, args: argparse.Namespace) -> None:
    paths = []
    for row in sorted(rows, key=lambda r: (r.type_order, r.date, r.run, r.dataset)):
        path = _alignment_path(align_dir, row)
        if path.exists():
            paths.append((row, path))
    if not paths:
        print(f"[master-mask] {animal}: no alignment files found", flush=True)
        return

    loaded = []
    ref_row = None
    for row, path in paths:
        d = np.load(path, allow_pickle=True)
        status = str(np.asarray(d["status"]).item())
        if status == "skipped":
            continue
        loaded.append((row, d, status))
        if status == "reference":
            ref_row = row
    if not loaded:
        print(f"[master-mask] {animal}: no accepted/reference sessions", flush=True)
        return
    if ref_row is None:
        ref_row = loaded[0][0]

    _ref_mask_raw, ref_axis = _load_geometry(ref_row.data_mat)
    ref_entry = None
    for row, d, status in loaded:
        if row.session_id == ref_row.session_id and row.dataset == ref_row.dataset:
            ref_entry = (row, d, status)
            break
    if ref_entry is None:
        ref_entry = loaded[0]
    ref_d = ref_entry[1]
    ref_shape = _reference_full_shape_from_alignment(ref_d)
    ref_patch_shape = tuple(map(int, ref_d["reference_mask"].shape))
    ref_patch_origin_yx = _reference_patch_origin_from_alignment(ref_d, args)
    if "reference_full_mask" in ref_d:
        ref_full_mask = ref_d["reference_full_mask"].astype(bool)
    else:
        ref_full_mask = _center_crop_or_pad_bool(ref_d["applied_mask"].astype(bool), ref_shape)

    overlay_frames: list[np.ndarray] = []
    mask_union = np.zeros(ref_shape, dtype=bool)
    for row, d, _status in loaded:
        status = str(np.asarray(d["status"]).item())
        if status == "reference":
            frame = _center_crop_or_pad_float(d["target_frame"].astype(np.float32), ref_shape, fill_value=np.nan)
            valid = np.isfinite(frame)
            mask_valid = _center_crop_or_pad_bool(ref_full_mask, ref_shape)
        else:
            offset = d["offset_xy"].astype(np.float32)
            rotation = float(d["rotation_deg"]) if "rotation_deg" in d else 0.0
            frame, valid = _sample_session_to_reference_full(
                d["target_frame"].astype(np.float32),
                ref_shape,
                ref_patch_origin_yx,
                ref_patch_shape,
                offset,
                rotation,
            )
            mask_sample, mask_sample_valid = _sample_session_to_reference_full(
                d["applied_mask"].astype(np.float32),
                ref_shape,
                ref_patch_origin_yx,
                ref_patch_shape,
                offset,
                rotation,
            )
            mask_valid = (mask_sample > 0.5) & mask_sample_valid
        frame = frame.astype(np.float32)
        frame[~valid] = np.nan
        overlay_frames.append(frame)
        mask_union |= mask_valid

    base_mask = _morph_master_mask(mask_union, args)
    overlay = _display_overlay_frames(overlay_frames, args.gui_display_percentiles)
    editor = MasterMaskEditor(
        animal=animal,
        overlay=overlay,
        base_mask=base_mask,
        axis=ref_axis,
        out_path=_final_master_mask_path(align_dir, animal),
        reference_session_id=ref_row.session_id,
        args=args,
    )
    editor.run()


def _maybe_edit_final_master_mask(animal: str, rows: list[SessionRow], align_dir: Path, args: argparse.Namespace) -> None:
    if not bool(args.edit_master_mask):
        return
    out_path = _final_master_mask_path(align_dir, animal)
    if out_path.exists() and not bool(args.overwrite):
        try:
            d = np.load(out_path, allow_pickle=True)
            coord = str(np.asarray(d["coordinate_space"]).item()) if "coordinate_space" in d else ""
        except Exception:
            coord = ""
        if coord == "reference_full":
            print(f"[master-editor] {animal}: final master mask exists; use --overwrite to re-edit", flush=True)
            return
        print(f"[master-editor] {animal}: existing final master mask uses old coordinates; reopening editor", flush=True)
    _edit_final_master_mask(animal, rows, align_dir, args)


def _display_master_frame(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = np.asarray(frame)[np.asarray(mask, dtype=bool) & np.isfinite(frame)]
    out = np.asarray(frame, dtype=np.float32).copy()
    if vals.size == 0:
        out[:] = np.nan
        return out
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = np.nanpercentile(vals, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((out - float(lo)) / float(hi - lo), 0, 1).astype(np.float32)
    out[~np.asarray(mask, dtype=bool)] = np.nan
    return out


def _build_animal_master_fov(animal: str, rows: list[SessionRow], align_dir: Path, args: argparse.Namespace) -> None:
    records = []
    reference_mask = None
    reference_patch = None
    for row in sorted(rows, key=lambda r: (r.type_order, r.date, r.run, r.dataset)):
        path = _alignment_path(align_dir, row)
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        status = str(np.asarray(d["status"]).item())
        if status == "skipped":
            continue
        ref_mask = d["reference_mask"].astype(bool)
        ref_patch = d["reference_patch"].astype(np.float32)
        if reference_mask is None:
            reference_mask = ref_mask
            reference_patch = ref_patch
        if status == "reference":
            frame = ref_patch.copy()
            valid = ref_mask & np.isfinite(frame)
            offset = np.asarray([0.0, 0.0], dtype=np.float32)
            rotation = 0.0
        else:
            offset = d["offset_xy"].astype(np.float32)
            rotation = float(d["rotation_deg"]) if "rotation_deg" in d else 0.0
            frame, valid = _sample_session_to_master(d["target_frame"].astype(np.float32), ref_mask.shape, offset, rotation)
            valid &= ref_mask
        records.append((row, status, offset, rotation, frame.astype(np.float32), valid.astype(bool)))
    if not records or reference_mask is None:
        print(f"[master] {animal}: no accepted/reference alignment files found", flush=True)
        return

    union = np.zeros(reference_mask.shape, dtype=bool)
    for _row, _status, _offset, _rotation, _frame, valid in records:
        union |= valid
    union |= reference_mask
    master_mask = _morph_master_mask(union, args)

    frames = []
    valids = []
    session_ids = []
    datasets = []
    statuses = []
    offsets = []
    rotations = []
    for row, status, offset, rotation, frame, valid in records:
        master_frame = frame.copy()
        master_valid = valid & master_mask & np.isfinite(master_frame)
        master_frame[~master_mask] = np.nan
        master_frame[~master_valid] = np.nan
        frames.append(master_frame.astype(np.float32))
        valids.append(master_valid.astype(bool))
        session_ids.append(row.session_id)
        datasets.append(row.dataset)
        statuses.append(status)
        offsets.append(offset.astype(np.float32))
        rotations.append(float(rotation))
        np.savez_compressed(
            _master_session_path(align_dir, row),
            master_frame=master_frame.astype(np.float32),
            master_valid_mask=master_valid.astype(bool),
            master_mask=master_mask.astype(bool),
            offset_xy=offset.astype(np.float32),
            rotation_deg=np.asarray(float(rotation), dtype=np.float32),
            session_id=np.asarray(row.session_id),
            animal=np.asarray(row.animal),
            dataset=np.asarray(row.dataset),
            status=np.asarray(status),
        )

    out_dir = align_dir / animal
    out_dir.mkdir(parents=True, exist_ok=True)
    master_path = out_dir / f"{animal}_master_fov.npz"
    np.savez_compressed(
        master_path,
        master_mask=master_mask.astype(bool),
        reference_mask=reference_mask.astype(bool),
        reference_patch=np.asarray(reference_patch, dtype=np.float32),
        frames=np.stack(frames, axis=0).astype(np.float32),
        valid_masks=np.stack(valids, axis=0).astype(bool),
        session_ids=np.asarray(session_ids),
        datasets=np.asarray(datasets),
        statuses=np.asarray(statuses),
        offsets_xy=np.stack(offsets, axis=0).astype(np.float32),
        rotations_deg=np.asarray(rotations, dtype=np.float32),
        animal=np.asarray(animal),
    )
    print(f"[master] saved {master_path}", flush=True)

    n = len(frames)
    fig, axes = plt.subplots(1, n, figsize=(max(3.0, 1.05 * n), 1.25), dpi=300, squeeze=False)
    if bool(args.transparent):
        fig.patch.set_alpha(0.0)
        fig.patch.set_facecolor("none")
    for ax, frame, row in zip(axes.ravel(), frames, [r[0] for r in records]):
        ax.imshow(_display_master_frame(frame, master_mask), cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="upper")
        ax.set_title(f"{row.dataset_label}\n{row.session_id}", fontsize=4.5, pad=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if bool(args.transparent):
            ax.patch.set_alpha(0.0)
            ax.patch.set_facecolor("none")
    fig.suptitle(f"{animal} master FOV", fontsize=7)
    fig.tight_layout(pad=0.2)
    png = out_dir / f"{animal}_master_fov.png"
    kwargs = {"dpi": 300, "bbox_inches": "tight"}
    if bool(args.transparent):
        kwargs["facecolor"] = "none"
        kwargs["edgecolor"] = "none"
    fig.savefig(png, **kwargs)
    plt.close(fig)
    print(f"[master] saved {png}", flush=True)


class AlignmentGUI:
    def __init__(self, animal: str, rows: list[SessionRow], ref: dict, avg_cache_dir: Path, align_dir: Path, args: argparse.Namespace):
        self.animal = animal
        self.rows = rows
        self.ref = ref
        self.avg_cache_dir = avg_cache_dir
        self.align_dir = align_dir
        self.args = args
        self.index = 0
        self.current_row: SessionRow | None = None
        self.current_target: np.ndarray | None = None
        self.x = 0.0
        self.y = 0.0
        self.angle = float(args.initial_rotation_deg)
        self.dragging = False
        self.drag_start = None
        self.offset_start = None
        self.done = False

        self.fig, self.ax = plt.subplots(figsize=(float(args.fig_width_in), float(args.fig_height_in)))
        self.fig.subplots_adjust(bottom=0.16)
        self.target_artist = None
        self.overlay_artist = None
        self.status_text = self.fig.text(0.01, 0.98, "", ha="left", va="top", fontsize=9)

        ax_rot_l = self.fig.add_axes([0.43, 0.035, 0.08, 0.055])
        ax_rot_r = self.fig.add_axes([0.52, 0.035, 0.08, 0.055])
        ax_accept = self.fig.add_axes([0.61, 0.035, 0.12, 0.055])
        ax_skip = self.fig.add_axes([0.74, 0.035, 0.08, 0.055])
        ax_reset = self.fig.add_axes([0.83, 0.035, 0.08, 0.055])
        ax_quit = self.fig.add_axes([0.92, 0.035, 0.07, 0.055])
        self.btn_rot_l = Button(ax_rot_l, "Rot -")
        self.btn_rot_r = Button(ax_rot_r, "Rot +")
        self.btn_accept = Button(ax_accept, "Accept")
        self.btn_skip = Button(ax_skip, "Skip")
        self.btn_reset = Button(ax_reset, "Reset")
        self.btn_quit = Button(ax_quit, "Quit")
        self.btn_rot_l.on_clicked(lambda _event: self.rotate(-float(self.args.rotation_step_deg)))
        self.btn_rot_r.on_clicked(lambda _event: self.rotate(float(self.args.rotation_step_deg)))
        self.btn_accept.on_clicked(lambda _event: self.accept())
        self.btn_skip.on_clicked(lambda _event: self.skip())
        self.btn_reset.on_clicked(lambda _event: self.reset_offset())
        self.btn_quit.on_clicked(lambda _event: self.quit())

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def alignment_path(self, row: SessionRow) -> Path:
        return _alignment_path(self.align_dir, row)

    def run(self) -> None:
        self.load_next_unfinished()
        if self.current_row is not None:
            plt.show()
        else:
            plt.close(self.fig)

    def load_next_unfinished(self) -> None:
        while self.index < len(self.rows):
            row = self.rows[self.index]
            path = self.alignment_path(row)
            if path.exists() and not bool(self.args.overwrite):
                print(f"[skip-existing] {row.session_id}", flush=True)
                self.index += 1
                continue
            self.load_row(row)
            return
        self.current_row = None
        self.done = True
        print(f"[done] {self.animal}", flush=True)
        plt.close(self.fig)

    def load_row(self, row: SessionRow) -> None:
        print(f"[gui] {self.animal}: {self.index + 1}/{len(self.rows)} {row.dataset} {row.session_id}", flush=True)
        _mask, axis = _load_geometry(row.data_mat)
        avg = _load_or_compute_summary_average(row, self.avg_cache_dir, self.args)
        target = _normalize_minmax(avg, None)
        self.current_row = row
        self.current_target = target
        self.x = (target.shape[1] - self.ref["patch_img"].shape[1]) / 2.0 + float(self.args.initial_offset_x)
        self.y = (target.shape[0] - self.ref["patch_img"].shape[0]) / 2.0 + float(self.args.initial_offset_y)
        self.angle = float(self.args.initial_rotation_deg)
        self.draw()

    def draw(self) -> None:
        self.ax.clear()
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for sp in self.ax.spines.values():
            sp.set_visible(False)
        if self.current_target is None or self.current_row is None:
            return
        target = self.current_target
        overlay = _overlay_patch(target.shape, self.ref["patch_img"], self.ref["patch_mask"], self.x, self.y, self.angle)
        target_disp = _display_stretch(target, self.args.gui_display_percentiles)
        overlay_disp = _display_stretch(overlay, self.args.gui_display_percentiles)
        self.ax.imshow(target_disp, cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="upper")
        self.ax.imshow(overlay_disp, cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="upper", alpha=float(self.args.overlay_alpha))
        self.ax.set_xlim(0, target.shape[1])
        self.ax.set_ylim(target.shape[0], 0)
        row = self.current_row
        self.ax.set_title(
            f"{row.animal} {row.group} | {row.dataset_label} {row.session_id}\n"
            f"drag reference mask: {self.ref['row'].dataset_label} {self.ref['row'].session_id}; "
            f"[/]=rotate, ;/'=fine rotate, Enter=accept, s=skip, r=reset, q=quit",
            fontsize=10,
        )
        self.status_text.set_text(f"offset x={self.x:.1f}, y={self.y:.1f}, rotation={self.angle:.2f} deg")
        self.fig.canvas.draw_idle()

    def on_press(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        self.dragging = True
        self.drag_start = (float(event.xdata), float(event.ydata))
        self.offset_start = (float(self.x), float(self.y))

    def on_motion(self, event) -> None:
        if not self.dragging or event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        sx, sy = self.drag_start
        ox, oy = self.offset_start
        self.x = ox + float(event.xdata) - sx
        self.y = oy + float(event.ydata) - sy
        self.draw()

    def on_release(self, _event) -> None:
        self.dragging = False
        self.drag_start = None
        self.offset_start = None

    def on_key(self, event) -> None:
        if event.key in {"enter", "return"}:
            self.accept()
        elif event.key == "s":
            self.skip()
        elif event.key == "r":
            self.reset_offset()
        elif event.key == "q":
            self.quit()
        elif event.key == "[":
            self.rotate(-float(self.args.rotation_step_deg))
        elif event.key == "]":
            self.rotate(float(self.args.rotation_step_deg))
        elif event.key == ";":
            self.rotate(-float(self.args.rotation_fine_step_deg))
        elif event.key == "'":
            self.rotate(float(self.args.rotation_fine_step_deg))

    def rotate(self, delta_deg: float) -> None:
        self.angle += float(delta_deg)
        self.draw()

    def accept(self) -> None:
        if self.current_row is None or self.current_target is None:
            return
        path = self.alignment_path(self.current_row)
        _save_alignment(path, self.current_row, self.ref, self.current_target, self.x, self.y, self.angle, "accepted")
        print(f"[save] accepted {path}", flush=True)
        self.index += 1
        self.load_next_unfinished()

    def skip(self) -> None:
        if self.current_row is None or self.current_target is None:
            return
        path = self.alignment_path(self.current_row)
        _save_alignment(path, self.current_row, self.ref, self.current_target, self.x, self.y, self.angle, "skipped")
        print(f"[save] skipped {path}", flush=True)
        self.index += 1
        self.load_next_unfinished()

    def reset_offset(self) -> None:
        if self.current_target is None:
            return
        self.x = (self.current_target.shape[1] - self.ref["patch_img"].shape[1]) / 2.0 + float(self.args.initial_offset_x)
        self.y = (self.current_target.shape[0] - self.ref["patch_img"].shape[0]) / 2.0 + float(self.args.initial_offset_y)
        self.angle = float(self.args.initial_rotation_deg)
        self.draw()

    def quit(self) -> None:
        print("[quit] closing GUI; accepted/skipped sessions remain saved", flush=True)
        plt.close(self.fig)


def _save_reference_alignment(row: SessionRow, ref: dict, align_dir: Path) -> None:
    target = _normalize_minmax(ref["full_avg"], None)
    # Place the cropped reference patch back approximately at its original full-frame location by reusing the full mask.
    masked = target.copy()
    masked[~ref["full_mask"]] = np.nan
    path = _alignment_path(align_dir, row)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        masked_frame=masked.astype(np.float32),
        applied_mask=ref["full_mask"].astype(bool),
        target_frame=target.astype(np.float32),
        reference_patch=ref["patch_img"].astype(np.float32),
        reference_mask=ref["patch_mask"].astype(bool),
        reference_full_mask=ref["full_mask"].astype(bool),
        reference_patch_origin_yx=np.asarray(ref["patch_origin_yx"], dtype=np.int32),
        offset_xy=np.asarray([0.0, 0.0], dtype=np.float32),
        rotation_deg=np.asarray(0.0, dtype=np.float32),
        status=np.asarray("reference"),
        session_id=np.asarray(row.session_id),
        animal=np.asarray(row.animal),
        group=np.asarray(row.group),
        dataset=np.asarray(row.dataset),
        reference_session_id=np.asarray(row.session_id),
        reference_dataset=np.asarray(row.dataset),
    )
    print(f"[save] reference {path}", flush=True)


def main() -> None:
    args = parse_args()
    _load_dataset_config(args.dataset_config)
    out_root = Path(args.out_root) / "session_landmark_maps"
    avg_cache_dir = out_root / "manual_average_cache"
    align_dir = out_root / f"{args.out_stem}_manual_aligned"
    manifest_path = out_root / f"{args.out_stem}_manifest.csv"

    rows = _scan_sessions(args)
    if int(args.max_sessions_per_animal) > 0:
        kept = []
        by_animal_tmp: dict[str, list[SessionRow]] = {}
        for row in rows:
            by_animal_tmp.setdefault(row.animal, []).append(row)
        for animal, animal_rows in by_animal_tmp.items():
            kept.extend(animal_rows[: int(args.max_sessions_per_animal)])
        rows = sorted(kept, key=lambda r: (r.animal, r.type_order, r.date, r.run, r.dataset))
    if not rows:
        raise RuntimeError("No sessions found.")
    _write_rows_csv(
        manifest_path,
        [
            {
                "session_id": r.session_id,
                "animal": r.animal,
                "group": r.group,
                "dataset": r.dataset,
                "date": r.date,
                "run": r.run,
                "data_mat": str(r.data_mat),
                "sbx_path": str(r.sbx_path),
            }
            for r in rows
        ],
    )

    rows_by_animal: dict[str, list[SessionRow]] = {}
    for row in rows:
        rows_by_animal.setdefault(row.animal, []).append(row)

    print(f"[run] {len(rows)} sessions across {len(rows_by_animal)} animals", flush=True)
    for animal in sorted(rows_by_animal):
        animal_rows = sorted(rows_by_animal[animal], key=lambda r: (r.type_order, r.date, r.run, r.dataset))
        pending_rows = [r for r in animal_rows if bool(args.overwrite) or not _alignment_path(align_dir, r).exists()]
        if not pending_rows:
            print(f"[skip-animal] {animal}: all {len(animal_rows)} session alignment files already exist", flush=True)
            _build_animal_master_fov(animal, animal_rows, align_dir, args)
            _maybe_edit_final_master_mask(animal, animal_rows, align_dir, args)
            continue
        strict_ref = bool(args.reference_session_id) and (
            len(rows_by_animal) == 1 or str(args.reference_session_id).split("_")[0] == str(animal)
        )
        ref_row, ref_len = _choose_reference(animal_rows, args.reference_session_id, strict=strict_ref)
        print(f"[ref] {animal}: {ref_row.dataset} {ref_row.session_id}, projection={ref_len:.2f}", flush=True)
        ref = _prepare_reference(ref_row, avg_cache_dir, args)
        if ref_row in pending_rows:
            _save_reference_alignment(ref_row, ref, align_dir)
        else:
            print(f"[skip-existing] reference {ref_row.session_id}", flush=True)
        target_rows = [
            r for r in pending_rows
            if r.session_id != ref_row.session_id or r.dataset != ref_row.dataset
        ]
        if not target_rows:
            print(f"[done] {animal}: no target sessions need manual alignment", flush=True)
            _build_animal_master_fov(animal, animal_rows, align_dir, args)
            _maybe_edit_final_master_mask(animal, animal_rows, align_dir, args)
            continue
        gui = AlignmentGUI(animal, target_rows, ref, avg_cache_dir, align_dir, args)
        gui.run()
        _build_animal_master_fov(animal, animal_rows, align_dir, args)
        _maybe_edit_final_master_mask(animal, animal_rows, align_dir, args)

if __name__ == "__main__":
    main()
