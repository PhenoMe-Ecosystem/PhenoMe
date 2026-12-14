"""FUCCI dataset inspection and conversion helpers for PhenoMe.

Raw input layout:
    fucci_datasets/<subset>/images/*.npy
    fucci_datasets/<subset>/labels/*.npy

Output layout:
    fucci_toy_datasets/<subset>/FUCCI_images/*.tiff
    fucci_toy_datasets/<subset>/FUCCI_masks/*.tiff
    fucci_toy_datasets/<subset>/metadata.csv

The metadata CSV contains one row per exported frame, including the two
time-aligned values and their mean from the matching labels file when available.
Exported images retain their full spatial dimensions with pixels outside the
center-nearest segmented nucleus zeroed out on channel 1 (leaving other channels
unchanged); binary masks are saved alongside them.
"""

from __future__ import annotations

import random
import shutil
from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation
import torch
import os

TIME_STEP_MINUTES = 5
IMAGE_EXTENSIONS = {".tif", ".tiff"}

FUCCI_SUBSET_CONFIGS = {
    "train": {"label": "FUCCI — train", "condition": "train"},
    "test": {
        "label": "FUCCI — test (untreated / control)",
        "condition": "test",
    },
    "test_drugged": {
        "label": "FUCCI — test_drugged (drug-treated)",
        "condition": "drug_treated",
    },
}

_FUCCI_METADATA_COLUMNS = [
    "filename",
    "source_file",
    "track_id",
    "frame",
    "num_frames",
    "time_min",
    "label_len",
    "fucci_signal_1",
    "fucci_signal_2",
    "fucci_signal_mean",
    "dataset_split",
    "condition",
]


def _scratch_dir() -> Path | None:
    """Return the user's scratch directory on the cluster, or None if there isn't one."""
    candidates = []
    if os.environ.get("SCRATCH"):
        candidates.append(Path(os.environ["SCRATCH"]))
    user = os.environ.get("USER")
    if user:
        candidates.append(Path("/scratch") / user)
    for c in candidates:
        if c.is_dir() and os.access(c, os.W_OK):
            return c
    return None


def resolve_on_gpu_fucci_roots(start: Path | None = None) -> tuple[Path, Path]:
    """Find the raw fucci_datasets and choose an output folder on scratch.

    raw_root: the first 'fucci_datasets' found in the start directory or any
              parent, else in scratch. Raw data is only read, so it can stay in home.
    out_root: /fucci_toy_datasets, so the exported TIFFs (many files)
              don't count against the home quota. Falls back to a sibling of
              raw_root if no scratch directory is available.
    """
    here = (start or Path.cwd()).resolve()
    scratch = _scratch_dir()

    raw_root = None
    for base in (here, *here.parents):
        if (base / "fucci_datasets").is_dir():
            raw_root = base / "fucci_datasets"
            break
    if raw_root is None and scratch is not None and (scratch / "fucci_datasets").is_dir():
        raw_root = scratch / "fucci_datasets"
    if raw_root is None:
        raise FileNotFoundError(
            f"No 'fucci_datasets' folder found in {here}, its parents"
            + (f", or {scratch}" if scratch else "")
            + ". Pass raw_root explicitly."
        )

    if scratch is not None:
        out_root = scratch / "fucci_toy_datasets"
    else:
        out_root = raw_root.parent / "fucci_toy_datasets"
        print(f"⚠ No scratch directory found; writing outputs to {out_root} (counts against home quota).")

    out_root.mkdir(parents=True, exist_ok=True)
    return raw_root, out_root


def resolve_fucci_roots():
    """
    Resolve FUCCI dataset paths independently of the notebook's
    current working directory.

    Expected structure:
        ML_PhenoMe/
            ML_project_FUCCI/
                data/
                    fucci_datasets/
                    fucci_toy_datasets/
                src/
                    fucci_dataset_utils.py
    """
    from pathlib import Path

    # This file is located in ML_project_FUCCI/src/
    project_fucci_dir = Path(__file__).resolve().parent.parent

    data_dir = project_fucci_dir / "data"

    raw_root = data_dir / "fucci_datasets"
    out_root = data_dir / "fucci_toy_datasets"

    if not raw_root.is_dir():
        raise FileNotFoundError(
            f"FUCCI raw dataset directory not found: {raw_root}"
        )

    return raw_root, out_root


def _npy_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() == ".npy" and not p.name.startswith("._")
    )

'''
def inspect_fucci_datasets(
    raw_root: Path | str | None = None, subsets: Iterable[str] | None = None
) -> dict:
    """Print and return image/label counts and sample array shapes."""
    if raw_root is None:
        raw_root, _ = resolve_fucci_roots()
    raw_root = Path(raw_root)
    subsets = list(subsets or FUCCI_SUBSET_CONFIGS)
    summary = {}

    for subset in subsets:
        subset_dir = raw_root / subset
        image_files = _npy_files(subset_dir / "images")
        label_files = _npy_files(subset_dir / "labels")
        info = {
            "image_count": len(image_files),
            "label_count": len(label_files),
            "sample_image": None,
            "sample_label": None,
        }
        if image_files:
            arr = np.load(image_files[0], allow_pickle=False, mmap_mode="r")
            info["sample_image"] = (image_files[0].name, arr.shape, arr.dtype)
        if label_files:
            arr = np.load(label_files[0], allow_pickle=False, mmap_mode="r")
            info["sample_label"] = (label_files[0].name, arr.shape, arr.dtype)

        summary[subset] = info
        print(f"=== {subset}: {subset_dir} ===")
        print(f"Images: {info['image_count']} | Labels: {info['label_count']}")
        if info["sample_image"]:
            print(f"Sample image: {info['sample_image']}")
        if info["sample_label"]:
            print(f"Sample label: {info['sample_label']}")
        if not subset_dir.is_dir():
            print("  [!] Subset folder not found.")
        print()

    return summary
'''

def inspect_fucci_datasets(
    raw_root: Path | str | None = None,
    subsets: Iterable[str] | None = None,
    expected_hw: tuple[int, int] = (64, 64),
) -> dict:
    """Print and return image/label counts, shapes, and (H, W) size verification."""
    if raw_root is None:
        raw_root, _ = resolve_fucci_roots()
    raw_root = Path(raw_root)
    subsets = list(subsets or FUCCI_SUBSET_CONFIGS)
    summary = {}

    for subset in subsets:
        subset_dir = raw_root / subset
        image_files = _npy_files(subset_dir / "images")
        label_files = _npy_files(subset_dir / "labels")

        shape_counts: dict[tuple[int, ...], int] = {}
        non_matching_hw: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

        for img_path in image_files:
            arr = np.load(img_path, allow_pickle=False, mmap_mode="r")
            shape_counts[arr.shape] = shape_counts.get(arr.shape, 0) + 1
            if arr.ndim < 2 or arr.shape[-2:] != expected_hw:
                hw = arr.shape[-2:] if arr.ndim >= 2 else arr.shape
                non_matching_hw.append((img_path.name, arr.shape, hw))

        info = {
            "image_count": len(image_files),
            "label_count": len(label_files),
            "sample_image": None,
            "sample_label": None,
            "shape_counts": shape_counts,
            "expected_hw": expected_hw,
            "all_match_hw": len(image_files) > 0 and len(non_matching_hw) == 0,
            "non_matching_hw": non_matching_hw,
        }
        if image_files:
            arr0 = np.load(image_files[0], allow_pickle=False, mmap_mode="r")
            info["sample_image"] = (image_files[0].name, arr0.shape, arr0.dtype)
        if label_files:
            arr_lbl = np.load(label_files[0], allow_pickle=False, mmap_mode="r")
            info["sample_label"] = (label_files[0].name, arr_lbl.shape, arr_lbl.dtype)

        summary[subset] = info
        print(f"=== {subset}: {subset_dir} ===")
        print(f"Images: {info['image_count']} | Labels: {info['label_count']}")
        if info["sample_image"]:
            print(f"Sample image: {info['sample_image']}")
        if info["sample_label"]:
            print(f"Sample label: {info['sample_label']}")
        if image_files:
            if non_matching_hw:
                print(
                    f"  [!] {len(non_matching_hw)}/{len(image_files)} files do NOT have "
                    f"spatial size {expected_hw}: {non_matching_hw[:5]}"
                )
            else:
                print(f"  ✓ All {len(image_files)} images have spatial size {expected_hw}.")
        if not subset_dir.is_dir():
            print("  [!] Subset folder not found.")
        print()

    return summary


def save_frame_as_tiff(frame: np.ndarray, output_path: Path | str) -> Path:
    """Write a frame as TIFF, preserving its values, dtype and array shape."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(frame)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D frame, got shape {arr.shape}")
    # minisblack avoids treating a (C, H, W) microscopy array as an RGB image.
    tifffile.imwrite(output_path, arr, photometric="minisblack")
    return output_path


def _extract_track_frames(raw_arr: np.ndarray) -> list[np.ndarray]:
    """Return per-timepoint frames from a (T,C,H,W) track or a single image."""
    arr = np.asarray(raw_arr)
    if arr.ndim == 4:
        return [arr[t] for t in range(arr.shape[0])]
    return [arr]


def _segment_center_nucleus(frame: np.ndarray, min_area: int = 25, min_distance: int = 6) -> np.ndarray:
    """Segment the labeled nucleus nearest the frame center.

    FUCCI frames use channel-first ``(C, H, W)`` layout. Channel 1 is used
    when present; otherwise the first channel (or the 2D frame) is used.
    """
    frame = np.asarray(frame)
    if frame.ndim == 2:
        image = frame
    elif frame.ndim == 3:
        channel = 1 if frame.shape[0] > 1 else 0
        image = frame[channel]
    else:
        raise ValueError(f"Expected a 2D frame or channel-first 3D frame, got {frame.shape}")

    smooth = filters.gaussian(image.astype(float), sigma=1.5, preserve_range=True)
    thresh = filters.threshold_otsu(smooth)
    binary = smooth > thresh
    binary = morphology.opening(binary, morphology.disk(2))
    binary = ndi.binary_fill_holes(binary)
    if not np.any(binary):
        return np.zeros(image.shape, dtype=bool)

    distance = ndi.distance_transform_edt(binary)
    components = measure.label(binary)
    peaks = feature.peak_local_max(
        distance,
        min_distance=min_distance,
        labels=components,
        exclude_border=False,
    )
    if len(peaks):
        markers = np.zeros(image.shape, dtype=int)
        for marker_id, (row, col) in enumerate(peaks, start=1):
            markers[row, col] = marker_id
        labeled = segmentation.watershed(-distance, markers, mask=binary)
    else:
        labeled = components

    regions = [region for region in measure.regionprops(labeled) if region.area >= min_area]
    if not regions:
        regions = measure.regionprops(labeled)
    if not regions:
        return np.zeros(image.shape, dtype=bool)

    center_y, center_x = (np.array(image.shape) - 1) / 2
    target = min(
        regions,
        key=lambda region: np.hypot(
            region.centroid[0] - center_y,
            region.centroid[1] - center_x,
        ),
    )
    return labeled == target.label

def _zero_outside_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    channel: int = 1,
) -> np.ndarray:
    """Keep full frame dimensions and set pixels outside ``mask`` to 0 on ``channel``."""
    frame = np.asarray(frame)
    mask = np.asarray(mask, dtype=bool)
    spatial_shape = frame.shape if frame.ndim == 2 else frame.shape[-2:]
    if spatial_shape != mask.shape:
        raise ValueError(
            f"Frame spatial shape {spatial_shape} does not match mask shape {mask.shape}"
        )

    out = frame.copy()
    if frame.ndim == 2:
        out[~mask] = 0
    elif frame.ndim == 3:
        if 0 <= channel < frame.shape[0]:
            out[channel][~mask] = 0
        else:
            raise ValueError(
                f"Channel {channel} out of range for frame with shape {frame.shape}"
            )
    else:
        raise ValueError(f"Expected a 2D frame or channel-first 3D frame, got {frame.shape}")
    return out


def _clear_generated_images(folder: Path) -> None:
    """Remove generated images recursively to prevent stale nested outputs."""
    if folder.exists():
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | {".png"}:
                path.unlink()
    folder.mkdir(parents=True, exist_ok=True)


def prepare_fucci_subset(
    subset_key: str,
    raw_root: Path | str | None = None,
    out_root: Path | str | None = None,
    max_tracks: int | None = None,
    frame_stride: int = 1,
    clean_output: bool = True,
    reuse_existing: bool = False,
) -> tuple[Path, Path]:
    """Export masked FUCCI frames, matching masks, and metadata as TIFF/CSV.

    Set max_tracks=None to export every track. frame_stride=1 exports every
    frame; frame_stride=2 exports every second frame. Each frame is segmented
    on channel 1 (H2B) when present, and pixels outside the center-nearest
    nucleus mask are zeroed out on channel 1 while preserving full spatial
    dimensions and leaving other channels (e.g., brightfield) unchanged.
    Frames with no detected nucleus are skipped.

    Parameters
    ----------
    subset_key : str
        One of the keys in FUCCI_SUBSET_CONFIGS, or "combined" to merge
        all subsets into a single output folder.
    raw_root : Path | str | None
        Path to the raw fucci_datasets folder. If None, it is resolved automatically.
    out_root : Path | str | None
        Path to the output fucci_toy_datasets folder. If None, it is resolved automatically.
    max_tracks : int | None
        Maximum number of tracks to export. If None, all tracks are exported.
    frame_stride : int
        Export every Nth frame from each track. Must be at least 1.
    clean_output : bool
        If True, remove any existing exported images and masks in the output folder before exporting. If False, existing files are preserved.
    reuse_existing : bool
        If True, skip exporting frames that already exist in the output folder. If False, overwrite existing files.
    """
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")
    if raw_root is None or out_root is None:
        default_raw, default_out = resolve_fucci_roots()
        raw_root = Path(raw_root) if raw_root is not None else default_raw
        out_root = Path(out_root) if out_root is not None else default_out
    else:
        raw_root, out_root = Path(raw_root), Path(out_root)

    
    if subset_key == "combined":
        combined_dir = out_root / "combined"
        combined_img_dir = combined_dir / "FUCCI_images"
        combined_mask_dir = combined_dir / "FUCCI_masks"
        combined_meta = combined_dir / "metadata.csv"
        

        if (reuse_existing and combined_img_dir.is_dir() and combined_mask_dir.is_dir() and combined_meta.is_file() ):
            print(f"✓ Reusing existing combined export at {combined_dir}")
            return combined_img_dir, combined_meta
        
        if clean_output:
            _clear_generated_images(combined_img_dir)
            _clear_generated_images(combined_mask_dir)
        else:
            combined_img_dir.mkdir(parents=True, exist_ok=True)
            combined_mask_dir.mkdir(parents=True, exist_ok=True)

        frames = []
        for sub_key in FUCCI_SUBSET_CONFIGS:
            sub_img_dir, sub_meta_path = prepare_fucci_subset(
                sub_key, raw_root, out_root, max_tracks, frame_stride, clean_output, reuse_existing = reuse_existing
            )
            sub_mask_dir = out_root / sub_key / "FUCCI_masks"
            sub_df = pd.read_csv(sub_meta_path)
            for row in sub_df.to_dict("records"):
                src = sub_img_dir / row["filename"]
                src_mask = sub_mask_dir / row["filename"]
                dst_name = f"{sub_key}_{row['filename']}"
                dst = combined_img_dir / dst_name
                dst_mask = combined_mask_dir / dst_name
                if not src.is_file():
                    raise FileNotFoundError(f"Expected exported TIFF not found: {src}")
                if not src_mask.is_file():
                    raise FileNotFoundError(f"Expected exported mask not found: {src_mask}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst_mask.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                shutil.copy2(src_mask, dst_mask)
                row["filename"] = dst_name
                row["dataset_split"] = sub_key
                frames.append(row)

        pd.DataFrame(frames, columns=_FUCCI_METADATA_COLUMNS).to_csv(combined_meta, index=False)
        print(f"✓ combined: {len(frames)} frames -> {combined_img_dir}")
        return combined_img_dir, combined_meta

    if subset_key not in FUCCI_SUBSET_CONFIGS:
        raise ValueError(
            f"Unknown subset {subset_key!r}. Choose one of {list(FUCCI_SUBSET_CONFIGS)} or 'combined'."
        )

    cfg = FUCCI_SUBSET_CONFIGS[subset_key]
    images_dir = raw_root / subset_key / "images"
    labels_dir = raw_root / subset_key / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"FUCCI images directory not found: {images_dir}")

    out_subset_dir = out_root / subset_key
    out_img_dir = out_subset_dir / "FUCCI_images"
    out_mask_dir = out_subset_dir / "FUCCI_masks"
    metadata_path = out_subset_dir / "metadata.csv"

    if (reuse_existing and out_img_dir.is_dir() and out_mask_dir.is_dir() and metadata_path.is_file() ):
        print(f"✓ Reusing existing combined export at {out_subset_dir}")
        return out_img_dir, metadata_path
    
    
    if clean_output:
        _clear_generated_images(out_img_dir)
        _clear_generated_images(out_mask_dir)
    else:
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_mask_dir.mkdir(parents=True, exist_ok=True)

    npy_files = _npy_files(images_dir)
    if max_tracks is not None and len(npy_files) > max_tracks:
        npy_files = random.sample(npy_files, k=max_tracks)

    records = []
    skipped_frames = 0
    for track_idx, npy_path in enumerate(npy_files):
        track = np.load(npy_path, allow_pickle=False)
        track_frames = _extract_track_frames(track)
        num_frames = len(track_frames)

        label_path = labels_dir / npy_path.name
        labels = None
        label_len = None
        if label_path.is_file():
            labels = np.load(label_path, allow_pickle=False)
            if labels.ndim != 3 or labels.shape[0] != 2 or labels.shape[2] != 1:
                raise ValueError(
                    f"Expected labels with shape (2, N, 1) for {label_path}, got {labels.shape}"
                )
            label_len = int(labels.shape[1])

        for t in range(0, num_frames, frame_stride):
            if labels is not None and t >= label_len:
                raise ValueError(
                    f"Label track {label_path} has {label_len} timepoints, "
                    f"but image frame {t} was requested"
                )
            frame_name = f"{subset_key}_t{track_idx:04d}_f{t:04d}.tiff"
            relative_filename = f"{npy_path.stem}/{frame_name}"
            frame = track_frames[t]
            mask = _segment_center_nucleus(frame)
            if not np.any(mask):
                skipped_frames += 1
                continue
            masked_frame = _zero_outside_mask(frame, mask)

            save_frame_as_tiff(masked_frame, out_img_dir / relative_filename)
            save_frame_as_tiff(
                mask.astype(np.uint8),
                out_mask_dir / relative_filename,
            )
            records.append(
                {
                    "filename": relative_filename,
                    "source_file": npy_path.name,
                    "track_id": npy_path.stem,
                    "frame": t,
                    "num_frames": num_frames,
                    "time_min": t * TIME_STEP_MINUTES,
                    "label_len": label_len,
                    # labels[0] corresponds to Geminin (FUCCI signal 2).
                    # labels[1] corresponds to Cdt1 (FUCCI signal 1).
                    "fucci_signal_1": (
                        float(labels[1, t, 0]) if labels is not None else None
                    ),
                    "fucci_signal_2": (
                        float(labels[0, t, 0]) if labels is not None else None
                    ),
                    "fucci_signal_mean": (
                        (float(labels[0, t, 0]) + float(labels[1, t, 0])) / 2
                        if labels is not None
                        else None
                    ),
                    "dataset_split": subset_key,
                    "condition": cfg["condition"],
                }
            )

    out_subset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records, columns=_FUCCI_METADATA_COLUMNS).to_csv(metadata_path, index=False)
    if skipped_frames:
        print(f"Skipped {skipped_frames} frames with no detected nucleus.")
    print(
        f"✓ {subset_key}: exported {len(records)} frames from {len(npy_files)} tracks -> {out_img_dir}"
    )
    return out_img_dir, metadata_path


def display_tiff_conversion_example(
    frame: np.ndarray,
    output_path: Path | str,
    channel: int = 0,
    percentiles: tuple = (1, 99),
):
    """
    Save a frame as TIFF and display the original and converted images.

    Assumes 3D microscopy frames have shape (C, H, W).
    For 2D frames, the channel argument is ignored.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the comparison.
    reloaded : np.ndarray
        Image read back from the saved TIFF.
    """
    frame = np.asarray(frame)

    # Save the original frame as TIFF
    output_path = save_frame_as_tiff(frame, output_path)

    # Read the saved TIFF back
    reloaded = tifffile.imread(output_path)

    # Check whether the conversion preserved the array
    identical = (
        frame.shape == reloaded.shape
        and frame.dtype == reloaded.dtype
        and np.array_equal(frame, reloaded, equal_nan=True)
    )

    # Select the image to display
    if frame.ndim == 2:
        original_view = frame
        converted_view = reloaded

    elif frame.ndim == 3:
        if not 0 <= channel < frame.shape[0]:
            raise ValueError(
                f"Channel {channel} is out of range. Available channels: 0 to {frame.shape[0] - 1}"
            )

        original_view = frame[channel]
        converted_view = reloaded[channel]

    else:
        raise ValueError(f"Expected a 2D or 3D frame, got shape {frame.shape}")

    # Use shared contrast limits for a fair visual comparison.
    # This affects only how the images are displayed, not their data.
    vmin, vmax = np.nanpercentile(original_view, percentiles)

    if vmin == vmax:
        vmin = np.nanmin(original_view)
        vmax = np.nanmax(original_view)

    if vmin == vmax:
        vmax = vmin + 1

    # Display original and converted images
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(
        original_view,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].set_title("Original NumPy frame")
    axes[0].axis("off")

    axes[1].imshow(
        converted_view,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title("Converted TIFF frame")
    axes[1].axis("off")

    fig.suptitle(
        f"TIFF conversion comparison — channel {channel}",
        fontsize=14,
    )

    plt.tight_layout()
    plt.show()

    # Print conversion details
    print(f"Original shape:   {frame.shape}")
    print(f"TIFF shape:       {reloaded.shape}")
    print(f"Original dtype:   {frame.dtype}")
    print(f"TIFF dtype:       {reloaded.dtype}")
    print(f"Pixel values identical: {identical}")
    print(f"Saved to: {output_path}")

    return fig, reloaded
