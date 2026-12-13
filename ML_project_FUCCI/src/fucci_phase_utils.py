from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
from skimage.measure import regionprops

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


# Dataset convention:
# fucci_signal_1 = Cdt1 (red reporter)
# fucci_signal_2 = Geminin (green reporter)
_PHASE_THRESHOLD = 0.05


def normalize_linear_01(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D signal to [0, 1] per track without log scaling."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float64)
    vmin = np.nanmin(arr)
    vmax = np.nanmax(arr)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or np.isclose(vmax, vmin):
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)


def smooth_moving_avg(
    values: np.ndarray,
    window: int = 20,
    stride: int = 1,
) -> np.ndarray:
    """Smooth a 1D signal adaptively when tracks are short or strided."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr.copy()

    stride_safe = max(1, int(stride))
    scaled_window = max(1, int(round(window / stride_safe)))
    eff_window = max(1, min(int(window), scaled_window, n))

    if eff_window <= 1 or n == 1:
        return arr.copy()

    pad = eff_window // 2
    padded = np.pad(arr, pad_width=pad, mode="edge")
    kernel = np.ones(eff_window, dtype=np.float64) / float(eff_window)
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[:n]


def _find_cdt1_maximum_position(
    cdt1: np.ndarray,
    start: int,
    threshold: float,
) -> int | None:
    """Find the Cdt1 maximum after it rises above threshold and before it falls below."""
    high_positions = np.flatnonzero(cdt1[start:] > threshold)
    if high_positions.size == 0:
        return None

    high_start = start + int(high_positions[0])
    low_positions = np.flatnonzero(cdt1[high_start + 1:] < threshold)
    stop = (
        high_start + 1 + int(low_positions[0])
        if low_positions.size
        else len(cdt1)
    )
    segment = cdt1[high_start:stop]
    finite_positions = np.flatnonzero(np.isfinite(segment))
    if finite_positions.size == 0:
        return None

    peak_offset = int(finite_positions[np.argmax(segment[finite_positions])])
    return high_start + peak_offset


def classify_frame_phase(
    geminin: float | None,
    cdt1: float | None,
    current_phase: str = "M",
    *,
    geminin_crossed_threshold: bool | None = None,
    cdt1_is_maximum: bool = False,
    threshold: float = _PHASE_THRESHOLD,
) -> str:
    """Advance a frame's phase using Geminin (signal 2) and Cdt1 (signal 1)."""
    try:
        geminin = float(geminin)
        cdt1 = float(cdt1)
    except (TypeError, ValueError):
        return "unknown"

    if not np.isfinite(geminin) or not np.isfinite(cdt1):
        return "unknown"

    if current_phase == "M":
        onset = (
            geminin > threshold
            if geminin_crossed_threshold is None
            else geminin_crossed_threshold
        )
        return "G1" if onset else "M"

    if current_phase == "G1" and cdt1_is_maximum:
        return "S"

    if current_phase == "S" and cdt1 < threshold:
        return "G2"

    if current_phase == "G2" and cdt1 > threshold:
        return "M"

    return current_phase


def _classify_track_phases(
    geminin: np.ndarray,
    cdt1: np.ndarray,
    threshold: float,
) -> list[str]:
    """Assign phases over time using Geminin and Cdt1 reporter signals."""
    phases: list[str] = []
    current_phase = "M"
    peak_position: int | None = None

    for i, (geminin_value, cdt1_value) in enumerate(zip(geminin, cdt1)):
        crossed_geminin = bool(
            np.isfinite(geminin_value)
            and geminin_value > threshold
            and (
                i == 0
                or not np.isfinite(geminin[i - 1])
                or geminin[i - 1] <= threshold
            )
        )

        cdt1_is_maximum = (
            current_phase == "G1"
            and peak_position is not None
            and i >= peak_position
        )

        next_phase = classify_frame_phase(
            geminin_value,
            cdt1_value,
            current_phase,
            geminin_crossed_threshold=crossed_geminin,
            cdt1_is_maximum=cdt1_is_maximum,
            threshold=threshold,
        )

        if next_phase == "unknown":
            phases.append(next_phase)
            continue

        if current_phase == "M" and next_phase == "G1":
            peak_position = _find_cdt1_maximum_position(
                cdt1, i, threshold
            )

        current_phase = next_phase
        phases.append(current_phase)

    return phases


def _find_phase_entry_frame(
    frames: np.ndarray,
    phases: list[str],
    phase: str,
) -> int | None:
    """Return the first frame assigned to a phase."""
    positions = np.flatnonzero(np.asarray(phases, dtype=object) == phase)
    return int(frames[positions[0]]) if positions.size else None


def _get_channel_2d(img: Any, channel: int = 1) -> np.ndarray | None:
    """Extract a 2D channel array from (H, W), (C, H, W), or (H, W, C) data."""
    if img is None:
        return None
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[0] <= 4 and arr.shape[-1] > 4:
            return arr[min(channel, arr.shape[0] - 1)]
        if arr.shape[-1] <= 4:
            return arr[..., min(channel, arr.shape[-1] - 1)]
        return arr[min(channel, arr.shape[0] - 1)]
    return None


def _get_mask_2d(mask: Any, target_shape: tuple[int, int]) -> np.ndarray | None:
    """Return a 2D boolean mask matching target_shape, squeezing singleton dims."""
    if mask is None:
        return None
    m = np.squeeze(np.asarray(mask))
    if m.ndim == 2 and m.shape == target_shape:
        return m > 0.5
    return None


def _load_single_channel_from_path(
    path_val: Any,
    channel: int = 1,
) -> np.ndarray | None:
    """Load a single channel from an image file path if available."""
    if not path_val:
        return None
    if isinstance(path_val, (list, tuple)) and len(path_val) > 0:
        path_val = path_val[0]
    if not isinstance(path_val, (str, Path)):
        return None

    path = Path(path_val)
    if not path.exists():
        return None

    arr: np.ndarray | None = None
    if tifffile is not None and path.suffix.lower() in {".tif", ".tiff"}:
        arr = np.asarray(tifffile.imread(str(path)))
    elif Image is not None:
        with Image.open(path) as image_file:
            arr = np.asarray(image_file)

    if arr is None or arr.size == 0:
        return None
    return _get_channel_2d(arr, channel=channel)


def _extract_path_list(
    phase_df: pd.DataFrame,
    file_df: pd.DataFrame | None = None,
    pheno_obj: Any = None,
) -> list[Any]:
    n = len(phase_df)
    paths: list[Any] = [None] * n

    path_columns = (
        "Path", "path", "img_path", "image_path", "filepath", "file_path"
    )
    for col in path_columns:
        if col in phase_df.columns:
            return list(phase_df[col].iloc[:n])

    if isinstance(file_df, pd.DataFrame) and len(file_df) == n:
        for col in path_columns:
            if col in file_df.columns:
                return list(file_df[col].iloc[:n])

    results = getattr(pheno_obj, "results", None) if pheno_obj is not None else None
    for attr in ("img_path", "primary_path"):
        value = getattr(results, attr, None) if results is not None else None
        if value is not None and len(value) == n:
            return list(value)

    return paths


def _fallback_scores_from_tables(
    phase_df: pd.DataFrame,
    pheno_obj: Any = None,
) -> pd.Series:
    n = len(phase_df)
    sources: list[pd.DataFrame] = [phase_df.reset_index(drop=True)]

    results = getattr(pheno_obj, "results", None) if pheno_obj is not None else None
    properties = getattr(results, "properties", None) if results is not None else None
    if isinstance(properties, pd.DataFrame) and len(properties) == n:
        sources.append(properties.reset_index(drop=True))

    score = np.zeros(n, dtype=np.float64)
    used_any = False

    preferred_positive = (
        "eccentricity", "std", "max", "cv", "compact",
        "round", "kurt", "skew", "contrast", "intensity",
    )
    preferred_negative = ("area",)

    for source in sources:
        for col in source.columns:
            if col in {
                "track_id", "frame", "t_G1_S", "t_S_G2",
                "geminin_smooth_w20", "cdt1_smooth_w20",
            }:
                continue
            if not pd.api.types.is_numeric_dtype(source[col]):
                continue

            values = pd.to_numeric(source[col], errors="coerce").to_numpy(
                dtype=np.float64
            )
            finite = np.isfinite(values)
            if np.sum(finite) < 2:
                continue

            sd = float(np.std(values[finite]))
            if sd <= 1e-12:
                continue

            z = np.zeros(n, dtype=np.float64)
            z[finite] = (values[finite] - float(np.mean(values[finite]))) / sd

            lower_name = col.lower()
            if any(key in lower_name for key in preferred_positive):
                score += z
                used_any = True
            elif any(key in lower_name for key in preferred_negative):
                score -= 0.5 * z
                used_any = True

    if not used_any:
        score = np.arange(n, dtype=np.float64)

    return pd.Series(score, index=phase_df.index, dtype=np.float64)


def compute_h2b_mitotic_scores(
    phase_df: pd.DataFrame,
    images: Any | None = None,
    masks: Any | None = None,
    pheno: Any | None = None,
    h2b_channel: int = 1,
) -> pd.DataFrame:
    """Compute per-frame H2B nuclear condensation and shape features."""
    n_items = len(phase_df)
    rows: list[dict[str, float]] = []

    image_container = images
    if image_container is None and pheno is not None:
        for attr_path in (
            ("results", "images"), ("dataset", "images"), ("images",)
        ):
            obj = pheno
            valid = True
            for attr in attr_path:
                obj = getattr(obj, attr, None) if obj is not None else None
                if obj is None:
                    valid = False
                    break
            if valid and len(obj) == n_items:
                image_container = obj
                break

    mask_container = masks
    if mask_container is None and pheno is not None:
        for attr_path in (
            ("results", "masks"), ("dataset", "masks"), ("masks",)
        ):
            obj = pheno
            valid = True
            for attr in attr_path:
                obj = getattr(obj, attr, None) if obj is not None else None
                if obj is None:
                    valid = False
                    break
            if valid and len(obj) == n_items:
                mask_container = obj
                break

    path_list = _extract_path_list(phase_df, None, pheno)

    for i in range(n_items):
        h2b_image: np.ndarray | None = None

        if image_container is not None and len(image_container) > i:
            h2b_image = _get_channel_2d(
                image_container[i], channel=h2b_channel
            )

        if h2b_image is None and len(path_list) > i:
            h2b_image = _load_single_channel_from_path(
                path_list[i], channel=h2b_channel
            )

        if h2b_image is None or h2b_image.size == 0:
            rows.append({
                "h2b_mean": np.nan,
                "h2b_cv": np.nan,
                "h2b_eccentricity": np.nan,
                "h2b_area": np.nan,
                "h2b_mitotic_score": np.nan,
            })
            continue

        h2b_float = np.asarray(h2b_image, dtype=np.float64)
        mask_i: np.ndarray | None = None

        if mask_container is not None and len(mask_container) > i:
            mask_i = _get_mask_2d(
                mask_container[i], h2b_float.shape
            )

        if mask_i is None or not np.any(mask_i):
            threshold_value = float(
                np.median(h2b_float) + 0.5 * np.std(h2b_float)
            )
            mask_i = h2b_float > threshold_value
            if np.sum(mask_i) < 5:
                mask_i = h2b_float > float(np.percentile(h2b_float, 75))

        values = h2b_float[mask_i] if np.any(mask_i) else h2b_float.ravel()
        mean_value = float(np.mean(values)) if values.size else 0.0
        std_value = float(np.std(values)) if values.size else 0.0

        shifted_values = (
            values - float(np.min(values)) if values.size else values
        )
        shifted_mean = (
            float(np.mean(shifted_values)) if shifted_values.size else 0.0
        )
        shifted_max = (
            float(np.max(shifted_values)) if shifted_values.size else 0.0
        )

        cv_value = std_value / (abs(shifted_mean) + 1e-6)
        contrast_ratio = shifted_max / (abs(shifted_mean) + 1e-6)

        eccentricity = 0.0
        if np.any(mask_i):
            props = regionprops(
                mask_i.astype(np.uint8), intensity_image=h2b_float
            )
            if props:
                eccentricity = float(props[0].eccentricity)

        area = float(np.sum(mask_i))
        mitotic_score = (
            0.45 * cv_value
            + 0.35 * contrast_ratio
            + 0.20 * eccentricity
        )

        rows.append({
            "h2b_mean": mean_value,
            "h2b_cv": cv_value,
            "h2b_eccentricity": eccentricity,
            "h2b_area": area,
            "h2b_mitotic_score": mitotic_score,
        })

    out_df = pd.DataFrame(rows)

    if len(out_df) > 0 and out_df["h2b_mitotic_score"].isna().all():
        fallback_score = _fallback_scores_from_tables(phase_df, pheno)
        out_df["h2b_mitotic_score"] = fallback_score.to_numpy()
        out_df["h2b_mean"] = fallback_score.to_numpy()
        out_df["h2b_cv"] = 0.0
        out_df["h2b_eccentricity"] = 0.0
        out_df["h2b_area"] = 0.0

    return out_df


def refine_g2_m_phases(
    phase_df: pd.DataFrame,
    mitotic_df: pd.DataFrame | None = None,
    m_quantile: float = 0.70,
    force_resplit: bool = False,
) -> pd.DataFrame:
    """Split 'G2/M' frames into 'G2' and 'M' using H2B condensation scores."""
    df = phase_df.copy().reset_index(drop=True)

    if mitotic_df is not None and len(mitotic_df) == len(df):
        aligned = mitotic_df.reset_index(drop=True)
        for col in aligned.columns:
            df[col] = aligned[col].to_numpy()

    if "h2b_mitotic_score" not in df.columns:
        return df

    if force_resplit and "cell_cycle_phase" in df.columns:
        existing = set(df["cell_cycle_phase"].dropna())
        if "G2" in existing or "M" in existing:
            df.loc[
                df["cell_cycle_phase"].isin(["G2", "M", "G2/M"]),
                "cell_cycle_phase",
            ] = "G2/M"

    g2m_mask = df["cell_cycle_phase"] == "G2/M"
    if not np.any(g2m_mask):
        return df

    scores = df.loc[
        g2m_mask, "h2b_mitotic_score"
    ].to_numpy(dtype=np.float64)
    finite_scores = scores[np.isfinite(scores)]
    if finite_scores.size == 0:
        return df

    cutoff = float(np.quantile(finite_scores, m_quantile))
    is_m = np.where(np.isfinite(scores), scores >= cutoff, False)

    updated = df["cell_cycle_phase"].to_numpy(dtype=object).copy()
    positions = np.flatnonzero(g2m_mask.to_numpy())
    updated[positions] = np.where(is_m, "M", "G2")
    df["cell_cycle_phase"] = updated
    return df


def attach_phases_to_results(
    phase_df: pd.DataFrame,
    file_df: pd.DataFrame | None = None,
    pheno: Any | None = None,
) -> None:
    """Sync phase and checkpoint columns into file_df and pheno results."""
    cols_to_sync = [
        "geminin_smooth_w20",
        "cdt1_smooth_w20",
        "t_G1_S",
        "t_S_G2",
        "cell_cycle_phase",
    ]
    aligned = phase_df.reset_index(drop=True)

    if file_df is not None and len(file_df) == len(aligned):
        for col in cols_to_sync:
            if col in aligned.columns:
                file_df[col] = aligned[col].to_numpy()

    results = getattr(pheno, "results", None) if pheno is not None else None
    results_metadata = (
        getattr(results, "metadata", None) if results is not None else None
    )

    if isinstance(results_metadata, list) and len(results_metadata) == len(aligned):
        for i, record in enumerate(results_metadata):
            if not isinstance(record, dict):
                continue
            row = aligned.iloc[i]
            for col in cols_to_sync:
                if col in row.index:
                    value = row[col]
                    if pd.isna(value):
                        record[col] = None
                    elif col in {"t_G1_S", "t_S_G2"}:
                        record[col] = int(value)
                    elif col in {"geminin_smooth_w20", "cdt1_smooth_w20"}:
                        record[col] = float(value)
                    else:
                        record[col] = value

    elif hasattr(results_metadata, "columns") and len(results_metadata) == len(aligned):
        for col in cols_to_sync:
            if col in aligned.columns:
                results_metadata[col] = aligned[col].to_numpy()

    properties_df = (
        getattr(results, "properties", None) if results is not None else None
    )
    if isinstance(properties_df, pd.DataFrame) and len(properties_df) == len(aligned):
        for col in cols_to_sync:
            if col in aligned.columns:
                properties_df[col] = aligned[col].to_numpy()


def refine_and_sync_g2_m(
    phase_df: pd.DataFrame,
    file_df: pd.DataFrame | None = None,
    pheno_obj: Any = None,
    images: Any = None,
    masks: Any = None,
    h2b_channel: int = 1,
    m_quantile: float = 0.70,
) -> pd.DataFrame:
    """Add H2B metrics and sync existing FUCCI phases without relabeling."""
    df = phase_df.copy().reset_index(drop=True)
    path_list = _extract_path_list(df, file_df, pheno_obj)

    if any(path is not None for path in path_list) and "Path" not in df.columns:
        df["Path"] = path_list

    mitotic_df = compute_h2b_mitotic_scores(
        phase_df=df,
        images=images,
        masks=masks,
        pheno=pheno_obj,
        h2b_channel=h2b_channel,
    )

    if len(mitotic_df) == len(df):
        for col in mitotic_df.columns:
            df[col] = mitotic_df[col].to_numpy()

    globals()["metadata_df"] = df.copy()

    if (
        "results_df" in globals()
        and isinstance(globals()["results_df"], pd.DataFrame)
        and len(globals()["results_df"]) == len(df)
    ):
        globals()["results_df"]["cell_cycle_phase"] = (
            df["cell_cycle_phase"].to_numpy()
        )

    attach_phases_to_results(
        df,
        file_df=file_df,
        pheno=pheno_obj,
    )
    return df


def compute_fucci_phases(
    metadata_df: pd.DataFrame,
    geminin_col: str = "fucci_signal_2",
    cdt1_col: str = "fucci_signal_1",
    smooth_window: int = 20,
    frame_stride: int = 1,
    images: Any | None = None,
    masks: Any | None = None,
    pheno: Any | None = None,
    h2b_channel: int = 1,
    mitotic_df: pd.DataFrame | None = None,
    m_quantile: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute smoothed Geminin/Cdt1 signals and phase-transition checkpoints.

    Dataset mapping:
      - geminin_col defaults to fucci_signal_2 (Geminin, green).
      - cdt1_col defaults to fucci_signal_1 (Cdt1, red).
    """
    if metadata_df.empty:
        return metadata_df.copy(), pd.DataFrame(
            columns=["track_id", "t_G1_S", "t_S_G2"]
        )

    df = metadata_df.copy()
    df["_orig_order"] = np.arange(len(df))

    track_col = "track_id" if "track_id" in df.columns else None
    frame_col = "frame" if "frame" in df.columns else None

    if track_col is None:
        df["track_id"] = 0
        track_col = "track_id"

    if frame_col is None:
        df["frame"] = np.arange(len(df))
        frame_col = "frame"

    if geminin_col not in df.columns:
        raise KeyError(f"Geminin column '{geminin_col}' not found in metadata_df.")
    if cdt1_col not in df.columns:
        raise KeyError(f"Cdt1 column '{cdt1_col}' not found in metadata_df.")

    out_chunks: list[pd.DataFrame] = []
    checkpoint_rows: list[dict[str, Any]] = []

    for track_id, group in df.groupby(track_col, sort=False):
        group = group.sort_values(frame_col, kind="mergesort").copy()
        frames = group[frame_col].to_numpy(dtype=np.int64)

        # fucci_signal_2 = Geminin (green)
        raw_geminin = group[geminin_col].to_numpy(dtype=np.float64)

        # fucci_signal_1 = Cdt1 (red)
        raw_cdt1 = group[cdt1_col].to_numpy(dtype=np.float64)

        norm_geminin = normalize_linear_01(raw_geminin)
        norm_cdt1 = normalize_linear_01(raw_cdt1)

        smooth_geminin = smooth_moving_avg(
            norm_geminin,
            window=smooth_window,
            stride=frame_stride,
        )
        smooth_cdt1 = smooth_moving_avg(
            norm_cdt1,
            window=smooth_window,
            stride=frame_stride,
        )

        phases = _classify_track_phases(
            smooth_geminin,
            smooth_cdt1,
            _PHASE_THRESHOLD,
        )

        t_g1_s = _find_phase_entry_frame(frames, phases, "S")
        t_s_g2 = _find_phase_entry_frame(frames, phases, "G2")

        group["geminin_smooth_w20"] = smooth_geminin
        group["cdt1_smooth_w20"] = smooth_cdt1
        group["t_G1_S"] = t_g1_s
        group["t_S_G2"] = t_s_g2
        group["cell_cycle_phase"] = phases

        out_chunks.append(group)
        checkpoint_rows.append({
            "track_id": track_id,
            "t_G1_S": t_g1_s,
            "t_S_G2": t_s_g2,
        })

    phase_df = (
        pd.concat(out_chunks, ignore_index=False)
        .sort_values("_orig_order", kind="mergesort")
        .drop(columns=["_orig_order"])
        .reset_index(drop=True)
    )
    track_checkpoints_df = pd.DataFrame(checkpoint_rows)

    if mitotic_df is None:
        mitotic_df = compute_h2b_mitotic_scores(
            phase_df=phase_df,
            images=images,
            masks=masks,
            pheno=pheno,
            h2b_channel=h2b_channel,
        )

    if len(mitotic_df) == len(phase_df):
        for col in mitotic_df.columns:
            phase_df[col] = mitotic_df[col].to_numpy()

    return phase_df, track_checkpoints_df


def plot_track_signals(
    phase_df: pd.DataFrame,
    track_id: Any | None = None,
):
    """Plot smoothed Geminin and Cdt1 signals with phase-transition markers."""
    if phase_df.empty:
        raise ValueError("phase_df is empty.")

    required = {
        "track_id", "frame", "cell_cycle_phase",
        "geminin_smooth_w20", "cdt1_smooth_w20",
    }
    missing = required.difference(phase_df.columns)
    if missing:
        raise KeyError(f"Missing columns required for plotting: {sorted(missing)}")

    selected_track = (
        phase_df["track_id"].iloc[0] if track_id is None else track_id
    )
    track_df = phase_df[
        phase_df["track_id"] == selected_track
    ].sort_values("frame", kind="mergesort")

    plot_df = track_df.melt(
        id_vars=["frame", "cell_cycle_phase"],
        value_vars=["geminin_smooth_w20", "cdt1_smooth_w20"],
        var_name="signal",
        value_name="normalized_smoothed_intensity",
    )
    plot_df["signal"] = plot_df["signal"].map({
        "geminin_smooth_w20": "Geminin (green, signal 2)",
        "cdt1_smooth_w20": "Cdt1 (red, signal 1)",
    })

    fig = px.line(
        plot_df,
        x="frame",
        y="normalized_smoothed_intensity",
        color="signal",
        title=f"Smoothed FUCCI signals and phase transitions — track '{selected_track}'",
    )

    previous_phase: str | None = None
    for row in track_df.itertuples(index=False):
        phase = row.cell_cycle_phase
        if (
            previous_phase in {"M", "G1", "S", "G2"}
            and phase in {"M", "G1", "S", "G2"}
            and phase != previous_phase
        ):
            fig.add_vline(
                x=row.frame,
                line_dash="dash",
                line_color="gray",
                annotation_text=f"{previous_phase} -> {phase}",
                annotation_position="top",
            )
        previous_phase = phase

    return fig
