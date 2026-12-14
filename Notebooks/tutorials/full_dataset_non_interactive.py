from pathlib import Path
import sys

import torch
import pandas as pd

import torch
print(torch.__version__, torch.version.cuda)

import torch._utils
print("torch._utils imported")

import torchvision
print(torchvision.__version__)

print("CUDA available:", torch.cuda.is_available())

import os, socket
print("Host:", socket.gethostname())
print("Visible GPUs:", os.environ.get("CUDA_VISIBLE_DEVICES"))

import os
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("SLURM_JOB_ID:", os.environ.get("SLURM_JOB_ID"))

import torch
print("torch sees GPU:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.device_count(), "x", torch.cuda.get_device_name(0))

import sys
from importlib.metadata import version

print("Python:", sys.executable)
print("torchvision:", version("torchvision"))

####################################################################################################

def find_tutorial_dir(filename="fucci_dataset_utils.py"):
    here = Path.cwd().resolve()
    for base in (here, *here.parents):
        if (base / filename).is_file():                      # in this folder or a parent
            return base
        hit = next(base.glob(f"**/{filename}"), None)        # in a subfolder
        if hit:
            return hit.parent
    raise FileNotFoundError(f"{filename} not found from {here} upwards")

tutorial_dir = find_tutorial_dir()
if str(tutorial_dir) not in sys.path:
    sys.path.append(str(tutorial_dir))                       # also fixes the ModuleNotFoundError

print("tutorial_dir:", tutorial_dir)

sys.path.insert(0, str(tutorial_dir))

from windows_setup import setup_local_phenome

REPO_ROOT = setup_local_phenome(start=tutorial_dir, verify_imports=True)
print("Repository root:", REPO_ROOT)

from fucci_dataset_utils import (
    FUCCI_SUBSET_CONFIGS,
    prepare_fucci_subset,
    resolve_fucci_roots,
)

# Local repository / Windows setup
from windows_setup import setup_local_phenome

REPO_ROOT = setup_local_phenome(verify_imports=True)
print("Repository root:", REPO_ROOT)
print("✓ Local environment configured.")


#####################################################################################################
#initialize the FUCCI dataset and prepare the data for training

# MODIFIED --------------------------------------------------------

# @title (Run this cell) Initialize environment & check GPU
import importlib
import sys
import zipfile
from pathlib import Path
import numpy as np
import ipywidgets as widgets
import pandas as pd
import requests
import torch
from IPython.display import clear_output, display
from visualization_utils import display_dataset_image

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# Import project and dataset helpers from the companion modules
from phenome import PhenoMe, load_dinov2_model, make_dataframe_metadata_fn
import fucci_dataset_utils

if IN_COLAB:
    import plotly.io as pio
    pio.renderers.default = "colab"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
else:
    print("ℹ Using CPU. In Colab, go to Runtime → Change runtime type → T4 GPU for faster processing.")

# Shared session state
pheno = None
file_df = None
metadata_df = None
model_wrapper = None
using_toy_dataset = False
active_toy_config = None
explorer = None

_SKIP_COLUMNS = {
    "file_path", "mask_path", "filename", "id", "img_path",
    "image_path", "image_crop", "image_index", "_internal_group",
}
_PREFERRED_COLUMNS = ("drug_name", "phase", "cell_cycle", "condition", "treatment", "drug", "group", "timepoint", "time")

TOY_DATASETS = {
    "ecoli": {
        "label": "Use Toy E. coli Dataset (Default)",
        "url": (
            "https://upvehueus-my.sharepoint.com/:u:/g/personal/aitor_gonzalezm_ehu_eus/"
            "IQCBYEL7E_-NTZZeIsBhwwG8AbI9BucCBAgaPacYqXjDsA4?download=1"
        ),
        "zip_name": "ecoli_dataset.zip",
        "output_dir": "./toy_dataset_ecoli",
        "images_folder": "Ecoli_images",
        "masks_folder": "Ecoli_masks",
        "extensions": [".tif"],
        "pad_size": 168,
        "channel_mode": "split",
    },

    # --- MODIFIED: Local FUCCI toy datasets -----------------------------
    "fucci": {
        "label": "Use Local FUCCI Dataset (fucci_datasets)",
        "source_type": "local_fucci",
        "default_subset": "test",
        "images_folder": "FUCCI_images",
        "masks_folder": "FUCCI_masks",
        "extensions": [".png", ".tif", ".tiff"],
        "pad_size": None,
        "channel_mode": "combined",
    },
    # --------------------------------------------------------------------
}

def has_embeddings():
    return pheno is not None and pheno.results.embeddings is not None and len(pheno.results.embeddings) > 0

def get_condition_columns():
    """Return available experimental condition and grouping columns."""
    candidate_cols = []
    if file_df is not None:
        candidate_cols = [c for c in file_df.columns if c not in _SKIP_COLUMNS]
    elif pheno is not None:
        candidate_cols = [k for k in pheno.get_available_metadata_keys() if k not in _SKIP_COLUMNS]

    total = len(file_df) if file_df is not None else (pheno.results.n_images if pheno is not None else 0)
    valid_cols = []
    for col in candidate_cols:
        if file_df is not None and col in file_df.columns:
            n_unique = file_df[col].nunique(dropna=True)
        elif pheno is not None and pheno.results.metadata:
            vals = [m.get(col) for m in pheno.results.metadata if isinstance(m, dict) and col in m]
            n_unique = len(set(vals))
        else:
            n_unique = 0
        # Exclude columns where almost every row is unique (like image identifiers/hashes)
        if total > 10 and n_unique >= total * 0.95:
            continue
        if n_unique >= 1:
            valid_cols.append(col)
    return valid_cols

def preferred_column(columns):
    for name in _PREFERRED_COLUMNS:
        if name in columns:
            return name
    return columns[0] if columns else None

def get_prototype_options():
    cols = get_condition_columns()
    if not cols:
        return [("No condition columns found", "")]
    options = []
    for col in cols:
        n_unique = file_df[col].nunique(dropna=True) if (file_df is not None and col in file_df.columns) else None
        label = f"{col} ({n_unique} conditions)" if n_unique else col
        options.append((label, col))
    return options

def get_outlier_options():
    cols = get_condition_columns()
    options = [("All images (dataset-wide)", "all")]
    for col in cols:
        n_unique = file_df[col].nunique(dropna=True) if (file_df is not None and col in file_df.columns) else None
        label = f"{col} ({n_unique} groups)" if n_unique else col
        options.append((label, col))
    return options

def refresh_column_menus():
    """Update condition dropdowns across Step 5 and Step 6 if they are already created."""
    cond_dropdown = globals().get("condition_name")
    if cond_dropdown is not None:
        opts = get_prototype_options()
        pref = preferred_column(get_condition_columns())
        cond_dropdown.options = opts
        valid_values = [v for _, v in opts if v]
        if pref in valid_values:
            cond_dropdown.value = pref
        elif valid_values:
            cond_dropdown.value = valid_values[0]

    outlier_dropdown = globals().get("groupby_condition")
    if outlier_dropdown is not None:
        opts = get_outlier_options()
        current = outlier_dropdown.value
        outlier_dropdown.options = opts
        valid_values = [v for _, v in opts]
        outlier_dropdown.value = current if current in valid_values else "all"

def processing_batch_size():
    name = getattr(model_wrapper, "model_name", "") or ""
    gpu = device.type == "cuda"
    if "vitg" in name:
        return 4 if gpu else 1
    if "vitl" in name:
        return 8 if gpu else 2
    return 32 if gpu else 8


def setup_toy_dataset(dataset_key, fucci_subset=None, max_tracks=25, frame_stride=2):
    """
    Resolve the root directory and config for a built-in or local FUCCI dataset.
    For 'fucci', prepares and loads the selected subset directly from disk (no URL/zip).
    """
    cfg = TOY_DATASETS[dataset_key]

    # 1. Local FUCCI branch: prepare/load directly from fucci_datasets/<fucci_subset>
    if cfg.get("source_type") == "local_fucci":
        subset = fucci_subset or cfg.get("default_subset", "test")
        fucci_utils = importlib.reload(fucci_dataset_utils)
        raw_root, out_root = fucci_utils.resolve_fucci_roots()
        _, meta_path = fucci_utils.prepare_fucci_subset(
            subset,
            raw_root=raw_root,
            out_root=out_root,
            max_tracks=max_tracks,  # adjust or set to None for all tracks
            frame_stride=frame_stride, # adjust (1 = every frame, 5 = every 5th frame)
        )
        generated_metadata = pd.read_csv(meta_path)
        expected_label_columns = {"fucci_label_0", "fucci_label_1"}
        missing_label_columns = expected_label_columns.difference(generated_metadata.columns)
        if missing_label_columns:
            raise RuntimeError(
                f"FUCCI helper {fucci_utils.__file__} generated metadata without "
                f"label columns: {sorted(missing_label_columns)}"
            )
        root_path = Path(meta_path).parent  # .../fucci_toy_datasets/<subset>
        print(f"Using local FUCCI subset '{subset}' at {root_path}")
        return str(root_path), cfg

    # 2. Remote URL / zip branch (used for E. coli toy dataset)
    output_path = Path(cfg["output_dir"])
    output_path.mkdir(exist_ok=True, parents=True)
    images_folder = cfg["images_folder"]

    existing = list(output_path.glob(f"**/{images_folder}"))
    if existing:
        print(f"Found existing dataset at {existing[0].parent}")
        return str(existing[0].parent), cfg

    url_or_path = cfg["url"]
    zip_name = cfg["zip_name"]
    zip_path = output_path / zip_name
    if not zip_path.is_file():
        print(f"Downloading {dataset_key} dataset...")
        r = requests.get(url_or_path, stream=True)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(output_path)

    extracted = list(output_path.glob(f"**/{images_folder}"))
    if extracted:
        return str(extracted[0].parent), cfg

    raise RuntimeError(f"Failed to setup dataset {dataset_key}")


print("✓ Environment initialized. Proceed to Step 1.1.")

#loading the DINOv2 model (ViT-G/14) for feature extraction

model_wrapper = load_dinov2_model(device=device)


import os, getpass
from pathlib import Path

# Scratch directory of whoever runs this: $SCRATCH if set, else /scratch/<username>
scratch = Path(os.environ.get("SCRATCH") or f"/scratch/{getpass.getuser()}")

split = "train"
root_path = scratch / "fucci_toy_datasets" / split
images_dir = root_path / "FUCCI_images"
meta_path = root_path / "metadata.csv"      # the metadata CSV (see the note below)

print(images_dir, images_dir.is_dir())
print(meta_path, meta_path.is_file())

raw_root, out_root = fucci_dataset_utils.resolve_on_gpu_fucci_roots()

#run if the data have not been loaded yet

images_dir, meta_path = prepare_fucci_subset(
    "train",
    raw_root=raw_root,
    out_root=out_root,
    max_tracks=None,  # all tracks
    frame_stride=1,
    clean_output=True,
    reuse_existing=False,
)

# Assumes meta_path and images_dir were set by the FUCCI preparation cell.
pheno = PhenoMe(device=device, seed=42, use_gpu_for_dr=True)

root_path = Path(meta_path).parent
metadata_df = pd.read_csv(meta_path)
metadata_fn = make_dataframe_metadata_fn(metadata_df)
cfg = TOY_DATASETS["fucci"]
masks_dir = root_path / cfg["masks_folder"]

file_df = pheno.find_files(
    str(images_dir),
    extensions=cfg["extensions"],
    metadata_fn=metadata_fn,
    mask_dir=str(masks_dir) if masks_dir.is_dir() else None,
)

active_dataset_mode = "fucci"
active_dataset_subset = "train"
using_toy_dataset = True
active_toy_config = cfg

print("Selected mode:", active_dataset_mode)
print("Loaded subset:", active_dataset_subset)
print("Number of images:", len(file_df))
print("Toy dataset:", using_toy_dataset)

from pathlib import Path
import random
import numpy as np
import tifffile
from PIL import Image

if active_dataset_mode is None or file_df is None or len(file_df) == 0:
    print("Please load a dataset first.")
else:
    path_col = next(
        (c for c in ("file_path", "image_path", "img_path", "filename") if c in file_df.columns),
        None,
    )
    if path_col is None:
        raise KeyError(f"Aucune colonne de chemin trouvée dans file_df : {list(file_df.columns)}")

    # Choses a random row in file_df
    chosen_row = file_df.sample(n=1).iloc[0]
    img_path = Path(chosen_row[path_col])
    suffix = img_path.suffix.lower()
    last_sampled_row = chosen_row

    frame_info = ""
    if suffix == ".npy":
        arr = np.load(img_path, allow_pickle=False)
        # Choses a random frame if the structure is (T, C, H, W)
        if arr.ndim == 4 and arr.shape[0] > 0:
            t_idx = random.randrange(arr.shape[0])
            sample_img = arr[t_idx]
            frame_info = f", frame {t_idx}"
        else:
            sample_img = arr
    elif suffix in {".tif", ".tiff"}:
        sample_img = tifffile.imread(img_path)
    else:
        sample_img = np.asarray(Image.open(img_path))

    cell_label = f"{img_path.name}{frame_info}"
    if "track_id" in chosen_row and chosen_row["track_id"] is not None:
        cell_label += f" — track {chosen_row['track_id']}"

    if active_dataset_mode == "fucci":
        print(f"Displaying FUCCI dataset — subset: {active_dataset_subset} ({cell_label})")
        display_dataset_image(
            sample_img,
            dataset_name="fucci",
            title=f"FUCCI — {active_dataset_subset} ({cell_label})",
        )
    elif active_dataset_mode == "ecoli":
        print(f"Displaying E. coli dataset ({cell_label})")
        display_dataset_image(
            sample_img,
            dataset_name="ecoli",
            title=f"E. coli — {cell_label}",
        )
    else:
        print(f"Displaying custom dataset ({cell_label})")
        display_dataset_image(
            sample_img,
            title=f"Custom — {cell_label}",
        )

import os, getpass
from pathlib import Path
import numpy as np
import tifffile as tiff

selected_split = "train"  # Change to the split you want, e.g. "test"

scratch = Path(os.environ.get("SCRATCH") or f"/scratch/{getpass.getuser()}")
assert scratch.is_dir(), f"Scratch not found: {scratch}"

raw_root, _ = fucci_dataset_utils.resolve_fucci_roots()
dataset_dir = Path(raw_root) / selected_split / "images"
output_dir = scratch / "fucci_toy_datasets" / selected_split / f"{selected_split}_tiff"
output_dir.mkdir(parents=True, exist_ok=True)

npy_files = sorted(dataset_dir.rglob("*.npy"))
n_done = n_skipped = 0

for file in npy_files:
    output_file = output_dir / file.relative_to(dataset_dir).with_suffix(".tiff")
    if output_file.exists() and output_file.stat().st_size > 0:
        n_skipped += 1
        continue

    output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_file.with_name(output_file.name + ".part")
    tiff.imwrite(tmp, np.load(file))
    tmp.rename(output_file)
    n_done += 1

print(f"Converted {n_done} files, skipped {n_skipped} already done -> {output_dir}")

