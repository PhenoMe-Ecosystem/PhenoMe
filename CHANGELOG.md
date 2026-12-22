# Changelog

All notable changes to PhenoMe are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [1.5.4] – 2026-12-22

### Added

- `apply_dataset_filter()` to include or exclude images by metadata while keeping paths, metadata, properties, and embeddings aligned.
- Automatic padding size for `process_images()` (now the default), plus `verbose=False` on `inspect_data()` to suppress progress and logs.

### Changed

- Updated the documentation, API reference, tutorials, and developer guidance; added LLM manifest generation and refreshed documentation build dependencies.

## [1.5.3] – 2026-11-10

### Added

- `resize_size` and `pad_size` take an int (square side) or `(height, width)` on `process_images` and `process_temporal_images`. Padding is applied on each axis that is shorter than that minimum. Checkpoints store a rectangle as `"HxW"`.
- STED-FM synaptic-protein example (`Notebooks/examples/sted_fm_synaptic_proteins.ipynb`), with helpers in `Notebooks/examples/sted_fm_utils/`.
- Paper reproducibility guide. The README cites the bioRxiv preprint.

### Changed

- **Breaking:** `compute_reference_distances(..., mode="all_to_all")` is now `mode="nearest"`. Each image gets the minimum distance to a reference image. A reference image is compared with the other reference images, so its distance is not zero, and it stays in the returned table and plot. `mode="all_to_all"` raises `ValueError`.

## [1.5.2] – 2026-10-21

### Changed

- Repository and documentation links use the PhenoMe-Ecosystem organization. The repository is `https://github.com/PhenoMe-Ecosystem/PhenoMe`. The docs site is `https://phenome-ecosystem.github.io/PhenoMe/`.

## [1.5.1] – 2026-10-20

### Added

- `find_files` and `set_file_df` copy paths and metadata into `results`, so `plot_image_by_index` and `get_image_info` work before embeddings or properties.
- `plot_image_by_index` accepts several indices and draws them in one row. With `return_fig=True`, that call returns a list of image arrays.
- `compute_properties` uses that catalog and does not require embeddings.
- MCP tools `get_api_symbol`, `troubleshoot`, `validate_analysis_code`, and `get_version_info`.
- The publish workflow installs the built wheel and imports `phenome`.

### Changed

- Images that fail to load during `process_images` leave the catalog, so the remaining rows stay aligned. `reset_properties` keeps one empty dict per image.
- A missing-embeddings error mentions `source="properties"` when properties are already present.
- **Breaking:** `collate_fn` returns `(batch_tensor, items, failed_items)`. A batch that fails entirely is `(None, failed_items, failed_items)`.
- `phenome[full]` installs TorchDR and PyKeOps together. PyKeOps is still skipped on Windows.
- Install pins live in `pyproject.toml`. The separate requirements text files are removed.
- CI runs the smoke test on Linux (Python 3.12), macOS (Python 3.13), and Windows (Python 3.12).
- Guides and notebooks show a plot right after `find_files` and a ResNet18 wrapper. Assistant instructions treat a notebook as the usual analysis and check counts, labels, and values after each step.

## [1.5.0] – 2026-10

### Added

- `create_colab_interactive_explorer()` shows Embedding and Appearance controls in Google Colab, with an SVG scatter and click-to-image.
- Progress bars, or a one-line status when there is nothing to count, for clustering, dimensionality reduction, correlations, reference distances, outlier detection, prototypes, and group enrichment.
- GitHub Actions workflow publishes the package to PyPI.

### Changed

- Default logs are the message only. `logging.getLogger("phenome").setLevel(logging.DEBUG)` adds the level and logger prefix. A handler or format you already set is left as-is.
- A fully processed checkpoint logs only the embedding pipeline on resume.
- **Breaking:** `create_interactive_explorer()` is for local Jupyter notebooks. It no longer accepts `colab`, no longer detects Colab, and raises `RuntimeError` there. Use `create_colab_interactive_explorer()`, which is built only for Colab.
- **Breaking:** `plot_image_by_index(..., return_fig=True)` returns the displayed image as a NumPy array, not a matplotlib figure. A requested mask overlay is composited onto that array.
- Recommended install is `pip install phenome` (PyTorch included).
- Getting Started install check is a `python3 -c` shell command.
- Example notebooks: unified BBBC021 metadata, a revised BBBC014 example, an E. coli timecourse paper figure, and a Colab-ready interactive quickstart.

### Fixed

- Colab uses `create_colab_interactive_explorer()`. Compute and click-to-image run inside the widget callback so the plot and the side image show up.
- Interactive explorer keeps scatter markers visible when the color mapping changes after a click, box, or lasso selection.

## [1.4.1] – 2026-09

### Added

- Processing pipeline: ordered steps are logged at INFO during `process_images`, `process_temporal_images`, and `compute_properties`. Reprint with `print_processing_pipeline()` or inspect `get_processing_pipeline()`. Embedding and property steps are stored in `/processing_pipeline` and restored on `load_results` (temporal stays session-only). Default HTML reports are unchanged.
- Sampled preflight before embedding work: warnings for risky settings (including ImageNet Normalize on data already in 0–1), and `ProcessingPreflightError` when sampled images cannot be processed.
- Optional `preprocessing_description` and `transformations_description` so custom callables appear in the pipeline log.
- Dev extra includes pytest; CI runs `tests/` compatibility and core-pipeline smokes (`python -m pytest`).

### Changed

- `inspect_data()` reports native stored dtypes, not the float32 cast used by `read_image`.

## [1.4.0] – 2026-08

### Added

- Optional MCP extra (`pip install "phenome[mcp]"`) and `phenome-mcp` stdio server: search docs/recipes, list the public API, inspect a folder (no embeddings), and format an exported config JSON
- Silent run log of pipeline steps; opt-in dump via `get_run_settings()`, `export_methods_markdown()`, richer `export_experiment_config()` JSON, and `generate_report(..., include_run_settings=True)`
- Agent/docs surface: `AGENTS.md`, [Using with LLMs](/PhenoMe/guides/using-with-llms/), [MCP for PhenoMe](/PhenoMe/guides/mcp/), and `llms.txt` / `llms-small.txt` / `llms-full.txt` on the docs site
- `sample_size` on dimensionality-reduction plots so large sessions can subsample before loading embeddings
- `channel_names` on `find_files` / `set_file_df` so multi-channel properties use labels like `_DAPI` instead of `_ch0`
- Optional `progress_callback` on `process_images` and `compute_properties` for GUI/notebook progress bars (`phenome.utils.report_progress`)

### Changed

- Checkpoint resume matches paths with portable keys (suffix/basename) only when the key is unique on both the session and the checkpoint
- Property checkpoints can resume into a larger file: session rows map onto checkpoint indices, extra checkpoint keys are kept, and additive properties merge instead of wiping the table
- **Breaking:** `find_files` fails closed on duplicate sample `id` values (distinct files must have distinct ids)
- **Breaking:** multi-channel groups require integer `channel_index` values `0..n-1` with no gaps
- **Breaking:** `correct_batches` maps blank/NaN batch labels to `__missing__` and integer-like floats to `str(int)`
- **Breaking:** temporal data from `process_temporal_images()` is in-memory only; checkpoints never store those rows as embeddings or properties. `save_results` now skips them on both sides.
- Default `Normalize` channel count follows dataset output when `force_rgb=False` (split → 1, explicit `channels` → `len(channels)`)
- `collate_fn` keeps failed sample identities as `(None, item)` instead of dropping the row silently
- Docs site copy, generated API pages, and the function-location guide updated for the new methods

### Fixed

- Sequential `compute_properties(..., checkpoint_path=..., n_jobs=1)` no longer crashes after `save_every` images (`tqdm` had replaced the indexable path list)
- Aligned property resume no longer clears and rewrites the full HDF5 property table on every incremental flush (rewrite once at finalize)
- Portable path matches no longer drop property rows when session and checkpoint canonical paths differ
- `generate_report()` no longer overwrites existing `compute_clustering()` labels with report defaults (`n_clusters=5`); it only pre-computes clustering when none are stored
- HTML report table headers and cluster labels are escaped
- Default log level is unchanged: per-sample load/property failures stay at DEBUG
- API doc generation still writes the narrative API pages if only the function-location guide fails

## [1.3.0] – 2026-06

### Added

- `PhenoMe.load_embeddings()` and `PhenoMe.load_properties()` – load separate embeddings and properties HDF5 checkpoints into one pipeline (e.g. `*_embeddings.h5` then `*_properties.h5`)

### Changed

- **Breaking:** `PhenoMeResults` is attribute-only (`results.embeddings`, `results.img_path`, …); dict-style `__getitem__`, `get`, `keys`, etc. removed
- **Breaking:** Absent or lazy embeddings are `None`, not `[]`
- **Breaking:** `CheckpointManager.write_results_to_hdf5` requires `PhenoMeResults` (not a plain dict)
- **Breaking:** HDF5 checkpoints must store internal tracking flags under `/internal`; keys embedded only in `/properties` are no longer migrated on load
- **Breaking:** Multivariate interpretability display helpers accept `DataFrame` + meta dict only (no dict/tuple result shims)
- Metadata discovery uses `file_path` only (no `filepath` alias)
- Cluster metadata in reports uses lowercase `cluster` only (no `Cluster` alias)
- `normalize_by_dtype_max` and `TypeMaxNorm` share `resolve_intensity_scale`; signed integer images use min-max scaling to [0, 1]
- Split-channel embedding extraction L2-normalizes each channel vector before concatenation

### Fixed

- Signed integer images no longer divide by dtype max without shifting negative values

## [1.2.0] – 2026-05

### Added

- `phenome.core.dataframe_contract` – Tier-A helpers (`per_image_dataframe`, `IMAGE_INDEX`, …)
- `export_experiment_config()` – Export experiment configuration to JSON for reproducibility
- `envs/` – Conda and pip environment files
- `CONTRIBUTING.md`, `CHANGELOG.md`
- API doc: [Results DataFrames](/PhenoMe/advanced/api/results-dataframes/)

### Changed

- **Breaking:** Unified per-image API DataFrames on Tier A: `image_index`, `image_path`, `image_name`, raw metadata keys
- **Breaking:** Slim default per-image returns: `compute_properties`, `compute_clustering`, and `compute_reference_distances` omit metadata columns unless `include_metadata=True`; use `export_dataset_table()` for full tables
- **Breaking:** `compute_clustering` columns `idx`/`path` → `image_index`/`image_path`
- **Breaking:** `detect_outliers` columns `idx`/`file_path` → `image_index`/`image_path`
- **Breaking:** `find_prototypes` uses `image_index` and `rank_in_group` (was `prototype_index`)
- **Breaking:** `analyze_group_enrichment` metric columns snake_case (`property`, `score`, `mean_group`, …)
- **Breaking:** `compute_component_correlation` returns `property` + `component_1`, … columns
- **Breaking:** `compute_reference_distances` and `compute_multivariate_interpretability` return a DataFrame by default; use `return_meta=True` for `(df, meta)` or `(df, meta, fig)` with `return_fig=True`
- **Breaking:** `get_image_info` keys `image_index`, `image_name`, `image_path`
- **Python 3.12+** required
- Unified logging in validation and DR modules

### Fixed

- Interactive explorer color-by cardinality across full dataset
- `prepare_embedding_dataframe` unions property keys across all rows
- `build_export_dataframe` skips misaligned distance columns with a warning
- Centroid reference distances batched for GPU memory
- Checkpoint alignment and TorchDR fallback behavior

## [1.1.0] – 2026-03

### Added

- Lazy embedding loading for large datasets
- Temporal images support (process_temporal_images)
- Plugin registries for properties, metadata extractors, report sections
