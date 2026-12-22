---
title: "Data preprocessing"
description: Prepare microscopy images for embedding extraction and choose channel, padding, and resize settings.
sidebar:
  order: 1
---

Image preprocessing makes images compatible with a vision model. The defaults are a useful starting point, but check the images and channels first because resizing and intensity scaling can change the signal presented to the model.

## Inspect before processing

After `find_files()`, preview several images and call `inspect_data()`. Check image dimensions, channel counts, unreadable files, and image-mask shape matches. These checks help distinguish a data issue from a model-processing issue. See the [Inspect your images tutorial](https://github.com/PhenoMe-Ecosystem/PhenoMe/blob/main/Notebooks/tutorials/02_inspect_your_images.ipynb) for a walkthrough.

## Main processing choices

| Parameter | What it controls | Guidance |
|---|---|---|
| `channel_mode` | Whether channels are processed one at a time (`"split"`) or combined (`"combined"`). | `"split"` is the default and is usually suitable for fluorescence channels with distinct biological meaning. `"combined"` treats channels as one image, which can suit RGB images. |
| `channels` | Which channel indices to use. | Leave as `None` to use all available channels, or list the indices relevant to the analysis. |
| `resize_size` | Final spatial size before the model. | Default is `224` (224 × 224). An integer sets a square; `(height, width)` sets a rectangular target. Use `None` to skip resizing. |
| `pad_size` | Minimum height and width before resizing. | Default is `"auto"`. An integer sets a square minimum; a pair sets the minimum per axis. Use `None` to disable padding. |
| `preprocessing_fn` | Optional per-image NumPy operation before channel handling and standard transforms. | Use for a justified image-specific operation such as contrast adjustment. Keep its output a valid image array. |
| `custom_transformations` | A custom PyTorch transform pipeline replacing the default scaling, padding, resizing, and ImageNet normalization steps. | Use when the model requires its own input preparation. Define the full expected transform sequence. |

With the defaults, PhenoMe converts the image to a tensor, scales integer image values with `TypeMaxNorm` (values already at or below 1 are left unchanged), pads if needed, resizes to 224 × 224, then applies ImageNet mean and standard deviation normalization. In split mode, each channel is passed through the model separately; embeddings are L2-normalized per channel by default before concatenation. `force_rgb=True` converts grayscale input to RGB for models that expect three channels.

## How automatic padding works

`pad_size="auto"` examines the images selected for processing, including `filters` and `exclude`. It finds the largest image height and largest image width, then chooses the larger of those two values as a square minimum. For example, if the selected images reach 320 pixels high and 480 pixels wide, auto padding uses 480 × 480 as the minimum.

Each image is padded with black only along axes shorter than that minimum; padding never crops an image. Padding happens before resizing. With the default `resize_size=224`, the padded images are then resized to 224 × 224. If all selected images are smaller than 224 pixels on both axes, this final resize can still enlarge them. Resizing to a square can also change the aspect ratio. For a rectangular workflow, choose matching `(height, width)` values for `pad_size` and `resize_size`.

## Example

```python
pheno.process_images(
    model_wrapper,
    channel_mode="split",
    channels=None,
    pad_size="auto",
    resize_size=224,
)
```

Keep the preprocessing settings the same when comparing groups or continuing a run. PhenoMe records the effective settings in its processing pipeline; inspect them with `get_processing_pipeline()` or `print_processing_pipeline()`. For custom functions, set `preprocessing_description` or `transformations_description` so the recorded pipeline explains what the function does.

See the [`process_images` API reference](/PhenoMe/advanced/api/pipeline/#api-phenome-process_images) and the [custom model and preprocessing tutorial](https://github.com/PhenoMe-Ecosystem/PhenoMe/blob/main/Notebooks/tutorials/06_custom_model_and_preprocessing.ipynb) for advanced transforms.
