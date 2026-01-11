# Images — Dataset assets

This folder contains the image assets used by the Amazon product price prediction project.

This document describes the folder layout, file naming conventions, recommended preprocessing, and quick usage notes so collaborators can reuse the images consistently.

## Contents

- `train/` — training images organized for model development.
- `test/` — test images used for evaluation or inference.
- `README.md` — this file.

> Note: Images are not versioned in this repository. If you add or update image files, include a short note in the project changelog or dataset manifest.

## Directory structure

Expected layout inside this directory:

```
images/
    README.md
    train/
        <image files>.jpg/png
    test/
        <image files>.jpg/png
```

If your training pipeline expects class subfolders (for classification-like workflows), create them under `train/` (e.g., `train/classA/`, `train/classB/`). The current project uses a CSV-driven lookup (`train.csv` / `test.csv`) to map product rows to image filenames.

## Naming conventions

- Prefer deterministic, ASCII filenames without spaces. Use underscores or hyphens as separators (e.g., `B00012345_front.jpg`).
- Keep file extensions lowercase (`.jpg`, `.png`).
- If you have multiple views, include a suffix (e.g., `_front`, `_side`, `_packaging`).

## Recommended preprocessing

Apply deterministic preprocessing before feeding images to models. Example guidelines used in this project:

- Resize images to a fixed short side then center-crop, or resize directly to 224×224 for quick experiments.
- Convert to RGB (3 channels). Drop alpha channels if present.
- Normalize pixel values to [0, 1] or to ImageNet mean/std if using ImageNet-pretrained backbones.
- Optional augmentations (training only): random crop, horizontal flip, random brightness/contrast, small rotation (±10°).

Quick example (Python + Pillow / NumPy):

```python
from PIL import Image
import numpy as np

def load_and_preprocess(path, size=(224,224)):
        img = Image.open(path).convert('RGB')
        img = img.resize(size, Image.BILINEAR)
        arr = np.asarray(img).astype('float32') / 255.0
        return arr
```

If you use the project's notebooks (`Notebook.ipynb`) or `gpu.py`, check them for matching preprocessing pipelines so training and inference stay consistent.

## How images map to tabular data

The repository includes `train.csv` and `test.csv`. Each row describing a product should contain a column (often labeled `image` or `image_path`) that maps to a filename in this `images/` folder. Confirm column names in the notebook or data loading code before changing the image layout.

## Performance and storage tips

- Use JPEG with quality 85–92 for a balance of size and fidelity.
- If disk IO is a bottleneck, consider converting to TFRecords, LMDB, or a cached HDF5 dataset for faster streaming during training.

## Licensing and provenance

Document the source and license for all images you add. If the images are scraped or derived from third-party sources, include a `DATA_LICENSE.txt` or add a short note in the root `README.md` describing allowed use and attribution requirements.

## Troubleshooting

- Corrupt/unsupported images: run a quick validation script to open all images and log failures before training.
- Mixed formats: normalize extensions and color modes during ingestion.

## Next steps / suggestions

- Add a small `images/manifest.csv` listing filename, original source, resolution, and any manual labels or notes.
- Optionally include a `scripts/` folder with simple helpers (e.g., `validate_images.py`, `make_manifest.py`) to automate common tasks.

---

If you'd like, I can also add a small `scripts/validate_images.py` utility and an `images/manifest.csv` starter file. Tell me which you'd prefer next.

# images/ — README

Project: ML AMAZON 25000 dataset — images folder

## Purpose
This README documents the images directory contents and conventions for using the image assets in training, validation, and inference.

## Dataset summary
- Total images: ~25,000 (see dataset manifest or parent README for exact counts).
- Purpose: supervised classification / object recognition tasks on Amazon product images.

## Directory layout
- images/
    - train/        — training images (one subfolder per class or flat with label file)
    - val/          — validation images
    - test/         — test images (optional)
    - thumbnails/   — optional smaller previews
    - metadata.csv  — optional CSV mapping filenames → labels / attributes
    - README.md     — this file

Adjust paths if your repository uses a different split.

## Filenames & labeling
- Filenames: descriptive or hashed (e.g., 00001234.jpg).
- Label sources:
    - folder-based: images/<split>/<class_name>/*.jpg — class inferred from folder name
    - CSV-based: metadata.csv contains columns like `filename,label,split`
- Keep filenames unique across splits or ensure metadata disambiguates.

## Image format & specs
- Common formats: JPEG (.jpg), PNG (.png)
- Typical size: variable; common preprocessing resizes to 224×224 or 256×256 depending on model
- Color: RGB

## Class balance & metadata
- Check metadata.csv for class counts and additional attributes (brand, category, ASIN).
- If class imbalance exists, consider sampling, class weights, or augmentation.

## Usage tips
- Use a dataset loader that supports folder or CSV labeling (PyTorch ImageFolder, tf.data, fastai, etc.).
- Recommended preprocessing:
    - Resize (shorter side) → center or random crop to model input size
    - Normalize with ImageNet mean/std if using a pretrained backbone
    - Augment (random flip, color jitter, random crop) for training

Example (PyTorch):
```python
from torchvision import transforms, datasets
transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
dataset = datasets.ImageFolder('images/train', transform=transform)
```

## Notes
- Do not modify filenames referenced in metadata.csv unless you update the CSV.
- Keep directory permissions consistent if using shared storage.
- If images are large, consider storing derivatives (resized) to speed up training.

## License & citation
- See parent project README or metadata for license and citation information. Respect data usage and privacy constraints.

If you need a custom README variant (flat CSV labels, class list, or example scripts), specify the desired prototype.