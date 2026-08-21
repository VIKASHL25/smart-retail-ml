# Smart Product Pricing — Amazon ML Challenge 2025

A multimodal deep learning solution that predicts product prices from **catalog text** and **product images**, built for the Amazon ML Challenge 2025.

**Team:** SmartVisionAI — Mohan, Shashi, Vikas HL

---

## Problem Statement

Given a product's catalog description (`catalog_content`) and its image (`image_link`), predict the product's price. This is framed as a **regression problem** on real, noisy e-commerce data — descriptions vary wildly in quality and length, and a portion of image links are broken or unreachable.

---

## Approach

We use a **multimodal fusion model** that combines a text branch and an image branch:

```
catalog_content ──► Tokenizer → Embedding → GlobalAveragePooling → Dense(128)
                                               │
                                               ▼
image_link ───────► ResNet50 (ImageNet) → GlobalAveragePooling → Dense(256)
                                               │
                                               ▼
                                   Concatenate → Dense(128) → Dropout(0.3) → Output(price)
```

**Text pipeline:** Tokenization + padding (vocab size 10,000, max sequence length 50) → Embedding (dim 128) → GlobalAveragePooling1D → Dense(128, relu).

**Image pipeline:** Images resized to 224×224 and passed through a fine-tuned ResNet50 (ImageNet weights) → Dense(256, relu) → Dropout(0.3). Product images that failed to download or load are substituted with a zero array so the pipeline doesn't break on missing data.

**Fusion:** The text and image representations are concatenated, passed through Dense(128, relu) → Dropout(0.3), and mapped to a single output neuron for price.

**Key preprocessing decision:** Prices are heavily right-skewed, so we apply a `log1p` transform before training and invert it (`expm1`) on predictions — this stabilized training considerably compared to predicting raw price.

Training used MSE loss, Adam optimizer (lr = 1e-4), and EarlyStopping (patience = 5, monitored on validation loss).

---

## Results

Evaluated on a held-out test set of 5,000 samples:

| Metric | Value |
|---|---|
| R² Score | 0.58 |
| SMAPE | 36% |

These numbers reflect a genuinely hard problem — price is influenced by factors (brand reputation, seller, promotions) that aren't fully captured by text and images alone, so we treat this as a solid baseline rather than a finished product.

---

## Repository Structure

```
amazon-ml-2025/
├── data/
│   ├── dataset/                     # sample train/test CSVs
│   └── predicted_prices_test.csv    # model predictions on test set
├── docs/
│   └── ML_Challenge_2025_Report.md  # full write-up: methodology, EDA, results
├── notebooks/
│   └── Notebook.ipynb               # end-to-end pipeline: data prep → training → evaluation
└── README.md
```

---

## Setup

```bash
git clone https://github.com/VIKASHL25/amazon-ml-2025.git
cd amazon-ml-2025
pip install -r requirements.txt
```



## Usage

1. Place `train.csv` and `test.csv` (columns: `sample_id`, `catalog_content`, `image_link`, `price`) in the project root.
2. Run `notebooks/Notebook.ipynb` top to bottom. It will:
   - Download product images into `images/train/` and `images/test/`
   - Tokenize and pad catalog text
   - Train the fusion model
   - Evaluate on the test set and save predictions to `predicted_prices_test.csv`

---

## What We'd Improve With More Time

- Cross-validate rather than rely on a single train/test split
- Try additional image backbones (EfficientNet) and compare against ResNet50
- Use a proper text encoder (pretrained embeddings or a small transformer) instead of a trained-from-scratch embedding layer
- Log and report the number of failed image downloads, since these currently fall back silently to zero arrays
- Add ablations: text-only vs image-only vs fused, to quantify how much each modality actually contributes

---

