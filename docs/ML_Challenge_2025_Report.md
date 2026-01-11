
# ML Challenge 2025: Smart Product Pricing Solution

**Team Name:** SmartVisionAI  
**Team Members:** Mohan, Shashi, Vikas HL  
**Submission Date:** October 2025  

---

## 1. Executive Summary

We developed a **multimodal deep learning model** that predicts product prices using both **catalog text content** and **product images**. Our solution combines **text embeddings** and **ResNet50-based visual features**, achieving strong generalization on unseen data. The key innovation lies in the **fusion of textual and visual representations** to capture richer pricing signals.

---

## 2. Methodology Overview

### 2.1 Problem Analysis

We interpreted the task as a **regression problem**, where the goal is to predict a continuous variable (`price`) from multimodal inputs.  
During **Exploratory Data Analysis (EDA)**, we found:
- Product descriptions (`catalog_content`) contain strong semantic cues (brand, material, category).  
- Images provide key visual signals (design, color, style).  
- Prices follow a **right-skewed distribution**, so we applied a **log transformation** for numerical stability.

**Key Observations:**
- Some image URLs were invalid; handled using default zero arrays.  
- Log scaling improved training stability.  
- Image fine-tuning boosted feature relevance for pricing.

---

### 2.2 Solution Strategy

**Approach Type:** Multimodal Hybrid (Text + Image)  
**Core Innovation:** Fusion of **ResNet50 (image features)** with **LSTM-style embeddings (text features)** using a **fully connected fusion network**.

---

## 3. Model Architecture

### 3.1 Architecture Overview

```
catalog_content ──► Tokenizer → Embedding → GlobalAveragePooling → Dense(128)
                                               │
                                               ▼
image_link ───────► ResNet50 (ImageNet) → GlobalAveragePooling → Dense(256)
                                               │
                                               ▼
                                   Concatenate → Dense(128) → Dropout(0.3) → Output(price)
```

### 3.2 Model Components

**Text Processing Pipeline:**
- Preprocessing steps: Tokenization, sequence padding, vocabulary limit = 10,000  
- Model type: Embedding + GlobalAveragePooling1D  
- Key parameters: `MAX_LEN = 50`, embedding dimension = 128  

**Image Processing Pipeline:**
- Preprocessing steps: Image resizing (224×224), normalization via `preprocess_input()`  
- Model type: ResNet50 (pretrained on ImageNet, fine-tuned)  
- Key parameters: Added Dense(256) + Dropout(0.3)

---

## 4. Model Performance
10–20
20–35
0.10–0.40
50–70%
### 4.1 Validation Results
- **MAE:** 12.25  
- **RMSE:** 20.22
- **R² Score:** 0.38
- **SMAPE Score:** 48%

Model training used **MSE loss** with **Adam optimizer (1e-4)** and **EarlyStopping** (patience=5) for best validation performance.

---

## 5. Conclusion

Our multimodal approach effectively integrates **visual and textual signals** for price prediction. The combination of **ResNet50** for image understanding and **embedding-based text features** provides a balanced understanding of both product semantics and aesthetics.  
We observed significant improvement after log-transforming prices and fine-tuning ResNet50 layers.

---

## Appendix

### A. Additional Results
- Training and validation loss curves  
- Scatter plot of actual vs predicted prices  
- SMAPE and MAE visual comparison graphs  

---

