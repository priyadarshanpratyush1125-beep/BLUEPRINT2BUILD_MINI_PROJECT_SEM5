# 🏗️ Residential Construction Cost Estimator (CWICR Mumbai Calibrated)

A full-stack Machine Learning and Streamlit web application that estimates residential construction costs from 2D architectural blueprint floor plans.

---

## 📌 Project Overview

This tool combines multimodal computer vision (Gemini Vision API) and statistical machine learning (Linear Regression & Random Forest) calibrated to official Mumbai construction schedule rates:

1. **Blueprint Perception:** Users upload a 2D floor plan image. Gemini Vision API scans the drawing to extract key geometric parameters: total floor area, room counts (bedrooms, bathrooms, kitchen, living), wall lengths, slab dimensions, opening counts, and finishing areas.
2. **Rate Calibration:** Synthetic project templates are calibrated against real construction rates from the **DataDrivenConstruction (DDC) CWICR HI Mumbai** dataset in Indian Rupees (INR).
3. **Dual ML Estimation:** Both a Linear Regression model and a Random Forest Regressor predict construction cost in INR.
4. **Interactive Streamlit UI:** Displays side-by-side predictions, average base cost, markup calculations (overhead + contractor profit), an editable feature table, and a comparison bar chart.

> ⚠️ **Disclaimer:** All estimates produced by this application are preliminary approximations based on synthetic training data calibrated to CWICR Mumbai rates. They do **not** replace a professional quantity survey or detailed structural engineering bill of quantities (BOQ).

---

## 📊 Dataset Source

- **Source:** [DataDrivenConstruction (DDC) CWICR Construction Rates](https://huggingface.co/datasets/DataDrivenConstruction/cwicr-construction-rates)
- **Dataset File:** `HI/HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet`
- **Currency:** Indian Rupees (INR ₹)
- **Location Context:** Mumbai, Maharashtra, India
- **Calibrated Work Items:**
  - External 200mm Brick Masonry (`KAVO_KARI_KAKAME_KAMEनिर`): ₹11,829.07 / $m^3$
  - Internal 100mm Brick Masonry (`KAVO_KARI_KAKAME_KALI`): ₹11,722.95 / $m^3$
  - RCC Slab Concreting (`KANE_KAME_KAKAME_MENE`): ₹9,912.36 / $m^3$
  - Cement Plastering (`KAVO_KAME_KAKANE_KAME`): ₹196.98 / $m^2$
  - Ceramic Floor Tiling (`MEME_KAME_KARILI_KARI`): ₹1,308.26 / $m^2$
  - Interior Wall Painting (`NERI_KAME_KAKAME_KARI`): ₹119.68 / $m^2$
  - Wooden Doors (`SANE_KAME_KATOME_KAME`): ₹861.53 / $m^2$
  - Aluminium Windows (`SANE_KAME_KAKALI_KAME`): ₹3,114.36 / piece

---

## 📂 File Structure

```text
cwicr_ml_project/
├── app.py                     # Streamlit web application
├── gemini_extractor.py        # Gemini Vision floor plan feature extraction
├── data_loader.py             # Local-first, download-fallback dataset loader
├── generate_training_data.py  # CWICR-calibrated synthetic dataset generator
├── train_models.py            # Model training & 5-fold cross-validation
├── requirements.txt           # Project dependencies
├── README.md                  # Documentation and setup instructions
├── .env.example               # Template for environment variables
├── .env                       # Local environment variables (GEMINI_API_KEY)
├── sample_blueprint.png       # Generated sample 3BHK blueprint for quick demos
├── data/                      # Parquet dataset storage
│   └── HI/
│       └── HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet
├── training_data.csv          # Generated synthetic training dataset (2,500 rows)
├── model_linear.pkl           # Trained Linear Regression model
├── model_rf.pkl               # Trained Random Forest Regressor model
└── model_features.json        # Exact feature ordering definition
```

---

## 🚀 Setup & Execution Guide

### 1. Install Dependencies
Make sure you have Python 3.10+ installed:
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and insert your Gemini API Key:
```bash
cp .env.example .env
```
Inside `.env`:
```ini
GEMINI_API_KEY=AIzaSy...your_actual_key_here
```
*(Note: If you do not have an API key, the Streamlit app allows you to click "Load Default Realistic Features (Demo)" to run the full prediction pipeline without an API key).*

### 3. Obtain Dataset (Automated Local-First Resolution)
Run `data_loader.py` to verify or automatically download the dataset:
```bash
python data_loader.py
```
If automatic download cannot connect, download manually from [Hugging Face](https://huggingface.co/datasets/DataDrivenConstruction/cwicr-construction-rates/tree/main/HI) and place the parquet file in `./data/`.

### 4. Generate Synthetic Training Data
Generate 2,500 CWICR-calibrated residential projects across 25 floor plan templates:
```bash
python generate_training_data.py
```
This produces `training_data.csv`.

### 5. Train & Evaluate Models
Train the Linear Regression and Random Forest models with 5-fold cross-validation:
```bash
python train_models.py
```
Both models achieve $R^2 > 0.99$. This generates `model_linear.pkl`, `model_rf.pkl`, and `model_features.json`.

### 6. Launch the Streamlit App
Launch the interactive web application:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📈 Model Performance Benchmark

| Model | 5-Fold Cross-Val $R^2$ | Mean Absolute Error (MAE) |
|---|---|---|
| **Linear Regression** | $0.9991 \pm 0.0001$ | ₹11,630.73 |
| **Random Forest Regressor** | $0.9980 \pm 0.0002$ | ₹15,638.10 |
