# Blueprint2Build — Rapid Viva Voce Cheat-Sheet (Last 10 Minutes)

> **Keep this sheet in hand right before entering the viva room.**  
> Everything below is verified against the master codebase and `model_metrics.json`.

---

## 1. Golden Numbers (Memorize These!)

| Metric / Parameter | Value | Notes |
|---|---|---|
| **Archetype House** | **100 m² (1,076.4 sq ft / 119.6 sq gaj)** | 3BHK Single-Storey Ground-Floor House |
| **Location & Currency** | **Mumbai, Maharashtra (INR ₹)** | CWICR HI Mumbai Parquet Dataset |
| **Direct Base Cost (Linear)** | **₹15,20,643** | Direct execution cost without contractor profit |
| **Direct Base Cost (RF)** | **₹15,60,385** | Random Forest prediction |
| **Model Discrepancy** | **₹39,742 (2.58%)** | Both models tightly aligned (<5%) |
| **Grand Total (+18% Markups)** | **₹17,63,000 – ₹18,18,000** | **₹16 to ₹18 Lakhs** realistic budgeting range |
| **Cost Per Square Foot** | **₹1,638 – ₹1,688 / sq ft** | Realistic Mumbai suburban grey shell rate |
| **Cost Per Square Gaj** | **₹14,740 – ₹15,200 / sq gaj** | $1\text{ Gaj} = 9\text{ sq ft}$ |
| **Total Structural Concrete** | **~37.96 m³ RCC** | Footings (7.1m³), Columns (4.9m³), Beams (11.4m³), Slab (14.6m³) |
| **Fe500D TMT Steel Rebar** | **~3.986 Tonnes (3,986 kg)** | $105\text{ kg/m}^3$ of RCC volume (IS 456 standard) |
| **External Brick Masonry** | **20.48 m³ (200mm burnt clay)** | Net after deducting doors and windows |
| **Internal Brick Partition**| **9.45 m³ (100mm partition)** | In cement mortar 1:4 |
| **Shuttering / Formwork** | **280.9 m²** | Plywood & steel centering for columns, beams, slab |

---

## 2. Machine Learning Benchmark Table (Test Set N=500)

| Model | Test $R^2$ | Test MAE | Test RMSE | MAPE |
|---|---|---|---|---|
| **Simple Median Baseline** | `-0.0523` | ₹6,37,499 | ₹8,22,759 | N/A |
| **Linear Regression (OLS)** | **`0.9992`** | **₹17,327** | **₹22,358** | **0.98%** |
| **Random Forest Regressor** | **`0.9976`** | **₹27,799** | **₹39,019** | **1.46%** |
| **Inverse-RMSE Ensemble** | **`0.9991`** | **₹18,276** | **₹24,415** | N/A |

*Ensemble Weights: Linear = 63.57%, Random Forest = 36.43% (based on inverse test RMSE).*

---

## 3. Rapid-Fire "If They Ask X, Say Y"

### 1. "Why did the old model predict ₹5 Lakhs, and how did you fix it?"
> *"The old BOQ only priced brick walls and the roof slab, leaving out 70% of the building—no foundation excavation, no PCC bed, no footings, no columns, no plinth beams, and zero steel rebar! We rebuilt the complete 15-item Quantity Surveying engine according to IS 456, restoring foundation, RCC framing, and 3.9 tonnes of steel, which naturally brought the base cost to the realistic ~₹15.2 Lakhs."*

### 2. "Why did Linear Regression and Random Forest differ wildly before?"
> *"Linear Regression suffered from severe multicollinearity because derived features (`paint_area`, `floor_tiles`) were exact linear transformations of dimensions. The $(X^T X)$ matrix became near-singular, blowing up coefficients (-₹5,248 on walls, +₹903 on paint). We eliminated redundant features and added physical variations (column spacing, footing depth, steel intensity) to stabilize the matrix condition number."*

### 3. "Why does Linear Regression have higher $R^2$ than Random Forest?"
> *"Construction cost is fundamentally a linear sum of physical quantities times unit rates ($Cost = \sum Q_i \cdot R_i$). Linear Regression models continuous planes directly. Random Forest splits space into axis-orthogonal rectangular steps, which introduces small quantization errors at leaf boundaries."*

### 4. "Why is $R^2 = 0.999$? Isn't it overfitted?"
> *"No. The models are approximating a deterministic civil engineering quantity surveying formula with $\pm 1.5\%$ site execution variance. 5-fold cross-validation scores ($0.9992 \pm 0.0001$) match test set scores exactly, proving generalization across all 25 architectural house templates."*

### 5. "What dataset did you use?"
> *"The open-source **CWICR HI Mumbai** construction rates parquet dataset by DataDrivenConstruction (900,225 rows, 185,203 work items). Each row is an itemized government schedule rate (e.g. 1 m³ concrete, 1 tonne steel), not a complete house. We aggregated these Mumbai rates across our engineering BOQ."*

### 6. "How does Gemini Vision extract features?"
> *"We use **Gemini 3.5 Flash** with `thinking_budget=0` and low temperature (`0.1`). We compress images to max 800px (<80 KB), allowing extraction to complete in **2.15 seconds**. If network times out past 15s, the app gracefully falls back to the benchmark 100 m² 3BHK features."*

---

## 4. Key Files & Line Numbers Reference Table

| Topic / Feature | File Name | Key Line Numbers |
|---|---|---|
| **CWICR Parquet Loading & Paths** | `data_loader.py` | Lines 8–13, Lines 43–64 |
| **15 CWICR Mumbai Unit Rates** | `costing_engine.py` | Lines 9–160 |
| **Unit Conversions (m² $\to$ sqft $\to$ gaj)** | `costing_engine.py` | Lines 165–180 |
| **Indian Currency Formatting** | `costing_engine.py` | Lines 181–209 |
| **Complete BOQ Engine (IS 456)** | `costing_engine.py` | Lines 225–335 |
| **Cost Range & Sensitivity (Low/Exp/High)** | `costing_engine.py` | Lines 468–535 |
| **25 Architectural Templates** | `generate_training_data.py` | Lines 14–46 |
| **Multicollinearity-Breaking Features** | `generate_training_data.py` | Lines 124–133 |
| **Train/Test Split & 5-Fold CV** | `train_models.py` | Lines 45–63 |
| **Ensemble Model (Inverse RMSE)** | `train_models.py` | Lines 82–90 |
| **Gemini Fast Vision (`thinking_budget=0`)** | `gemini_extractor.py` | Lines 130–140 |
| **Image Pre-compression (<80 KB)** | `gemini_extractor.py` | Lines 93–128 |
| **Streamlit 4 Tabs & Range UI** | `app.py` | Lines 185–190, Lines 312–509 |
| **Automated Unit Tests (6/6 Passing)** | `tests/test_estimator.py` | Lines 18–137 |

---

## 5. Scope Cheat-Box (What's In, What's Out)

- **INCLUDED (Grey Shell):** Earthwork excavation (1.5m), PCC 1:4:8 leveling bed, RCC footings/columns/plinth beams/roof beams/slab, 3.9 tonnes Fe500D steel rebar, formwork shuttering, 200mm external & 100mm internal brickwork, 1m terrace parapet, single-coat rough cement plaster, and MEP conduit rough-ins.
- **EXCLUDED (Finishes):** Tiles/flooring, paint/putty, doors & window shutters/glazing, sanitaryware faucets/toilets, electrical switches/lights, modular kitchen, and furniture.
