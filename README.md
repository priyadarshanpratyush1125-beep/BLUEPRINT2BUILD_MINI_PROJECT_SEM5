# 🏗️ Blueprint2Build — Residential Construction Cost Estimator (Mumbai)

A machine learning and civil engineering quantity-surveying web application that estimates residential construction cost ranges from 2D architectural blueprint floor plans in Mumbai, Maharashtra, India.

---

## 📌 Project Overview & Scope

### 1. Project Specifications
- **Location:** Mumbai, Maharashtra, India (Indian Rupees — INR ₹).
- **Target Building Archetype:** Standard 3BHK residential ground-floor house.
- **Reference Dimensions:** 100 m² covered floor area = **1,076.4 sq ft** = **119.6 square gaj** (1 sq gaj = 9 sq ft).
- **Construction Type:** **Unfinished Grey Structure (Bare Shell)**.

### 2. Scope Boundaries (Included vs Excluded)
| Category | Status | Detailed Description |
|---|---|---|
| **Earthwork & Foundation** | **INCLUDED** | Excavation for 14 isolated footing pits (1.5m depth), trenches, backfilling, and plinth gravel compaction. |
| **Sub-base (PCC)** | **INCLUDED** | Plain Cement Concrete (1:4:8) 100mm footing bed and 75mm plinth floor slab base. |
| **RCC Structural Frame** | **INCLUDED** | 14 RCC columns, plinth tie beams, roof frame beams, lintels, and chajjas (M20/M25 concrete). |
| **Roof Slab** | **INCLUDED** | 108 m² RCC roof slab (100 m² floor + 8 m² eaves overhang), 135mm thickness. |
| **Reinforcement Steel (Rebar)** | **INCLUDED** | Fe500D TMT steel bars (~3.9 tonnes for 100 m²), cutting, bending, binding, and chair placement. |
| **Formwork & Shuttering** | **INCLUDED** | Centering, propping, shuttering and de-shuttering (plywood/steel) for footings, columns, beams, slab. |
| **Brick Masonry Walls** | **INCLUDED** | 200mm external walls in CM 1:6, 100mm internal partitions in CM 1:4, 1m terrace parapet wall. |
| **Plastering** | **INCLUDED** | Single-coat rough cement plaster (12-15mm) on ceiling, interior walls, and exterior sand-face for weather protection. |
| **MEP Rough-Ins** | **INCLUDED** | Concealed electrical heavy-duty PVC conduits in slab/walls & plumbing water supply/drainage piping lines. |
| **Flooring & Tiling** | **EXCLUDED** | Vitrified floor tiles, marble, granite, bathroom wall dado tiles (finishing package). |
| **Painting & Putty** | **EXCLUDED** | Wall putty, primer, interior emulsion paint, exterior texture coat (finishing package). |
| **Doors & Windows** | **EXCLUDED** | Finished wooden door shutters, aluminium sliding windows, glass glazing, hardware fittings (masonry openings only). |
| **Fixtures & Interiors** | **EXCLUDED** | Sanitaryware, CP fittings, modular kitchen, electrical wires/switches/lights, furniture. |

---

## 📊 Dataset Calibration (DDC CWICR HI Mumbai)

All unit rates are linked strictly to the **DataDrivenConstruction (DDC) CWICR HI Mumbai** dataset (`HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet`):

* **Earthwork Excavation (`KAME_KAME_KAKAME_KATOनिर`):** ₹246.28 / $m^3$
* **Plinth Filling & Compaction (`MEME_KAME_KAKAME_KAME`):** ₹159.57 / $m^2$
* **PCC Bed (`KANE_KAME_KAKAME_KAMEनिर`):** ₹5,583.55 / $m^3$
* **RCC Footings (`KANE_KAME_KAKAME_MESA`):** ₹5,445.67 / $m^3$
* **RCC Columns (`KANE_KAME_KAKAME_KARIनिर`):** ₹7,402.88 / $m^3$
* **RCC Plinth & Roof Beams (`KANE_KALI_KAKARI_KARI`):** ₹14,023.25 / $m^3$
* **RCC Roof Slab (`KANE_KAME_KAKAME_MENE`):** ₹9,912.36 / $m^3$
* **Fe500D Reinforcement Rebar (`KANE_KATO_KAKAPU_MEPU`):** ₹57,860.78 / metric tonne (₹57.86 / kg)
* **Centering & Shuttering (`KANE_KATO_KAKAME_KAMEनिर`):** ₹552.49 / $m^2$
* **External 200mm Brickwork (`KAVO_KARI_KAKAME_KAMEनिर`):** ₹11,829.07 / $m^3$
* **Internal 100mm Brickwork (`KAVO_KARI_KAKAME_KALI`):** ₹11,722.95 / $m^3$
* **Rough Cement Plastering (`KAVO_KAME_KAKANE_KAME`):** ₹196.98 / $m^2$

---

## 📈 Cost Range & Benchmark for 100 m² (1,076.4 sq ft) House

For a standard 1,076.4 sq ft 3BHK ground-floor house in Mumbai:

| Estimate Level | Total Budget (INR ₹) | Rate per Sq Ft | Rate per Sq Gaj | Sensitivity Assumptions |
|---|---|---|---|---|
| **🟢 Low-End Budget** | **₹16,20,000** | ₹1,505 / sq ft | ₹13,545 / sq gaj | Favorable ground conditions, firm subgrade, competitive procurement, minimal delays. |
| **🔵 Expected Budget** | **₹17,96,000** | ₹1,669 / sq ft | ₹15,021 / sq gaj | Standard Mumbai suburban site, 14 isolated footings, M20/M25 mix, 18% contractor markups. |
| **🔴 High-End Budget** | **₹19,53,000** | ₹1,814 / sq ft | ₹16,326 / sq gaj | Difficult ground / high water table, 5% steel/cement price volatility, monsoon logistics buffer. |

### Subtotal Reconciliations (Expected Budget)
- **Base Material Cost:** ₹9,90,075 (55.1%)
- **Direct Labour Cost:** ₹4,90,255 (27.3%)
- **Machinery & Equipment:** ₹42,089 (2.3%)
- **Contractor Overhead (7.5%):** ₹1,14,181 (6.4%)
- **Contractor Profit (7.5%):** ₹1,14,181 (6.4%)
- **Unforeseen Contingency (3.0%):** ₹45,673 (2.5%)
- **Reconciled Grand Total:** **₹17,96,454**

---

## 🤖 Machine Learning Model Benchmarks

Trained on 2,500 CWICR-calibrated projects across 25 residential archetypes evaluated on an independent 20% held-out test split (N=500):

| Model | Test $R^2$ | Test MAE (INR ₹) | Test RMSE (INR ₹) | MAPE |
|---|---|---|---|---|
| **Simple Median Baseline** | -0.0523 | ₹6,37,499.48 | ₹8,22,759.09 | N/A |
| **Linear Regression** | **0.9992** | **₹17,327.14** | **₹22,357.80** | **0.98%** |
| **Random Forest Regressor** | **0.9976** | **₹27,798.60** | **₹39,019.02** | **1.46%** |
| **Ensemble Model (Weighted)** | **0.9991** | **₹18,276.32** | **₹24,414.80** | **N/A** |

* **100 m² House Model Agreement:**
  - Linear Regression Base: **₹15,20,643**
  - Random Forest Base: **₹15,60,385**
  - Model Discrepancy: **₹39,742 (2.58%)**

---

## 🧪 Unit Testing

Run the automated test suite verifying conversions, rate mappings, BOQ aggregations, and model alignment:
```powershell
python -m unittest tests/test_estimator.py
```

---

## 🚀 Running the Streamlit App

```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.
