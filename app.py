import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# Import extractor and data loader
from gemini_extractor import extract_features, get_default_features
from data_loader import CANDIDATE_PATHS

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Residential Construction Cost Estimator",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_models():
    """Load pre-trained models and feature definitions with caching."""
    linear_path = Path("model_linear.pkl")
    rf_path = Path("model_rf.pkl")
    features_path = Path("model_features.json")

    if not (linear_path.exists() and rf_path.exists() and features_path.exists()):
        return None, None, None

    model_linear = joblib.load(linear_path)
    model_rf = joblib.load(rf_path)
    with open(features_path, "r", encoding="utf-8") as f:
        feature_order = json.load(f)

    return model_linear, model_rf, feature_order

def check_dataset_exists() -> bool:
    """Check if CWICR dataset exists locally."""
    for p in CANDIDATE_PATHS:
        if p.exists():
            return True
    return False

# Initialize session state
if "features" not in st.session_state:
    st.session_state["features"] = None
if "notes" not in st.session_state:
    st.session_state["notes"] = ""
if "predictions" not in st.session_state:
    st.session_state["predictions"] = None
if "active_api_key" not in st.session_state:
    st.session_state["active_api_key"] = os.getenv("GEMINI_API_KEY", "").strip()

# ==============================================================================
# SIDEBAR
# ==============================================================================
st.sidebar.title("⚙️ Configuration")

# Check Gemini API Key
env_key = os.getenv("GEMINI_API_KEY", "").strip()
if env_key:
    st.sidebar.success("✅ Gemini API Key Detected (.env)")
    st.session_state["active_api_key"] = env_key
else:
    st.sidebar.warning("⚠️ No GEMINI_API_KEY found in .env")

manual_key = st.sidebar.text_input(
    "Or Enter Gemini API Key:",
    value=st.session_state.get("active_api_key", ""),
    type="password",
    help="Get a free API key at https://aistudio.google.com/",
)
if manual_key and manual_key.strip():
    st.session_state["active_api_key"] = manual_key.strip()
    os.environ["GEMINI_API_KEY"] = manual_key.strip()
    st.sidebar.info("🔑 Session API key active")

# Model Selection
selected_model = st.sidebar.selectbox(
    "Gemini Model:",
    [
        "Auto-Detect",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
    ],
    index=0,
    help="Auto-Detect will automatically query your API key to find the best active model.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Project Markups")
overhead_pct = st.sidebar.slider("Overhead %", min_value=0.0, max_value=30.0, value=15.0, step=0.5)
profit_pct = st.sidebar.slider("Profit %", min_value=0.0, max_value=25.0, value=10.0, step=0.5)

st.sidebar.markdown("---")
st.sidebar.caption("ℹ️ **Costs calibrated to CWICR HI Mumbai rates (INR)**")
if check_dataset_exists():
    st.sidebar.success("📊 CWICR Dataset: Available")
else:
    st.sidebar.error("❌ CWICR Dataset Missing")
    st.sidebar.info("Please place `HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet` in `./data/`.")

# Check Models
model_linear, model_rf, feature_order = load_models()
if model_linear is None:
    st.sidebar.warning("⚠️ Pre-trained models not found.")
else:
    st.sidebar.success("🤖 ML Models: Ready")

# ==============================================================================
# MAIN PAGE
# ==============================================================================
st.title("🏗️ Residential Construction Cost Estimator")
st.markdown(
    "Estimate residential construction costs from a 2D floor plan blueprint using "
    "**Gemini Vision feature extraction** and **CWICR Mumbai rate-calibrated Machine Learning models**."
)

if not check_dataset_exists():
    st.error(
        "⚠️ **CWICR Dataset is missing!**\n\n"
        "Please download `HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet` from "
        "[Hugging Face](https://huggingface.co/datasets/DataDrivenConstruction/cwicr-construction-rates/tree/main/HI) "
        "and place it in the `./data/` folder, then run `python generate_training_data.py`."
    )

if model_linear is None:
    st.warning("⚠️ **Models are missing!** Run `python train_models.py` first to generate model weights.")

tab_app, tab_about = st.tabs(["📋 Cost Estimator", "ℹ️ About & Methodology"])

with tab_app:
    # --------------------------------------------------------------------------
    # Step 1: Upload Blueprint
    # --------------------------------------------------------------------------
    st.subheader("Step 1: Upload Blueprint Image")
    col_up1, col_up2 = st.columns([2, 1])

    with col_up1:
        uploaded_file = st.file_uploader(
            "Upload blueprint (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            help="Upload a 2D residential floor plan image (architectural plan, schematic, or blueprint).",
        )

    with col_up2:
        st.markdown("**Quick Demo Blueprint:**")
        if Path("sample_blueprint.png").exists():
            if st.button("🖼️ Use Included Sample Blueprint"):
                with open("sample_blueprint.png", "rb") as f:
                    st.session_state["sample_blueprint_bytes"] = f.read()
                st.session_state["uploaded_file_override"] = "sample_blueprint.png"
                st.success("Loaded sample blueprint!")

    active_image = None
    if uploaded_file is not None:
        active_image = uploaded_file
        st.image(uploaded_file, caption="Uploaded Floor Plan", use_container_width=True)
    elif "sample_blueprint_bytes" in st.session_state:
        active_image = st.session_state["sample_blueprint_bytes"]
        st.image(active_image, caption="Sample Blueprint Image", use_container_width=True)

    # --------------------------------------------------------------------------
    # Step 2: Extract Features
    # --------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Step 2: Extract Features")
    col_btn1, col_btn2 = st.columns([1, 1])

    with col_btn1:
        extract_clicked = st.button("🔍 Extract Features (Gemini)", type="primary", use_container_width=True)

    with col_btn2:
        default_clicked = st.button("📋 Load Default Realistic Features (Demo)", use_container_width=True)

    if extract_clicked:
        if active_image is None:
            st.error("Please upload a blueprint image first (or click 'Use Included Sample Blueprint').")
        else:
            with st.spinner("Analyzing floor plan with Gemini Vision API..."):
                try:
                    current_key = st.session_state.get("active_api_key", "")
                    extracted = extract_features(
                        active_image,
                        api_key=current_key,
                        preferred_model=selected_model if selected_model != "Auto-Detect" else None,
                    )
                    st.session_state["notes"] = extracted.pop("notes", "No notes provided.")
                    st.session_state["features"] = extracted
                    st.success("Features extracted successfully from blueprint!")
                except Exception as e:
                    st.error(f"Gemini Extraction Failed: {e}")
                    st.info("Falling back to realistic default features for demonstration.")
                    defaults = get_default_features()
                    st.session_state["notes"] = defaults.pop("notes") + " (Fallback applied)"
                    st.session_state["features"] = defaults

    if default_clicked:
        defaults = get_default_features()
        st.session_state["notes"] = defaults.pop("notes")
        st.session_state["features"] = defaults
        st.success("Loaded default features!")

    # Display editable table if features exist
    if st.session_state["features"] is not None:
        st.markdown("##### 📝 Review & Edit Extracted Features")
        st.caption("You can adjust any extracted parameter in the table below before predicting.")

        df_features_display = pd.DataFrame([st.session_state["features"]])
        edited_df = st.data_editor(
            df_features_display,
            use_container_width=True,
            num_rows="fixed",
            key="feature_editor",
        )

        # Update session state with edited values
        st.session_state["features"] = edited_df.iloc[0].to_dict()

        if st.session_state.get("notes"):
            st.caption(f"💡 **Gemini Extraction Notes / Observations:** {st.session_state['notes']}")

    # --------------------------------------------------------------------------
    # Step 3: Predict Cost
    # --------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Step 3: Predict Construction Cost")

    predict_clicked = st.button("📊 Predict Cost", type="primary", use_container_width=True)

    if predict_clicked:
        if model_linear is None or model_rf is None or feature_order is None:
            st.warning("Run python train_models.py first to train and generate the model weights.")
        elif st.session_state["features"] is None:
            st.error("Please extract or load features in Step 2 before predicting.")
        else:
            feat_dict = st.session_state["features"]
            missing_cols = [c for c in feature_order if c not in feat_dict]
            if missing_cols:
                st.error(f"Missing required features: {missing_cols}")
            else:
                input_row = {col: float(feat_dict[col]) for col in feature_order}
                X_pred = pd.DataFrame([input_row], columns=feature_order)

                y_linear = float(model_linear.predict(X_pred)[0])
                y_rf = float(model_rf.predict(X_pred)[0])
                y_avg = (y_linear + y_rf) / 2.0

                markup_factor = 1.0 + ((overhead_pct + profit_pct) / 100.0)
                grand_total = y_avg * markup_factor

                st.session_state["predictions"] = {
                    "y_linear": y_linear,
                    "y_rf": y_rf,
                    "y_avg": y_avg,
                    "overhead_amount": y_avg * (overhead_pct / 100.0),
                    "profit_amount": y_avg * (profit_pct / 100.0),
                    "grand_total": grand_total,
                    "X_pred": X_pred,
                }
                st.success("Cost prediction calculated successfully!")

    # --------------------------------------------------------------------------
    # Step 4: Results & Visualizations
    # --------------------------------------------------------------------------
    if st.session_state["predictions"] is not None:
        preds = st.session_state["predictions"]
        st.markdown("---")
        st.subheader("Step 4: Cost Estimation Results")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Linear Regression", f"₹{preds['y_linear']:,.2f}")
        m2.metric("Random Forest", f"₹{preds['y_rf']:,.2f}")
        m3.metric("Average Base Cost", f"₹{preds['y_avg']:,.2f}")
        m4.metric(
            f"Grand Total (+{overhead_pct + profit_pct:.0f}%)",
            f"₹{preds['grand_total']:,.2f}",
            delta=f"+₹{preds['overhead_amount'] + preds['profit_amount']:,.2f} markup",
        )

        st.markdown("#### Cost Comparison")
        fig = go.Figure()
        categories = ["Linear Regression", "Random Forest", "Average Base Cost", "Grand Total (with Markups)"]
        values = [preds["y_linear"], preds["y_rf"], preds["y_avg"], preds["grand_total"]]
        colors = ["#4361EE", "#3A0CA3", "#7209B7", "#4CC9F0"]

        fig.add_trace(
            go.Bar(
                x=categories,
                y=values,
                text=[f"₹{v:,.2f}" for v in values],
                textposition="auto",
                marker=dict(color=colors, line=dict(color="#1E1E2F", width=1.5)),
            )
        )
        fig.update_layout(
            title="Comparison of Model Cost Predictions (INR ₹)",
            xaxis_title="Estimation Method",
            yaxis_title="Estimated Cost (INR ₹)",
            template="plotly_white",
            height=450,
            yaxis=dict(tickformat=",.0f"),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Input Features Passed to Models")
        st.dataframe(preds["X_pred"], use_container_width=True)

        st.info(
            "📌 **Disclaimer:** Preliminary estimate only. Based on synthetic data "
            "calibrated to CWICR HI Mumbai rates. Not a substitute for professional quantity surveying."
        )

with tab_about:
    st.subheader("About the CWICR Residential Cost Estimator")
    st.markdown("""
    This application integrates computer vision and machine learning for residential quantity surveying:
    
    1. **Blueprint Perception:** High-resolution floor plans are analyzed with Gemini Vision API to detect:
       - Total floor area ($m^2$), room layouts (bedrooms, bathrooms, kitchen, living)
       - Linear dimensions of internal and external structural masonry
       - Slab area and thickness, door & window opening schedules
       - Wall finish areas (two coats of plastering and painting)
    
    2. **CWICR Calibration (HI Mumbai):**
       - Construction unit rates are linked directly to the Construction Works Item Cost and Resources (CWICR) dataset published by DataDrivenConstruction.
       - Calibrated rates include 200mm external masonry, 100mm internal partitions, RCC reinforced concrete slabs, cement plaster, ceramic tiling, interior emulsion painting, wooden doors, and aluminium windows.
    
    3. **Machine Learning Pipeline:**
       - **Linear Regression:** Captures global physical bill-of-quantities relationships ($R^2 > 0.99$).
       - **Random Forest Regressor:** Non-linear ensemble model capturing complex interactions ($R^2 > 0.99$).
    """)
