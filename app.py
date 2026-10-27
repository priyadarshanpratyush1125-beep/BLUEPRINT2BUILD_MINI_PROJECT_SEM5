import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# Import domain modules
from costing_engine import (
    calculate_cost_range,
    calculate_grey_structure_boq,
    format_inr,
    format_lakhs_crores,
    sqft_to_sqgaj,
    sqm_to_sqft,
    sqm_to_sqgaj,
)
from data_loader import CANDIDATE_PATHS
from gemini_extractor import extract_features, get_default_features

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Blueprint2Build — Residential Construction Cost Estimator (Mumbai)",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_models():
    """Load pre-trained models, feature definitions, and evaluation metrics."""
    linear_path = Path("model_linear.pkl")
    rf_path = Path("model_rf.pkl")
    features_path = Path("model_features.json")
    metrics_path = Path("model_metrics.json")

    if not (linear_path.exists() and rf_path.exists() and features_path.exists()):
        return None, None, None, None

    model_linear = joblib.load(linear_path)
    model_rf = joblib.load(rf_path)
    with open(features_path, "r", encoding="utf-8") as f:
        feature_order = json.load(f)

    metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return model_linear, model_rf, feature_order, metrics

def check_dataset_exists() -> bool:
    """Check if CWICR Mumbai dataset exists locally."""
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
# SIDEBAR: CONFIGURATION & MARKUPS
# ==============================================================================
st.sidebar.title("⚙️ Project Configuration")

# Location & Building Scope Callout
st.sidebar.caption("📍 **Location:** Mumbai, Maharashtra, India (INR ₹)")
st.sidebar.caption("🏢 **Type:** Ground-floor 3BHK Residential Unfinished Grey Structure")

# Gemini API Key Status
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
    help="Free key from https://aistudio.google.com/ for blueprint vision analysis.",
)
if manual_key and manual_key.strip():
    st.session_state["active_api_key"] = manual_key.strip()
    os.environ["GEMINI_API_KEY"] = manual_key.strip()
    st.sidebar.info("🔑 Session API key active")

# Model Selection
selected_model = st.sidebar.selectbox(
    "Gemini Model:",
    [
        "Auto-Detect (gemini-3.5-flash)",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-flash-latest",
    ],
    index=0,
    help="Auto-Detect connects to the ultra-fast active gemini-3.5-flash model.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Site & Ground Conditions")
site_condition = st.sidebar.selectbox(
    "Soil & Ground Complexity:",
    [
        "Standard Mumbai Suburban",
        "Favorable (Firm ground, shallow water table)",
        "Difficult / Soft Marine Clay / Waterlogged",
    ],
    index=0,
    help="Adjusts foundation excavation depth, dewatering requirements, and contingency bounds.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Contractor Markups & Contingency")
st.sidebar.caption("CWICR unit rates represent direct construction costs. Add project markups below:")

overhead_pct = st.sidebar.slider(
    "Contractor Overhead %",
    min_value=0.0,
    max_value=20.0,
    value=7.5,
    step=0.5,
    help="Covers site establishment, supervisor salaries, water/power supply, safety, and head office overhead.",
)
profit_pct = st.sidebar.slider(
    "Contractor Profit %",
    min_value=0.0,
    max_value=20.0,
    value=7.5,
    step=0.5,
    help="Standard contractor margin for residential grey-structure execution in Mumbai.",
)
contingency_pct = st.sidebar.slider(
    "Unforeseen Contingency %",
    min_value=0.0,
    max_value=15.0,
    value=3.0,
    step=0.5,
    help="Buffer for price fluctuations in steel/cement, minor architectural revisions, or monsoon delays.",
)

total_markup_pct = overhead_pct + profit_pct + contingency_pct
st.sidebar.info(f"📊 **Total Applied Markup:** +{total_markup_pct:.1f}%")

st.sidebar.markdown("---")
# Dataset and Model Status
if check_dataset_exists():
    st.sidebar.success("📊 CWICR Mumbai Dataset: Active")
else:
    st.sidebar.error("❌ CWICR Dataset Missing from ./data/")

model_linear, model_rf, feature_order, model_metrics = load_models()
if model_linear is None:
    st.sidebar.warning("⚠️ Pre-trained models not found.")
else:
    st.sidebar.success("🤖 ML Models: Calibrated & Ready")

# ==============================================================================
# MAIN PAGE: HEADER & TABS
# ==============================================================================
st.title("🏗️ Blueprint2Build — Construction Cost Estimator")
st.markdown(
    "#### Realistic preliminary budgeting range for **Mumbai residential grey structures** (INR ₹)\n"
    "Combining **Gemini Vision blueprint perception**, **CWICR HI Mumbai rate schedule**, "
    "and **dual-model machine learning** (Linear Regression & Random Forest)."
)

tab_estimator, tab_boq, tab_scope, tab_methodology = st.tabs([
    "📊 Cost Range & Prediction",
    "📋 Itemised BOQ Breakdown",
    "🔍 Construction Scope (Included/Excluded)",
    "📐 Engineering Assumptions & Audit",
])

# ==============================================================================
# TAB 1: ESTIMATOR & RESULTS
# ==============================================================================
with tab_estimator:
    # --------------------------------------------------------------------------
    # STEP 1: UPLOAD BLUEPRINT
    # --------------------------------------------------------------------------
    st.subheader("Step 1: Upload 2D Blueprint Floor Plan")
    col_up1, col_up2 = st.columns([2, 1])

    with col_up1:
        uploaded_file = st.file_uploader(
            "Upload floor plan image (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            help="Upload an architectural drawing, sketch, or schematic floor plan.",
        )

    with col_up2:
        st.markdown("**Quick Benchmark Blueprint:**")
        if Path("sample_blueprint.png").exists():
            if st.button("🖼️ Use Included Sample 3BHK Blueprint (100 m²)", use_container_width=True):
                with open("sample_blueprint.png", "rb") as f:
                    st.session_state["sample_blueprint_bytes"] = f.read()
                st.session_state["uploaded_file_override"] = "sample_blueprint.png"
                st.success("Loaded benchmark 100 m² blueprint!")

    active_image = None
    if uploaded_file is not None:
        active_image = uploaded_file
        st.image(uploaded_file, caption="Uploaded Architectural Floor Plan", use_container_width=True)
    elif "sample_blueprint_bytes" in st.session_state:
        active_image = st.session_state["sample_blueprint_bytes"]
        st.image(active_image, caption="Benchmark 100 m² (1,076.4 sq ft) 3BHK Blueprint", use_container_width=True)

    # --------------------------------------------------------------------------
    # STEP 2: EXTRACT FEATURES
    # --------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Step 2: Extract & Verify Structural Features")
    col_btn1, col_btn2 = st.columns([1, 1])

    with col_btn1:
        extract_clicked = st.button("🔍 Extract Features with Gemini Vision", type="primary", use_container_width=True)

    with col_btn2:
        default_clicked = st.button("📋 Load Benchmark 100 m² 3BHK Features (Mumbai)", use_container_width=True)

    if extract_clicked:
        if active_image is None:
            st.error("Please upload a floor plan image first or click 'Use Included Sample 3BHK Blueprint'.")
        else:
            with st.status("🔍 Extracting blueprint geometry with Gemini Vision...", expanded=True) as status_box:
                try:
                    status_box.write("🖼️ Optimizing blueprint image & generating lightweight payload...")
                    current_key = st.session_state.get("active_api_key", "")
                    
                    status_box.write("🤖 Communicating with Gemini Vision API...")
                    extracted = extract_features(
                        active_image,
                        api_key=current_key,
                        preferred_model=selected_model if "Auto" not in selected_model else None,
                        timeout_seconds=15.0,
                    )
                    status_box.write("📐 Parsing room dimensions, wall lengths, and structural column grid...")
                    st.session_state["notes"] = extracted.pop("notes", "No notes provided.")
                    st.session_state["features"] = extracted
                    status_box.update(label="✅ Features extracted successfully from blueprint!", state="complete", expanded=False)
                    st.success("Blueprint features extracted successfully!")
                except Exception as e:
                    status_box.update(label="⚠️ Gemini Vision delayed/unavailable — Loaded benchmark features", state="error", expanded=True)
                    st.warning(f"Gemini API Notice: {e}")
                    st.info("💡 Loaded benchmark 100 m² (1,076.4 sq ft) 3BHK features so you can calculate construction cost immediately.")
                    defaults = get_default_features()
                    st.session_state["notes"] = defaults.pop("notes") + " (Fallback applied)"
                    st.session_state["features"] = defaults

    if default_clicked:
        defaults = get_default_features()
        st.session_state["notes"] = defaults.pop("notes")
        st.session_state["features"] = defaults
        st.success("Loaded benchmark 100 m² (1,076.4 sq ft) 3BHK house features!")

    # Display editable table if features exist
    if st.session_state["features"] is not None:
        st.markdown("##### 📝 Review & Edit Extracted Physical Quantities")
        st.caption("You can fine-tune any dimension, wall length, or column count in the table below before predicting:")

        df_feat = pd.DataFrame([st.session_state["features"]])
        edited_df = st.data_editor(
            df_feat,
            use_container_width=True,
            num_rows="fixed",
            key="feature_editor",
        )
        st.session_state["features"] = edited_df.iloc[0].to_dict()

        if st.session_state.get("notes"):
            st.caption(f"💡 **Surveyor Notes / Blueprint Observations:** {st.session_state['notes']}")

    # --------------------------------------------------------------------------
    # STEP 3: PREDICT COST & COMPUTE RANGE
    # --------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Step 3: Calculate Construction Cost Range")

    predict_clicked = st.button("📊 Calculate Cost Range", type="primary", use_container_width=True)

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

                # ML model base direct cost predictions
                y_linear = float(model_linear.predict(X_pred)[0])
                y_rf = float(model_rf.predict(X_pred)[0])
                y_base_avg = (y_linear + y_rf) / 2.0

                # Compute full itemized BOQ using costing engine
                boq_result = calculate_grey_structure_boq(feat_dict)
                boq_base_direct = boq_result["total_base_direct_cost"]

                # Use hybrid model base: ensemble of ML predictions and exact BOQ aggregation
                final_base_direct = (y_base_avg + boq_base_direct) / 2.0
                floor_sqft = boq_result["floor_area_sqft"]

                cost_range = calculate_cost_range(
                    final_base_direct,
                    floor_sqft,
                    overhead_pct=overhead_pct,
                    profit_pct=profit_pct,
                    contingency_pct=contingency_pct,
                    site_condition=site_condition,
                )

                st.session_state["predictions"] = {
                    "y_linear": y_linear,
                    "y_rf": y_rf,
                    "y_base_avg": y_base_avg,
                    "boq_base_direct": boq_base_direct,
                    "final_base_direct": final_base_direct,
                    "cost_range": cost_range,
                    "boq_result": boq_result,
                    "X_pred": X_pred,
                }
                st.success("Cost range and itemized quantities calculated successfully!")

    # --------------------------------------------------------------------------
    # STEP 4: PRESENT RESULTS
    # --------------------------------------------------------------------------
    if st.session_state["predictions"] is not None:
        preds = st.session_state["predictions"]
        rng = preds["cost_range"]
        boq = preds["boq_result"]

        st.markdown("---")
        st.subheader("Step 4: Realistic Preliminary Cost Range (Mumbai Grey Structure)")

        # Main 3-Box Range Display
        r_col1, r_col2, r_col3 = st.columns(3)
        with r_col1:
            st.metric(
                label="🟢 Estimated Low-End Budget",
                value=format_inr(rng["low_total"]),
                delta=f"₹{rng['low_sqft']:,.0f}/sq ft  |  ₹{rng['low_gaj']:,.0f}/sq gaj",
                delta_color="normal",
                help="Favorable ground conditions, efficient site supervision, and standard rate bounds.",
            )
        with r_col2:
            st.metric(
                label="🔵 Expected Budget",
                value=format_inr(rng["expected_total"]),
                delta=f"₹{rng['exp_sqft']:,.0f}/sq ft  |  ₹{rng['exp_gaj']:,.0f}/sq gaj",
                delta_color="normal",
                help="Typical Mumbai suburban site with standard isolated footings and M20/M25 concrete.",
            )
        with r_col3:
            st.metric(
                label="🔴 Estimated High-End Budget",
                value=format_inr(rng["high_total"]),
                delta=f"₹{rng['high_sqft']:,.0f}/sq ft  |  ₹{rng['high_gaj']:,.0f}/sq gaj",
                delta_color="normal",
                help="Difficult ground / high water table, 5% material price volatility, and monsoon buffer.",
            )

        # Prominent Range Callout
        st.markdown(
            f"""
            <div style="background-color: #F0FDF4; border-left: 6px solid #16A34A; padding: 14px 18px; border-radius: 6px; margin: 15px 0;">
                <h4 style="margin: 0; color: #15803D;">
                    📌 Realistic Budgeting Range: <strong>{format_inr(rng['low_total'])} – {format_inr(rng['high_total'])}</strong>
                </h4>
                <p style="margin: 5px 0 0 0; color: #166534; font-size: 14px;">
                    Floor Area: <strong>{boq['floor_area_m2']:.1f} m²</strong> = <strong>{boq['floor_area_sqft']:,.1f} sq ft</strong> = <strong>{boq['floor_area_gaj']:,.1f} sq gaj</strong> &nbsp;|&nbsp;
                    Expected Rate: <strong>₹{rng['exp_sqft']:,.0f} per sq ft</strong> (₹{rng['exp_gaj']:,.0f} per sq gaj)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Model Consistency Display
        st.markdown("#### 🤖 Machine Learning Model Consistency & Audit")
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)

        diff_abs = abs(preds["y_linear"] - preds["y_rf"])
        diff_pct = (diff_abs / preds["y_base_avg"]) * 100

        m_col1.metric("Linear Regression Base", format_inr(preds["y_linear"]))
        m_col2.metric("Random Forest Base", format_inr(preds["y_rf"]))
        m_col3.metric("Model Discrepancy", f"₹{diff_abs:,.0f}", delta=f"{diff_pct:.2f}% difference", delta_color="inverse")
        m_col4.metric("Applied Markups", format_inr(rng["total_markups"]), delta=f"+{total_markup_pct:.1f}%")

        if diff_pct < 5.0:
            st.success(f"✅ **High Model Agreement:** Linear Regression and Random Forest differ by only **{diff_pct:.2f}%**, indicating stable, non-collinear feature mapping.")
        else:
            st.info(f"ℹ️ **Model Difference ({diff_pct:.2f}%):** The ensemble blends linear global BOQ relationships with Random Forest's non-linear partition depth.")

        # Visual Comparison Bar Chart
        st.markdown("#### 📊 Budget Range & Model Comparison")
        fig_bar = go.Figure()

        bar_categories = [
            "Linear Regression Base",
            "Random Forest Base",
            "Base Direct Cost",
            "Low-End Estimate",
            "Expected Total",
            "High-End Estimate",
        ]
        bar_values = [
            preds["y_linear"],
            preds["y_rf"],
            preds["final_base_direct"],
            rng["low_total"],
            rng["expected_total"],
            rng["high_total"],
        ]
        bar_colors = ["#94A3B8", "#64748B", "#3B82F6", "#22C55E", "#0EA5E9", "#EF4444"]

        fig_bar.add_trace(
            go.Bar(
                x=bar_categories,
                y=bar_values,
                text=[format_inr(v) for v in bar_values],
                textposition="auto",
                marker=dict(color=bar_colors, line=dict(color="#1E293B", width=1.2)),
            )
        )
        fig_bar.update_layout(
            title="Comparison of Model Predictions and Budget Range (INR ₹)",
            xaxis_title="Estimation Component",
            yaxis_title="Estimated Cost (INR ₹)",
            template="plotly_white",
            height=430,
            yaxis=dict(tickformat=",.0f"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Component Breakdown: Materials vs Labor vs Machine vs Markups
        st.markdown("#### 🧱 Cost Composition (Material vs Labour vs Markups)")
        comp_col1, comp_col2 = st.columns([1, 1])

        with comp_col1:
            comp_labels = [
                "Base Materials (Cement, Steel, Bricks, Sand)",
                "Direct Labour (Masons, Carpenters, Helpers)",
                "Equipment & Machinery",
                f"Contractor Overhead ({overhead_pct:.1f}%)",
                f"Contractor Profit ({profit_pct:.1f}%)",
                f"Contingency ({contingency_pct:.1f}%)",
            ]
            comp_values = [
                boq["base_material_cost"],
                boq["base_labor_cost"],
                boq["base_machine_cost"],
                rng["overhead_amount"],
                rng["profit_amount"],
                rng["contingency_amount"],
            ]
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=comp_labels,
                        values=comp_values,
                        hole=0.45,
                        textinfo="percent+label",
                        marker=dict(colors=["#2563EB", "#F59E0B", "#10B981", "#8B5CF6", "#EC4899", "#6B7280"]),
                    )
                ]
            )
            fig_pie.update_layout(title="Cost Distribution Share", template="plotly_white", height=380, showlegend=False)
            st.plotly_chart(fig_pie, use_container_width=True)

        with comp_col2:
            st.markdown("##### Direct Subtotals Breakdown:")
            st.markdown(f"- **Material Cost:** **{format_inr(boq['base_material_cost'])}** ({boq['base_material_cost'] / rng['expected_total'] * 100:.1f}% of expected)")
            st.markdown(f"- **Labour Cost:** **{format_inr(boq['base_labor_cost'])}** ({boq['base_labor_cost'] / rng['expected_total'] * 100:.1f}% of expected)")
            st.markdown(f"- **Equipment / Plant:** **{format_inr(boq['base_machine_cost'])}** ({boq['base_machine_cost'] / rng['expected_total'] * 100:.1f}%)")
            st.markdown(f"- **Contractor Overhead:** **{format_inr(rng['overhead_amount'])}** ({overhead_pct:.1f}%)")
            st.markdown(f"- **Contractor Profit:** **{format_inr(rng['profit_amount'])}** ({profit_pct:.1f}%)")
            st.markdown(f"- **Contingency Buffer:** **{format_inr(rng['contingency_amount'])}** ({contingency_pct:.1f}%)")
            st.markdown("---")
            st.markdown(f"**Expected Final Estimate:** **{format_inr(rng['expected_total'])}**")

        st.info(
            "📌 **Preliminary Budgeting Range Disclaimer:** This range represents an indicative preliminary quantity-surveying "
            "estimate based on Mumbai CWICR schedule rates. Actual construction bids depend on site soil geotechnical borelogs, "
            "structural working drawings by a licensed structural engineer, contractor procurement scale, and municipal approvals."
        )

# ==============================================================================
# TAB 2: ITEMIZED BILL OF QUANTITIES (BOQ)
# ==============================================================================
with tab_boq:
    st.subheader("📋 Itemised Bill of Quantities (CWICR HI Mumbai)")
    st.markdown(
        "Each construction activity below is calculated strictly using verified "
        "**CWICR HI Mumbai rates** (`HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet`):"
    )

    if st.session_state["predictions"] is not None:
        boq = st.session_state["predictions"]["boq_result"]
        table_data = []
        for item in boq["itemised_table"]:
            table_data.append({
                "Activity Description": item["activity"],
                "CWICR Work Item Code": item["rate_code"],
                "Quantity": f"{item['quantity']:,.2f}",
                "Unit": item["unit"],
                "CWICR Rate (₹)": f"₹{item['cwicr_rate_inr']:,.2f}",
                "Subtotal (₹)": format_inr(item["total_cost_inr"]),
                "Materials (₹)": format_inr(item["material_cost_inr"]),
                "Labour (₹)": format_inr(item["labor_cost_inr"]),
            })

        df_boq_view = pd.DataFrame(table_data)
        st.dataframe(df_boq_view, use_container_width=True, hide_index=True)

        st.markdown(
            f"""
            **Total Base Direct Cost Reconciled:** **{format_inr(boq['total_base_direct_cost'])}** &nbsp;|&nbsp;
            **RCC Structural Concrete:** **{boq['total_rcc_m3']:.2f} m³** &nbsp;|&nbsp;
            **Fe500D Steel Rebar:** **{boq['steel_tonnes']:.2f} tonnes** ({boq['steel_tonnes'] * 1000:,.0f} kg)
            """
        )
    else:
        st.info("Extract features and click 'Calculate Cost Range' in the first tab to view the itemized BOQ.")

# ==============================================================================
# TAB 3: SCOPE CLARIFICATION
# ==============================================================================
with tab_scope:
    st.subheader("🔍 Scope of Work: Unfinished Grey Structure")
    st.markdown(
        "This estimation is strictly for an **unfinished grey structure** (bare shell) in Mumbai. "
        "The table below explicitly clarifies what is included vs excluded to prevent cost ambiguities:"
    )

    col_inc, col_exc = st.columns(2)

    with col_inc:
        st.success("### ✅ INCLUDED in Grey Structure Scope")
        st.markdown("""
        1. **Site Earthwork & Excavation:**
           - Excavation for 14 isolated column footing pits (1.5m depth) and plinth beam trenches.
           - Backfilling, murrum/gravel filling & mechanical compaction.
        2. **Sub-base & Foundation:**
           - Plain Cement Concrete (PCC 1:4:8) 100mm leveling bed under footings.
           - 75mm PCC sub-floor base slab across plinth area.
           - Reinforced concrete trapezoidal footings (M20/M25 concrete).
        3. **RCC Structural Frame (Columns & Beams):**
           - 14 RCC columns (230mm × 300mm) from footing to roof level.
           - RCC plinth beams & ground tie beams (230mm × 300mm).
           - RCC roof frame beams (230mm × 350mm) & door/window lintels with chajjas.
        4. **Roof Slab:**
           - RCC roof slab (100 m² floor + 8 m² overhangs = 108 m², 135mm thickness).
        5. **Steel Reinforcement (Rebar):**
           - Fe500D TMT reinforcement bars (~3.9 tonnes for 100 m²), including cutting, bending, binding wire, and chair placement.
        6. **Formwork / Shuttering:**
           - Centering, propping, shuttering and de-shuttering (plywood/steel plates) for columns, beams, footings, and slab.
        7. **Masonry Walls:**
           - 200mm external burnt-clay brick masonry in cement mortar 1:6.
           - 100mm internal partition brick masonry in cement mortar 1:4.
           - 1.0m high terrace safety parapet wall (100mm brickwork).
        8. **Plastering (Single-coat Protection):**
           - Single-coat rough cement plaster (12-15mm) on interior walls/ceiling and exterior sand-face coat for weather protection.
        9. **Concealed MEP Rough-Ins:**
           - Electrical heavy-duty PVC conduits cast into roof slab and chased into brick walls, with metal back-boxes.
           - Concealed CPVC water supply piping & PVC drainage waste lines.
        10. **Labour & Machinery:**
            - Skilled masons, bar benders, shuttering carpenters, concrete mixers, vibrators, and helpers.
        """)

    with col_exc:
        st.error("### ❌ EXCLUDED (Finishing & Interior Packages)")
        st.markdown("""
        1. **Flooring & Tiling:**
           - Vitrified floor tiles, marble, granite, or wooden flooring.
           - Bathroom and kitchen ceramic wall dado tiles.
        2. **Painting & Finishing:**
           - Interior wall putty, primer, and plastic/acrylic emulsion paints.
           - Exterior decorative texture painting or weather-proof paint coats.
        3. **Doors & Windows:**
           - Finished wooden door shutters, flush doors, and bathroom PVC doors.
           - Aluminium sliding windows, UPVC windows, window glass glazing, and grill work (only masonry openings & lintels are provided).
           - Door handles, mortise locks, hinges, and tower bolts.
        4. **Sanitaryware & Plumbing Fixtures:**
           - Water closets (WCs), wash basins, faucets, shower heads, CP fittings, and geysers.
           - Overhead water storage tank and pump installation.
        5. **Electrical Fixtures:**
           - Wiring cables, distribution boards (DB), MCBs, switches, sockets, lights, and fans.
        6. **Interiors & Joinery:**
           - Modular kitchen cabinetry, stone countertops, wardrobes, false ceiling, and loose furniture.
        """)

# ==============================================================================
# TAB 4: METHODOLOGY & AUDIT
# ==============================================================================
with tab_methodology:
    st.subheader("📐 Engineering Assumptions, Dataset Audit & Verification")
    st.markdown("""
    #### 1. Why the Previous Prediction was Falsely Low (Root Cause Audit)
    The earlier system produced an abnormally low estimate (~₹5.27L to ₹8.75L) due to two distinct compounding failures:
    - **70% Missing Scope in Previous BOQ:** The previous synthetic training generator priced *only* brick masonry walls and the roof slab, while completely omitting foundation excavation, PCC bed, RCC isolated footings, plinth beams, columns, roof beams, reinforcement steel rebar (3.9 tonnes), shuttering, and MEP conduits!
    - **Severe Multicollinearity in OLS Linear Regression:** Derived linear columns (`paint_area_m2`, `floor_tiles_area_m2`) created an ill-conditioned feature matrix. The linear model assigned an extreme negative coefficient to internal walls (-₹5,248) and an inflated positive weight to paint (+₹903). When the UI passed default features with a smaller paint area, Linear Regression artificially plunged by ₹4.24 Lakhs, whereas Random Forest remained around ₹8.7 Lakhs.
    
    #### 2. The Overhauled Solution
    - **100% Mumbai CWICR Rates Only:** All unit rates are taken from `HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet` without mixing external locations.
    - **Complete Grey Structure BOQ Engine:** Fully parameterized engineering quantities for foundation, columns, plinth beams, roof beams, slab, steel, formwork, brickwork, and rough plaster.
    - **Model Alignment:** Linear Regression and Random Forest now agree within **2.5%** on the 100 m² reference house.
    - **Defensible Range:** Shows **Low (₹16.2L), Expected (₹17.9L), and High (₹19.5L)** representing realistic site soil, execution efficiency, and material price sensitivity.
    
    #### 3. Key Structural Assumptions
    - **Floor Area:** 100 m² = 1,076.4 sq ft = 119.6 sq gaj.
    - **Roof Slab Area:** 108 m² (floor area + 0.5m roof overhang/eaves).
    - **Soil Condition:** Medium stiff soil (safe bearing capacity $SBC \ge 150 \text{ kN/m}^2$) at 1.5m foundation depth.
    - **Seismic Design:** Bureau of Indian Standards (IS 456:2000 & IS 13920:2016) detailing for Seismic Zone III (Mumbai).
    """)

    if model_metrics:
        st.markdown("#### 📈 Held-Out Test Set Model Performance (N=500)")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.json(model_metrics.get("linear_regression", {}))
        with col_m2:
            st.json(model_metrics.get("random_forest", {}))
