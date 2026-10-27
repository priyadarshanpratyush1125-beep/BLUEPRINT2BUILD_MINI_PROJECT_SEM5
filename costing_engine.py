import math
from typing import Any, Dict, List, Tuple

# ==============================================================================
# CWICR HI MUMBAI WORK ITEMS & UNIT RATES (OFFICIAL DDC CWICR PARQUET)
# Location: Mumbai, Maharashtra, India (INR)
# All rates are calibrated to CWICR HI Mumbai position rates
# ==============================================================================
CWICR_GREY_STRUCTURE_RATES = {
    "earthwork_excavation": {
        "code": "KAME_KAME_KAKAME_KATOनिर",
        "description": "मिट्टी का विकास / Excavation in soil group 3 for footings & trenches",
        "unit": "m3",
        "raw_unit": "1000 घन मीटर",
        "cwicr_rate": 246276.27 / 1000.0,  # ₹246.28 / m3
        "material_pct": 0.05,
        "labor_pct": 0.65,
        "machine_pct": 0.30,
    },
    "plinth_filling_compaction": {
        "code": "MEME_KAME_KAKAME_KAME",
        "description": "भूमि का संकुचन / Soil compaction, gravel bed & plinth filling",
        "unit": "m2",
        "raw_unit": "100 वर्ग मीटर",
        "cwicr_rate": 15957.43 / 100.0,  # ₹159.57 / m2
        "material_pct": 0.40,
        "labor_pct": 0.45,
        "machine_pct": 0.15,
    },
    "pcc_footing_floor_bed": {
        "code": "KANE_KAME_KAKAME_KAMEनिर",
        "description": "कंक्रीट की तैयारी / Plain Cement Concrete (PCC 1:4:8) for footing base & sub-floor",
        "unit": "m3",
        "raw_unit": "100 घन मीटर",
        "cwicr_rate": 558354.71 / 100.0,  # ₹5,583.55 / m3
        "material_pct": 0.72,
        "labor_pct": 0.22,
        "machine_pct": 0.06,
    },
    "rcc_footings": {
        "code": "KANE_KAME_KAKAME_MESA",
        "description": "कंक्रीट की सपाट नींव की प्लेटों / Reinforced concrete isolated pad & trapezoidal footings",
        "unit": "m3",
        "raw_unit": "100 घन मीटर",
        "cwicr_rate": 544567.40 / 100.0,  # ₹5,445.67 / m3
        "material_pct": 0.70,
        "labor_pct": 0.24,
        "machine_pct": 0.06,
    },
    "rcc_columns": {
        "code": "KANE_KAME_KAKAME_KARIनिर",
        "description": "कॉलम के लिए कंक्रीट / Reinforced concrete structural columns (ground to roof)",
        "unit": "m3",
        "raw_unit": "100 घन मीटर",
        "cwicr_rate": 740288.43 / 100.0,  # ₹7,402.88 / m3
        "material_pct": 0.68,
        "labor_pct": 0.26,
        "machine_pct": 0.06,
    },
    "rcc_plinth_beams": {
        "code": "KANE_KALI_KAKARI_KARI",
        "description": "बेल्टों की स्थापना / Reinforced concrete plinth beams & ground tie beams",
        "unit": "m3",
        "raw_unit": "100 घन मीटर",
        "cwicr_rate": 1402325.05 / 100.0,  # ₹14,023.25 / m3
        "material_pct": 0.66,
        "labor_pct": 0.28,
        "machine_pct": 0.06,
    },
    "rcc_roof_beams_lintels": {
        "code": "KANE_KALI_KAKARI_KARI",
        "description": "सिविल भवनों के रिगेलों / Reinforced concrete roof frame beams & door/window lintels",
        "unit": "m3",
        "raw_unit": "100 घन मीटर",
        "cwicr_rate": 1402325.05 / 100.0,  # ₹14,023.25 / m3
        "material_pct": 0.66,
        "labor_pct": 0.28,
        "machine_pct": 0.06,
    },
    "rcc_roof_slab": {
        "code": "KANE_KAME_KAKAME_MENE",
        "description": "आधार प्लेटों के प्रबलित कंक्रीट: सपाट / Reinforced concrete flat roof slab",
        "unit": "m3",
        "raw_unit": "100 घन मीटर",
        "cwicr_rate": 991235.84 / 100.0,  # ₹9,912.36 / m3
        "material_pct": 0.69,
        "labor_pct": 0.25,
        "machine_pct": 0.06,
    },
    "steel_reinforcement_rebar": {
        "code": "KANE_KATO_KAKAPU_MEPU",
        "description": "सुदृढीकरण आर्मेचर / Fe500D TMT reinforcement steel: supply, cutting, bending, binding & placement",
        "unit": "tonne",
        "raw_unit": "टन",
        "cwicr_rate": 57860.78,  # ₹57,860.78 / MT (₹57.86 / kg)
        "material_pct": 0.82,
        "labor_pct": 0.18,
        "machine_pct": 0.00,
    },
    "formwork_shuttering": {
        "code": "KANE_KATO_KAKAME_KAMEनिर",
        "description": "ऊँचे रॉस्टवेरक फॉर्मवर्क / Plywood & steel centering, shuttering, propping & striking",
        "unit": "m2",
        "raw_unit": "100 वर्ग मीटर",
        "cwicr_rate": 55249.30 / 100.0,  # ₹552.49 / m2
        "material_pct": 0.35,
        "labor_pct": 0.60,
        "machine_pct": 0.05,
    },
    "external_brick_masonry": {
        "code": "KAVO_KARI_KAKAME_KAMEनिर",
        "description": "ईंटों की बाहरी दीवारों की निर्माण / 200mm external burnt-clay brick masonry in CM 1:6",
        "unit": "m3",
        "raw_unit": "घन मीटर",
        "cwicr_rate": 11829.07,  # ₹11,829.07 / m3
        "material_pct": 0.72,
        "labor_pct": 0.28,
        "machine_pct": 0.00,
    },
    "internal_brick_masonry": {
        "code": "KAVO_KARI_KAKAME_KALI",
        "description": "ईंटों की आंतरिक दीवारों की निर्माण / 100mm internal partition brick masonry in CM 1:4",
        "unit": "m3",
        "raw_unit": "घन मीटर",
        "cwicr_rate": 11722.95,  # ₹11,722.95 / m3
        "material_pct": 0.71,
        "labor_pct": 0.29,
        "machine_pct": 0.00,
    },
    "parapet_wall_masonry": {
        "code": "KAVO_KARI_KAKAME_KALI",
        "description": "छत की मुंडेर / 100mm terrace parapet brick wall (1.0m height) in CM 1:4",
        "unit": "m3",
        "raw_unit": "घन मीटर",
        "cwicr_rate": 11722.95,  # ₹11,722.95 / m3
        "material_pct": 0.71,
        "labor_pct": 0.29,
        "machine_pct": 0.00,
    },
    "rough_cement_plastering": {
        "code": "KAVO_KAME_KAKANE_KAME",
        "description": "प्लास्टर हाइड्रोइज़ोलेशन / 12-15mm single-coat rough cement plaster for grey shell protection",
        "unit": "m2",
        "raw_unit": "100 वर्ग मीटर",
        "cwicr_rate": 19698.45 / 100.0,  # ₹196.98 / m2
        "material_pct": 0.58,
        "labor_pct": 0.42,
        "machine_pct": 0.00,
    },
    "mep_conduits_piping_roughins": {
        "code": "MENE_KAME_KAKAME_KAMEनिर",
        "description": "विद्युत और पाइपलाइन नाली / Concealed electrical conduit pipes & plumbing drainage rough-ins",
        "unit": "sqft",
        "raw_unit": "100 मीटर / sqft",
        "cwicr_rate": 140.0,  # ₹140 / sq ft of built-up area
        "material_pct": 0.60,
        "labor_pct": 0.40,
        "machine_pct": 0.00,
    },
}

# ==============================================================================
# UNIT CONVERSION FUNCTIONS
# ==============================================================================
SQM_TO_SQFT = 10.7639104
SQFT_TO_SQGAJ = 1.0 / 9.0  # 1 Gaj (sq yard) = 9 sq ft
SQM_TO_SQGAJ = SQM_TO_SQFT * SQFT_TO_SQGAJ  # 1.19599

def sqm_to_sqft(m2: float) -> float:
    """Convert square metres to square feet."""
    return float(m2) * SQM_TO_SQFT

def sqft_to_sqgaj(sqft: float) -> float:
    """Convert square feet to square gaj (square yards)."""
    return float(sqft) * SQFT_TO_SQGAJ

def sqm_to_sqgaj(m2: float) -> float:
    """Convert square metres directly to square gaj."""
    return float(m2) * SQM_TO_SQGAJ

def format_inr(number: float, with_symbol: bool = True) -> str:
    """
    Format number according to Indian Currency Numbering System.
    Example: 1762604.5 -> '₹17,62,605' (no paise for whole-house budgeting)
    """
    if number is None or math.isnan(number):
        return "₹0" if with_symbol else "0"

    is_negative = number < 0
    rounded = int(round(abs(number)))
    s = str(rounded)

    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        # Group rest in pairs of 2 from right to left
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ",".join(groups) + "," + last3

    prefix = ("-" if is_negative else "") + ("₹" if with_symbol else "")
    return prefix + formatted

def format_lakhs_crores(number: float) -> str:
    """Format large INR numbers into Lakhs or Crores representation."""
    if number is None or math.isnan(number):
        return "₹0.00 Lakh"
    val = abs(number)
    if val >= 10_000_000:
        return f"₹{number / 10_000_000:.2f} Cr"
    elif val >= 100_000:
        return f"₹{number / 100_000:.2f} Lakh"
    else:
        return format_inr(number)

# ==============================================================================
# COMPREHENSIVE BILL OF QUANTITIES (BOQ) ENGINE FOR GREY STRUCTURE
# ==============================================================================
def calculate_grey_structure_boq(features: Dict[str, Any]) -> Dict[str, Any]:
    """
    Derive accurate physical engineering quantities from architectural dimensions
    and calculate itemized cost calibrated to CWICR HI Mumbai rates.
    """
    total_floor_area_m2 = float(features.get("total_floor_area_m2", 100.0))
    num_floors = int(features.get("num_floors", 1))
    num_bedrooms = int(features.get("num_bedrooms", 3))
    num_bathrooms = int(features.get("num_bathrooms", 2))
    num_kitchens = int(features.get("num_kitchens", 1))
    num_living_rooms = int(features.get("num_living_rooms", 1))

    external_wall_length_m = float(features.get("external_wall_length_m", 42.0))
    internal_wall_length_m = float(features.get("internal_wall_length_m", 35.0))
    wall_height_m = float(features.get("wall_height_m", 3.0))
    wall_thickness_mm = float(features.get("wall_thickness_mm", 200.0))
    slab_area_m2 = float(features.get("slab_area_m2", total_floor_area_m2 * 1.08))
    slab_thickness_mm = float(features.get("slab_thickness_mm", 135.0))

    total_door_area_m2 = float(features.get("total_door_area_m2", 14.0))
    total_window_area_m2 = float(features.get("total_window_area_m2", 9.6))

    # Structural engineering parameter derivations
    floor_area_sqft = sqm_to_sqft(total_floor_area_m2)
    floor_area_gaj = sqft_to_sqgaj(floor_area_sqft)

    # Columns count: typically 1 column every 3m to 4m grid spacing
    # For 100 m2 house, typically 12 to 16 columns (mean 14)
    num_columns = int(features.get("num_columns", max(8, int(math.ceil(total_floor_area_m2 / 7.2)))))

    # Foundation depth: 1.5m in Mumbai soil (N >= 15)
    foundation_depth_m = float(features.get("foundation_depth_m", 1.5))
    plinth_height_m = float(features.get("plinth_height_m", 0.6))
    steel_intensity_kg_per_m3 = float(features.get("steel_intensity_kg_per_m3", 105.0))

    # 1. Earthwork & Excavation
    # Footing pits (1.5m x 1.5m x depth) + plinth beam trenches
    pit_vol_per_col = 1.5 * 1.5 * foundation_depth_m
    plinth_trench_vol = (external_wall_length_m + (internal_wall_length_m * 0.7)) * 0.45 * 0.6
    excavation_m3 = (num_columns * pit_vol_per_col) + plinth_trench_vol

    # 2. Plinth filling & compaction
    plinth_filling_m2 = total_floor_area_m2

    # 3. PCC Bed (1:4:8) for footings (100mm) & sub-floor base (75mm)
    pcc_footings_m3 = num_columns * (1.5 * 1.5 * 0.10)
    pcc_floor_m3 = total_floor_area_m2 * 0.075
    pcc_total_m3 = pcc_footings_m3 + pcc_floor_m3

    # 4. RCC Footings (Trapezoidal isolated pads: avg 1.2m x 1.2m x 0.35m)
    rcc_footings_m3 = num_columns * (1.2 * 1.2 * 0.35)

    # 5. RCC Columns (230mm x 300mm from footing top to roof slab)
    col_total_height_m = foundation_depth_m + plinth_height_m + (wall_height_m * num_floors)
    rcc_columns_m3 = num_columns * (0.23 * 0.30 * col_total_height_m)

    # 6. RCC Plinth Beams & Tie Beams (230mm x 300mm)
    beam_span_plinth_m = external_wall_length_m + (internal_wall_length_m * 0.85)
    rcc_plinth_beams_m3 = beam_span_plinth_m * 0.23 * 0.30

    # 7. RCC Roof Beams & Lintels (Roof beams: 230mm x 350mm; Lintels: 230mm x 150mm)
    beam_span_roof_m = external_wall_length_m + (internal_wall_length_m * 0.85)
    lintel_length_m = (total_door_area_m2 / 2.1) * 1.2 + (total_window_area_m2 / 1.4) * 1.3
    rcc_roof_beams_m3 = (beam_span_roof_m * 0.23 * 0.35) + (lintel_length_m * 0.23 * 0.15)

    # 8. RCC Roof Slab
    slab_thickness_m = slab_thickness_mm / 1000.0
    rcc_roof_slab_m3 = slab_area_m2 * slab_thickness_m

    # Total RCC Volume
    total_rcc_m3 = rcc_footings_m3 + rcc_columns_m3 + rcc_plinth_beams_m3 + rcc_roof_beams_m3 + rcc_roof_slab_m3

    # 9. Steel Reinforcement Rebar (Fe500D TMT bars)
    steel_tonnes = (total_rcc_m3 * steel_intensity_kg_per_m3) / 1000.0

    # 10. Shuttering / Formwork
    shuttering_footings_m2 = num_columns * (4 * 1.2 * 0.35)
    shuttering_columns_m2 = num_columns * (2 * (0.23 + 0.30) * (wall_height_m + plinth_height_m))
    shuttering_beams_m2 = (beam_span_plinth_m + beam_span_roof_m) * (0.23 + 2 * 0.35)
    shuttering_slab_m2 = slab_area_m2 + (math.sqrt(slab_area_m2) * 4 * slab_thickness_m)
    total_shuttering_m2 = (
        shuttering_footings_m2 * 0.5  # earth sides don't need shuttering
        + shuttering_columns_m2
        + shuttering_beams_m2
        + shuttering_slab_m2
    )

    # 11. External Brick Masonry (200mm thick)
    ext_gross_area = external_wall_length_m * wall_height_m
    ext_net_area = max(0.0, ext_gross_area - total_door_area_m2 - total_window_area_m2)
    ext_wall_thickness_m = wall_thickness_mm / 1000.0
    external_brick_m3 = ext_net_area * ext_wall_thickness_m

    # 12. Internal Brick Masonry (100mm partition walls)
    int_gross_area = internal_wall_length_m * wall_height_m
    int_doors_area = min(int_gross_area * 0.2, total_door_area_m2 * 0.75)
    int_net_area = max(0.0, int_gross_area - int_doors_area)
    internal_brick_m3 = int_net_area * 0.10

    # 13. Parapet Wall Masonry (1.0m height on terrace perimeter)
    parapet_length_m = external_wall_length_m / num_floors
    parapet_brick_m3 = parapet_length_m * 1.0 * 0.10

    # 14. Rough Cement Plastering (12-15mm single coat on ceilings + walls)
    internal_plaster_m2 = (int_net_area * 2.0) + ext_net_area + total_floor_area_m2
    external_plaster_m2 = ext_net_area
    total_plaster_m2 = internal_plaster_m2 + external_plaster_m2

    # 15. MEP Conduits & Plumbing rough-ins
    mep_builtup_sqft = floor_area_sqft

    # --------------------------------------------------------------------------
    # ITEMISED COST BREAKDOWN ACCORDING TO CWICR HI MUMBAI
    # --------------------------------------------------------------------------
    boq_items = [
        {
            "key": "earthwork_excavation",
            "quantity": round(excavation_m3, 2),
            "rate_key": "earthwork_excavation",
        },
        {
            "key": "plinth_filling_compaction",
            "quantity": round(plinth_filling_m2, 2),
            "rate_key": "plinth_filling_compaction",
        },
        {
            "key": "pcc_footing_floor_bed",
            "quantity": round(pcc_total_m3, 2),
            "rate_key": "pcc_footing_floor_bed",
        },
        {
            "key": "rcc_footings",
            "quantity": round(rcc_footings_m3, 2),
            "rate_key": "rcc_footings",
        },
        {
            "key": "rcc_columns",
            "quantity": round(rcc_columns_m3, 2),
            "rate_key": "rcc_columns",
        },
        {
            "key": "rcc_plinth_beams",
            "quantity": round(rcc_plinth_beams_m3, 2),
            "rate_key": "rcc_plinth_beams",
        },
        {
            "key": "rcc_roof_beams_lintels",
            "quantity": round(rcc_roof_beams_m3, 2),
            "rate_key": "rcc_roof_beams_lintels",
        },
        {
            "key": "rcc_roof_slab",
            "quantity": round(rcc_roof_slab_m3, 2),
            "rate_key": "rcc_roof_slab",
        },
        {
            "key": "steel_reinforcement_rebar",
            "quantity": round(steel_tonnes, 3),
            "rate_key": "steel_reinforcement_rebar",
        },
        {
            "key": "formwork_shuttering",
            "quantity": round(total_shuttering_m2, 2),
            "rate_key": "formwork_shuttering",
        },
        {
            "key": "external_brick_masonry",
            "quantity": round(external_brick_m3, 2),
            "rate_key": "external_brick_masonry",
        },
        {
            "key": "internal_brick_masonry",
            "quantity": round(internal_brick_m3, 2),
            "rate_key": "internal_brick_masonry",
        },
        {
            "key": "parapet_wall_masonry",
            "quantity": round(parapet_brick_m3, 2),
            "rate_key": "parapet_wall_masonry",
        },
        {
            "key": "rough_cement_plastering",
            "quantity": round(total_plaster_m2, 2),
            "rate_key": "rough_cement_plastering",
        },
        {
            "key": "mep_conduits_piping_roughins",
            "quantity": round(mep_builtup_sqft, 2),
            "rate_key": "mep_conduits_piping_roughins",
        },
    ]

    itemised_table: List[Dict[str, Any]] = []
    base_material_cost = 0.0
    base_labor_cost = 0.0
    base_machine_cost = 0.0
    total_base_direct_cost = 0.0

    for item in boq_items:
        r_info = CWICR_GREY_STRUCTURE_RATES[item["rate_key"]]
        qty = item["quantity"]
        rate = r_info["cwicr_rate"]
        item_total = round(qty * rate, 2)

        mat_part = round(item_total * r_info["material_pct"], 2)
        lab_part = round(item_total * r_info["labor_pct"], 2)
        mac_part = round(item_total * r_info["machine_pct"], 2)

        base_material_cost += mat_part
        base_labor_cost += lab_part
        base_machine_cost += mac_part
        total_base_direct_cost += item_total

        itemised_table.append({
            "activity": r_info["description"].split(" / ")[-1],
            "activity_hi": r_info["description"].split(" / ")[0],
            "rate_code": r_info["code"],
            "quantity": qty,
            "unit": r_info["unit"],
            "cwicr_rate_inr": round(rate, 2),
            "total_cost_inr": item_total,
            "material_cost_inr": mat_part,
            "labor_cost_inr": lab_part,
            "machine_cost_inr": mac_part,
        })

    return {
        "floor_area_m2": total_floor_area_m2,
        "floor_area_sqft": floor_area_sqft,
        "floor_area_gaj": floor_area_gaj,
        "num_columns": num_columns,
        "total_rcc_m3": round(total_rcc_m3, 2),
        "steel_tonnes": round(steel_tonnes, 3),
        "total_base_direct_cost": round(total_base_direct_cost, 2),
        "base_material_cost": round(base_material_cost, 2),
        "base_labor_cost": round(base_labor_cost, 2),
        "base_machine_cost": round(base_machine_cost, 2),
        "itemised_table": itemised_table,
    }

# ==============================================================================
# COST RANGE & SENSITIVITY CALCULATION
# ==============================================================================
def calculate_cost_range(
    base_direct_cost: float,
    floor_area_sqft: float,
    overhead_pct: float = 7.5,
    profit_pct: float = 7.5,
    contingency_pct: float = 3.0,
    site_condition: str = "Standard Mumbai Suburban",
) -> Dict[str, Any]:
    """
    Constructs a defensible low, expected, and high cost range based on:
    - Favorable vs Adverse site soil condition variance (-5% to +8%)
    - Local material volatility / steel & cement fluctuations (-3% to +6%)
    - Explicit contractor markups & contingency compounding.
    """
    # Site variance parameters
    site_factors = {
        "Favorable (Firm ground, shallow water table)": {"low_adj": -0.06, "exp_adj": -0.03, "high_adj": 0.02},
        "Standard Mumbai Suburban": {"low_adj": -0.05, "exp_adj": 0.00, "high_adj": 0.06},
        "Difficult / Soft Marine Clay / Waterlogged": {"low_adj": 0.02, "exp_adj": 0.07, "high_adj": 0.14},
    }
    factors = site_factors.get(site_condition, site_factors["Standard Mumbai Suburban"])

    # Base cost adjusted for conditions
    low_base = base_direct_cost * (1.0 + factors["low_adj"])
    exp_base = base_direct_cost * (1.0 + factors["exp_adj"])
    high_base = base_direct_cost * (1.0 + factors["high_adj"])

    # Markups
    markup_multiplier = 1.0 + ((overhead_pct + profit_pct + contingency_pct) / 100.0)

    low_total = round(low_base * (1.0 + (overhead_pct * 0.8 + profit_pct * 0.8) / 100.0))
    expected_total = round(exp_base * markup_multiplier)
    high_total = round(high_base * (1.0 + (overhead_pct * 1.1 + profit_pct * 1.1 + contingency_pct * 1.5) / 100.0))

    overhead_amount = round(exp_base * (overhead_pct / 100.0))
    profit_amount = round(exp_base * (profit_pct / 100.0))
    contingency_amount = round(exp_base * (contingency_pct / 100.0))

    low_sqft = round(low_total / floor_area_sqft, 1)
    exp_sqft = round(expected_total / floor_area_sqft, 1)
    high_sqft = round(high_total / floor_area_sqft, 1)

    low_gaj = round(low_total / sqft_to_sqgaj(floor_area_sqft), 1)
    exp_gaj = round(expected_total / sqft_to_sqgaj(floor_area_sqft), 1)
    high_gaj = round(high_total / sqft_to_sqgaj(floor_area_sqft), 1)

    return {
        "base_direct_cost": base_direct_cost,
        "low_base": low_base,
        "exp_base": exp_base,
        "high_base": high_base,
        "low_total": low_total,
        "expected_total": expected_total,
        "high_total": high_total,
        "overhead_amount": overhead_amount,
        "profit_amount": profit_amount,
        "contingency_amount": contingency_amount,
        "total_markups": overhead_amount + profit_amount + contingency_amount,
        "overhead_pct": overhead_pct,
        "profit_pct": profit_pct,
        "contingency_pct": contingency_pct,
        "low_sqft": low_sqft,
        "exp_sqft": exp_sqft,
        "high_sqft": high_sqft,
        "low_gaj": low_gaj,
        "exp_gaj": exp_gaj,
        "high_gaj": high_gaj,
    }
