import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from data_loader import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# 8 Category mappings to search terms in CWICR dataset
CWICR_SEARCH_CRITERIA = {
    "external_brick_wall": {
        "pattern": "ईंटों की बाहरी दीवारों",
        "code_fallback": "KAVO_KARI_KAKAME_KAMEनिर",
        "unit_type": "volume_m3",
        "unit_div": 1.0,
    },
    "internal_brick_wall": {
        "pattern": "ईंटों की आंतरिक दीवारों",
        "code_fallback": "KAVO_KARI_KAKAME_KALI",
        "unit_type": "volume_m3",
        "unit_div": 1.0,
    },
    "rcc_slab": {
        "pattern": "आधार प्लेटों के निर्माण के लिए प्रबलित कंक्रीट",
        "code_fallback": "KANE_KAME_KAKAME_MENE",
        "unit_type": "volume_m3",
        "unit_div": 100.0,  # Rate is per 100 m3
    },
    "internal_plaster": {
        "pattern": "प्लास्टर हाइड्रोइज़ोलेशन",
        "code_fallback": "KAVO_KAME_KAKANE_KAME",
        "unit_type": "area_m2",
        "unit_div": 100.0,  # Rate is per 100 m2
    },
    "floor_tiles": {
        "pattern": "सिरेमिक",
        "section": "Flooring",
        "code_fallback": "MEME_KAME_KARILI_KARI",
        "unit_type": "area_m2",
        "unit_div": 100.0,  # Rate is per 100 m2
    },
    "wall_paint": {
        "pattern": "उन्नत",
        "section": "Painting and Coating",
        "code_fallback": "NERI_KAME_KAKAME_KARI",
        "unit_type": "area_m2",
        "unit_div": 100.0,  # Rate is per 100 m2
    },
    "wooden_door": {
        "pattern": "दरवाजे के फ्रेम की स्थापना और सीलिंग",
        "code_fallback": "SANE_KAME_KATOME_KAME",
        "unit_type": "area_m2",
        "unit_div": 100.0,  # Rate is per 100 m2
    },
    "aluminium_window": {
        "pattern": "खिड़की के फ्रेम में खिड़कियों का निर्माण",
        "code_fallback": "SANE_KAME_KAKALI_KAME",
        "unit_type": "count",
        "unit_div": 100.0,  # Rate is per 100 pieces
    },
}

def resolve_cwicr_rates(df: pd.DataFrame) -> dict:
    """Resolve CWICR work item rates by name pattern and code fallback."""
    scope = df[df["is_scope"] == True].drop_duplicates(subset=["rate_code"]).copy()
    resolved_rates = {}

    print("\n══════════════════════════════════════════════════════════════")
    print("MAPPING QUANTITIES TO CWICR WORK ITEMS (HI MUMBAI)")
    print("══════════════════════════════════════════════════════════════")

    for cat_name, info in CWICR_SEARCH_CRITERIA.items():
        matched_row = None

        # First, search by pattern in rate_original_name or rate_final_name
        pattern = info.get("pattern")
        section = info.get("section")
        
        candidates = scope
        if section and "masterformat_section_title" in candidates.columns:
            sec_match = candidates[candidates["masterformat_section_title"] == section]
            if len(sec_match) > 0:
                candidates = sec_match

        if pattern:
            matches = candidates[
                candidates["rate_original_name"].astype(str).str.contains(pattern, na=False) |
                candidates["rate_final_name"].astype(str).str.contains(pattern, na=False)
            ]
            if len(matches) > 0:
                matched_row = matches.iloc[0]

        # Fallback to code if pattern match failed
        if matched_row is None and "code_fallback" in info:
            code_matches = scope[scope["rate_code"] == info["code_fallback"]]
            if len(code_matches) > 0:
                matched_row = code_matches.iloc[0]

        if matched_row is not None:
            raw_rate = float(matched_row["total_cost_per_position"])
            unit_div = info.get("unit_div", 1.0)
            calibrated_rate = raw_rate / unit_div
            rate_code = matched_row["rate_code"]
            orig_name = str(matched_row["rate_original_name"])
            rate_unit = str(matched_row["rate_unit"])

            resolved_rates[cat_name] = {
                "rate_code": rate_code,
                "name": orig_name,
                "unit": rate_unit,
                "raw_rate": raw_rate,
                "calibrated_rate_per_unit": calibrated_rate,
                "unit_type": info["unit_type"],
            }
            print(f"[FOUND] {cat_name:20s} -> Code: {rate_code:24s} | Unit: {rate_unit:14s} | Base Rate: ₹{raw_rate:10.2f} | Unit Rate: ₹{calibrated_rate:8.2f}")
        else:
            logging.warning(f"No CWICR work item matched for category: {cat_name}. Skipping category (no rates invented).")

    return resolved_rates

# 25 Realistic Residential Templates
PROJECT_TEMPLATES = [
    # 1. Micro Studio / 1RK
    {"name": "Studio 1RK Compact", "area": (30, 42), "floors": [1], "beds": (0, 1), "baths": (1, 1), "kitchens": 1, "living": 1, "wall_h": (2.8, 3.0), "ext_thick": 200, "int_thick": 100, "slab_t": (130, 150)},
    {"name": "Studio 1RK Standard", "area": (40, 52), "floors": [1], "beds": (1, 1), "baths": (1, 1), "kitchens": 1, "living": 1, "wall_h": (2.8, 3.0), "ext_thick": 200, "int_thick": 100, "slab_t": (130, 150)},
    # 2. 1 BHK Apartments
    {"name": "1 BHK Compact", "area": (48, 58), "floors": [1], "beds": (1, 1), "baths": (1, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "int_thick": 100, "slab_t": (140, 150)},
    {"name": "1 BHK Standard", "area": (55, 68), "floors": [1], "beds": (1, 1), "baths": (1, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "int_thick": 100, "slab_t": (140, 150)},
    {"name": "1 BHK Premium", "area": (65, 78), "floors": [1], "beds": (1, 1), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (140, 160)},
    # 3. 2 BHK Apartments
    {"name": "2 BHK Budget", "area": (70, 82), "floors": [1], "beds": (2, 2), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "int_thick": 100, "slab_t": (140, 150)},
    {"name": "2 BHK Standard", "area": (80, 95), "floors": [1], "beds": (2, 2), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (140, 150)},
    {"name": "2 BHK Spacious", "area": (92, 108), "floors": [1], "beds": (2, 2), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 160)},
    {"name": "2 BHK Duplex", "area": (95, 115), "floors": [2], "beds": (2, 2), "baths": (2, 3), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 160)},
    # 4. 2.5 BHK / 3 BHK Compact
    {"name": "2.5 BHK Urban", "area": (100, 118), "floors": [1], "beds": (3, 3), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 160)},
    {"name": "3 BHK Compact", "area": (110, 128), "floors": [1], "beds": (3, 3), "baths": (2, 3), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 160)},
    {"name": "3 BHK Standard Flat", "area": (120, 142), "floors": [1], "beds": (3, 3), "baths": (3, 3), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 160)},
    {"name": "3 BHK Duplex House", "area": (130, 155), "floors": [2], "beds": (3, 3), "baths": (3, 3), "kitchens": 1, "living": 2, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 160)},
    {"name": "3 BHK Luxury", "area": (145, 170), "floors": [1, 2], "beds": (3, 3), "baths": (3, 4), "kitchens": 1, "living": 2, "wall_h": (3.1, 3.3), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 165)},
    # 5. 4 BHK and Large Houses
    {"name": "4 BHK Standard Flat", "area": (155, 185), "floors": [1], "beds": (4, 4), "baths": (3, 4), "kitchens": 1, "living": 2, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 165)},
    {"name": "4 BHK Duplex Villa", "area": (165, 205), "floors": [2], "beds": (4, 4), "baths": (4, 4), "kitchens": 1, "living": 2, "wall_h": (3.1, 3.3), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 165)},
    {"name": "4 BHK Penthouse", "area": (185, 225), "floors": [1, 2], "beds": (4, 4), "baths": (4, 5), "kitchens": 1, "living": 2, "wall_h": (3.1, 3.4), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 170)},
    {"name": "5 BHK Grand Residence", "area": (210, 260), "floors": [2], "beds": (5, 5), "baths": (4, 5), "kitchens": 2, "living": 2, "wall_h": (3.1, 3.4), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 170)},
    # 6. Row Houses / Townhouses
    {"name": "Single-Storey Row House", "area": (60, 80), "floors": [1], "beds": (2, 2), "baths": (1, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "int_thick": 100, "slab_t": (140, 150)},
    {"name": "2-Storey Compact Townhouse", "area": (85, 110), "floors": [2], "beds": (2, 3), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "int_thick": 100, "slab_t": (140, 155)},
    {"name": "2-Storey Standard Townhouse", "area": (115, 140), "floors": [2], "beds": (3, 3), "baths": (2, 3), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 160)},
    {"name": "2-Storey Large Villa", "area": (145, 180), "floors": [2], "beds": (3, 4), "baths": (3, 4), "kitchens": 1, "living": 2, "wall_h": (3.0, 3.3), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 165)},
    {"name": "Independent Bungalow Compact", "area": (90, 120), "floors": [1], "beds": (2, 3), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "int_thick": 100, "slab_t": (145, 160)},
    {"name": "Independent Bungalow 2-Floor", "area": (140, 190), "floors": [2], "beds": (3, 4), "baths": (3, 4), "kitchens": 1, "living": 2, "wall_h": (3.0, 3.3), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 165)},
    {"name": "Luxury Estate House", "area": (200, 280), "floors": [2], "beds": (4, 5), "baths": (4, 5), "kitchens": 2, "living": 2, "wall_h": (3.2, 3.5), "ext_thick": 200, "int_thick": 100, "slab_t": (150, 170)},
]

def generate_dataset(n_samples_per_template: int = 100, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)
    df_cwicr = load_dataset()
    rates = resolve_cwicr_rates(df_cwicr)

    rows = []

    for template in PROJECT_TEMPLATES:
        for _ in range(n_samples_per_template):
            # 1. Primary Features
            total_floor_area_m2 = round(float(np.random.uniform(template["area"][0], template["area"][1])), 2)
            num_floors = int(np.random.choice(template["floors"]))
            num_bedrooms = int(np.random.randint(template["beds"][0], template["beds"][1] + 1))
            num_bathrooms = int(np.random.randint(template["baths"][0], template["baths"][1] + 1))
            num_kitchens = int(template["kitchens"])
            num_living_rooms = int(template["living"])

            wall_height_m = round(float(np.random.uniform(template["wall_h"][0], template["wall_h"][1])), 2)
            wall_thickness_mm = float(template["ext_thick"])
            slab_thickness_mm = round(float(np.random.uniform(template["slab_t"][0], template["slab_t"][1])), 1)

            # 2. Geometry calculations
            footprint_area = total_floor_area_m2 / num_floors
            aspect_ratio = float(np.random.uniform(1.0, 1.45))
            width = np.sqrt(footprint_area / aspect_ratio)
            length = width * aspect_ratio
            perimeter_per_floor = 2.0 * (length + width)
            
            # External wall length total
            external_wall_length_m = round(float(perimeter_per_floor * num_floors * np.random.uniform(0.95, 1.05)), 2)

            # Internal wall length proportional to room partitions
            total_rooms = num_bedrooms + num_bathrooms + num_kitchens + num_living_rooms
            internal_wall_length_m = round(float(
                (length * (num_bedrooms + num_living_rooms) * 0.4 +
                 width * (num_bathrooms + num_kitchens) * 0.45 +
                 np.sqrt(total_floor_area_m2) * 1.5) * np.random.uniform(0.92, 1.08)
            ), 2)

            # Slab area (ground, intermediate, and roof slabs)
            # Typically equal to floor area + roof overhangs / projections
            slab_area_m2 = round(float(total_floor_area_m2 * np.random.uniform(1.02, 1.12)), 2)

            # Doors and Windows
            num_doors = int(1 + num_bedrooms + num_bathrooms + num_kitchens + np.random.choice([0, 1]))
            num_windows = int(max(2, num_bedrooms * np.random.choice([1, 2]) + num_living_rooms * 2 + num_kitchens + num_bathrooms))

            avg_door_area = float(np.random.uniform(1.85, 2.10))  # standard ~0.9m x 2.1m
            total_door_area_m2 = round(float(num_doors * avg_door_area), 2)

            avg_window_area = float(np.random.uniform(1.4, 2.0))   # standard ~1.2m x 1.4m
            total_window_area_m2 = round(float(num_windows * avg_window_area), 2)

            # Derived areas according to specification
            gross_external_wall_area = external_wall_length_m * wall_height_m
            external_wall_net_area = max(0.0, gross_external_wall_area - total_door_area_m2 - total_window_area_m2)
            internal_wall_area = internal_wall_length_m * wall_height_m

            floor_tiles_area_m2 = round(float(total_floor_area_m2 * np.random.uniform(0.92, 0.98)), 2)

            # Paint area: two coats of paint on (internal walls both sides + inside of ext wall + ceilings)
            total_paintable_wall_area = external_wall_net_area + (internal_wall_area * 2.0)
            ceiling_area = total_floor_area_m2
            paint_area_m2 = round(float((total_paintable_wall_area + ceiling_area) * 2.0), 2)

            # 3. Material Quantities & CWICR Cost Calculation
            ext_wall_vol_m3 = external_wall_net_area * (wall_thickness_mm / 1000.0)
            int_wall_vol_m3 = internal_wall_area * (template["int_thick"] / 1000.0)
            slab_volume_m3 = slab_area_m2 * (slab_thickness_mm / 1000.0)
            plaster_area_m2 = total_paintable_wall_area + ceiling_area

            # Step 4: Σ (quantity × CWICR_rate_for_that_item)
            cost_parts = {}
            if "external_brick_wall" in rates:
                cost_parts["ext_wall"] = ext_wall_vol_m3 * rates["external_brick_wall"]["calibrated_rate_per_unit"]
            if "internal_brick_wall" in rates:
                cost_parts["int_wall"] = int_wall_vol_m3 * rates["internal_brick_wall"]["calibrated_rate_per_unit"]
            if "rcc_slab" in rates:
                cost_parts["slab"] = slab_volume_m3 * rates["rcc_slab"]["calibrated_rate_per_unit"]
            if "internal_plaster" in rates:
                cost_parts["plaster"] = plaster_area_m2 * rates["internal_plaster"]["calibrated_rate_per_unit"]
            if "floor_tiles" in rates:
                cost_parts["tiles"] = floor_tiles_area_m2 * rates["floor_tiles"]["calibrated_rate_per_unit"]
            if "wall_paint" in rates:
                cost_parts["paint"] = paint_area_m2 * rates["wall_paint"]["calibrated_rate_per_unit"]
            if "wooden_door" in rates:
                cost_parts["doors"] = total_door_area_m2 * rates["wooden_door"]["calibrated_rate_per_unit"]
            if "aluminium_window" in rates:
                cost_parts["windows"] = num_windows * rates["aluminium_window"]["calibrated_rate_per_unit"]

            # Small realistic site/installation variation (+/- 2%)
            site_factor = float(np.random.uniform(0.98, 1.02))
            total_cost_inr = round(float(sum(cost_parts.values()) * site_factor), 2)

            rows.append({
                "total_floor_area_m2": total_floor_area_m2,
                "num_floors": num_floors,
                "num_bedrooms": num_bedrooms,
                "num_bathrooms": num_bathrooms,
                "num_kitchens": num_kitchens,
                "num_living_rooms": num_living_rooms,
                "external_wall_length_m": external_wall_length_m,
                "internal_wall_length_m": internal_wall_length_m,
                "wall_height_m": wall_height_m,
                "wall_thickness_mm": wall_thickness_mm,
                "slab_area_m2": slab_area_m2,
                "slab_thickness_mm": slab_thickness_mm,
                "num_doors": num_doors,
                "num_windows": num_windows,
                "total_door_area_m2": total_door_area_m2,
                "total_window_area_m2": total_window_area_m2,
                "floor_tiles_area_m2": floor_tiles_area_m2,
                "paint_area_m2": paint_area_m2,
                "total_cost_inr": total_cost_inr,
            })

    dataset = pd.DataFrame(rows)
    return dataset

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("[INFO] Starting synthetic training data generation...")
    df_data = generate_dataset(n_samples_per_template=100)

    output_path = Path("training_data.csv")
    df_data.to_csv(output_path, index=False)

    print("\n══════════════════════════════════════════════════════════════")
    print(f"[SUCCESS] Saved synthetic dataset to: {output_path.resolve()}")
    print(f"Number of rows: {len(df_data)}")
    print(f"Number of columns: {len(df_data.columns)}")
    print(f"Min total_cost_inr:   ₹{df_data['total_cost_inr'].min():,.2f}")
    print(f"Max total_cost_inr:   ₹{df_data['total_cost_inr'].max():,.2f}")
    print(f"Mean total_cost_inr:  ₹{df_data['total_cost_inr'].mean():,.2f}")
    print("══════════════════════════════════════════════════════════════\n")
    print("Columns in training_data.csv:")
    print(df_data.columns.tolist())
