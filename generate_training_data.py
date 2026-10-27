import logging
import math
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from costing_engine import calculate_grey_structure_boq, CWICR_GREY_STRUCTURE_RATES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# 25 Realistic Residential Templates across urban/suburban Mumbai
PROJECT_TEMPLATES = [
    # 1. 1RK Studio Units
    {"name": "Studio 1RK Compact", "area": (28, 38), "floors": [1], "beds": (0, 1), "baths": (1, 1), "kitchens": 1, "living": 1, "wall_h": (2.8, 3.0), "ext_thick": 200, "slab_t": (125, 140)},
    {"name": "Studio 1RK Standard", "area": (38, 48), "floors": [1], "beds": (1, 1), "baths": (1, 1), "kitchens": 1, "living": 1, "wall_h": (2.8, 3.0), "ext_thick": 200, "slab_t": (125, 140)},
    # 2. 1 BHK Apartments & Houses
    {"name": "1 BHK Compact", "area": (48, 58), "floors": [1], "beds": (1, 1), "baths": (1, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "slab_t": (130, 145)},
    {"name": "1 BHK Standard", "area": (58, 68), "floors": [1], "beds": (1, 1), "baths": (1, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "slab_t": (130, 145)},
    {"name": "1 BHK Premium", "area": (65, 75), "floors": [1], "beds": (1, 1), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (130, 150)},
    # 3. 2 BHK Ground-floor / Single Storey
    {"name": "2 BHK Budget", "area": (70, 82), "floors": [1], "beds": (2, 2), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "slab_t": (130, 145)},
    {"name": "2 BHK Standard", "area": (80, 92), "floors": [1], "beds": (2, 2), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (130, 150)},
    {"name": "2 BHK Spacious", "area": (90, 105), "floors": [1], "beds": (2, 2), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (130, 150)},
    {"name": "2 BHK Duplex", "area": (95, 115), "floors": [2], "beds": (2, 2), "baths": (2, 3), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "slab_t": (130, 150)},
    # 4. 3 BHK Houses (Core Focus: 100 m2 / 1076 sq ft)
    {"name": "3 BHK Urban Compact", "area": (95, 108), "floors": [1], "beds": (3, 3), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (130, 150)},
    {"name": "3 BHK Standard Ground Floor", "area": (100, 115), "floors": [1], "beds": (3, 3), "baths": (2, 3), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (130, 150)},
    {"name": "3 BHK Spacious Bungalow", "area": (115, 135), "floors": [1], "beds": (3, 3), "baths": (3, 3), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (135, 150)},
    {"name": "3 BHK Duplex House", "area": (120, 145), "floors": [2], "beds": (3, 3), "baths": (3, 3), "kitchens": 1, "living": 2, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (135, 150)},
    {"name": "3 BHK Luxury Villa", "area": (135, 160), "floors": [1, 2], "beds": (3, 3), "baths": (3, 4), "kitchens": 1, "living": 2, "wall_h": (3.1, 3.3), "ext_thick": 200, "slab_t": (135, 155)},
    # 5. 4 BHK & Large Houses
    {"name": "4 BHK Standard Ground Floor", "area": (140, 165), "floors": [1], "beds": (4, 4), "baths": (3, 4), "kitchens": 1, "living": 2, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (135, 155)},
    {"name": "4 BHK Duplex Villa", "area": (160, 195), "floors": [2], "beds": (4, 4), "baths": (4, 4), "kitchens": 1, "living": 2, "wall_h": (3.1, 3.3), "ext_thick": 200, "slab_t": (140, 160)},
    {"name": "4 BHK Penthouse / Large Estate", "area": (180, 220), "floors": [1, 2], "beds": (4, 4), "baths": (4, 5), "kitchens": 1, "living": 2, "wall_h": (3.1, 3.4), "ext_thick": 200, "slab_t": (140, 160)},
    {"name": "5 BHK Grand Residence", "area": (205, 260), "floors": [2], "beds": (5, 5), "baths": (4, 5), "kitchens": 2, "living": 2, "wall_h": (3.1, 3.4), "ext_thick": 200, "slab_t": (140, 165)},
    # 6. Row Houses & Townhouses
    {"name": "Single-Storey Row House", "area": (55, 75), "floors": [1], "beds": (2, 2), "baths": (1, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "slab_t": (130, 145)},
    {"name": "2-Storey Compact Townhouse", "area": (80, 105), "floors": [2], "beds": (2, 3), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (2.9, 3.1), "ext_thick": 200, "slab_t": (130, 150)},
    {"name": "2-Storey Standard Townhouse", "area": (110, 135), "floors": [2], "beds": (3, 3), "baths": (2, 3), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (135, 155)},
    {"name": "2-Storey Large Villa", "area": (140, 175), "floors": [2], "beds": (3, 4), "baths": (3, 4), "kitchens": 1, "living": 2, "wall_h": (3.0, 3.3), "ext_thick": 200, "slab_t": (135, 160)},
    {"name": "Independent Bungalow Compact", "area": (85, 115), "floors": [1], "beds": (2, 3), "baths": (2, 2), "kitchens": 1, "living": 1, "wall_h": (3.0, 3.2), "ext_thick": 200, "slab_t": (130, 150)},
    {"name": "Independent Bungalow 2-Floor", "area": (135, 185), "floors": [2], "beds": (3, 4), "baths": (3, 4), "kitchens": 1, "living": 2, "wall_h": (3.0, 3.3), "ext_thick": 200, "slab_t": (135, 160)},
    {"name": "Luxury Estate House", "area": (195, 275), "floors": [2], "beds": (4, 5), "baths": (4, 5), "kitchens": 2, "living": 2, "wall_h": (3.2, 3.5), "ext_thick": 200, "slab_t": (140, 165)},
]

FEATURE_COLUMNS = [
    "total_floor_area_m2",
    "num_floors",
    "num_bedrooms",
    "num_bathrooms",
    "num_kitchens",
    "num_living_rooms",
    "external_wall_length_m",
    "internal_wall_length_m",
    "wall_height_m",
    "wall_thickness_mm",
    "slab_area_m2",
    "slab_thickness_mm",
    "num_columns",
    "foundation_depth_m",
    "plinth_height_m",
    "steel_intensity_kg_per_m3",
    "total_door_area_m2",
    "total_window_area_m2",
]

def generate_dataset(n_samples_per_template: int = 100, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)
    rows: List[Dict[str, Any]] = []

    print("\n══════════════════════════════════════════════════════════════")
    print("GENERATING SYNTHETIC CWICR-CALIBRATED GREY STRUCTURE PROJECTS")
    print("Location: Mumbai, Maharashtra, India (INR)")
    print("══════════════════════════════════════════════════════════════")

    for template in PROJECT_TEMPLATES:
        for _ in range(n_samples_per_template):
            # Primary architectural features
            total_floor_area_m2 = round(float(np.random.uniform(template["area"][0], template["area"][1])), 2)
            num_floors = int(np.random.choice(template["floors"]))
            num_bedrooms = int(np.random.randint(template["beds"][0], template["beds"][1] + 1))
            num_bathrooms = int(np.random.randint(template["baths"][0], template["baths"][1] + 1))
            num_kitchens = int(template["kitchens"])
            num_living_rooms = int(template["living"])

            wall_height_m = round(float(np.random.uniform(template["wall_h"][0], template["wall_h"][1])), 2)
            wall_thickness_mm = float(template["ext_thick"])
            slab_thickness_mm = round(float(np.random.uniform(template["slab_t"][0], template["slab_t"][1])), 1)

            # Footprint geometry & perimeter
            footprint_area = total_floor_area_m2 / num_floors
            aspect_ratio = float(np.random.uniform(1.05, 1.40))
            width = np.sqrt(footprint_area / aspect_ratio)
            length = width * aspect_ratio
            perimeter_per_floor = 2.0 * (length + width)

            external_wall_length_m = round(float(perimeter_per_floor * num_floors * np.random.uniform(0.96, 1.04)), 2)

            # Internal partition walls
            rooms_count = num_bedrooms + num_bathrooms + num_kitchens + num_living_rooms
            internal_wall_length_m = round(float(
                (length * (num_bedrooms + num_living_rooms) * 0.38 +
                 width * (num_bathrooms + num_kitchens) * 0.42 +
                 np.sqrt(total_floor_area_m2) * 1.4) * np.random.uniform(0.92, 1.08)
            ), 2)

            # Roof slab area (including eaves overhang / balconies: 6% to 10% projection)
            slab_area_m2 = round(float((footprint_area * np.random.uniform(1.05, 1.10)) * num_floors), 2)

            # Openings schedules
            num_doors = int(1 + num_bedrooms + num_bathrooms + num_kitchens + np.random.choice([0, 1]))
            num_windows = int(max(2, num_bedrooms * np.random.choice([1, 2]) + num_living_rooms * 2 + num_kitchens + num_bathrooms))

            avg_door_area = float(np.random.uniform(1.85, 2.10))
            total_door_area_m2 = round(float(num_doors * avg_door_area), 2)

            avg_window_area = float(np.random.uniform(1.35, 1.80))
            total_window_area_m2 = round(float(num_windows * avg_window_area), 2)

            # Structural variations (breaks collinearity realistically)
            # Grid columns count
            ideal_cols = math.ceil(total_floor_area_m2 / np.random.uniform(6.8, 7.6))
            num_columns = int(max(8, ideal_cols))

            # Soil foundation depth (1.3m to 1.7m in Mumbai suburban soil)
            foundation_depth_m = round(float(np.random.uniform(1.35, 1.65)), 2)
            plinth_height_m = round(float(np.random.uniform(0.55, 0.75)), 2)

            # Reinforcement steel intensity (95 to 115 kg/m3 of RCC)
            steel_intensity_kg_per_m3 = round(float(np.random.uniform(98.0, 112.0)), 1)

            feature_dict = {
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
                "num_columns": num_columns,
                "foundation_depth_m": foundation_depth_m,
                "plinth_height_m": plinth_height_m,
                "steel_intensity_kg_per_m3": steel_intensity_kg_per_m3,
                "total_door_area_m2": total_door_area_m2,
                "total_window_area_m2": total_window_area_m2,
            }

            # Calculate BOQ and cost from CWICR Mumbai rates
            boq = calculate_grey_structure_boq(feature_dict)
            base_direct_cost = boq["total_base_direct_cost"]

            # Minor site execution tolerance (+/- 1.5%)
            site_tolerance = float(np.random.uniform(0.985, 1.015))
            total_cost_inr = round(base_direct_cost * site_tolerance, 2)

            feature_dict["total_cost_inr"] = total_cost_inr
            feature_dict["material_cost_inr"] = round(boq["base_material_cost"] * site_tolerance, 2)
            feature_dict["labor_cost_inr"] = round(boq["base_labor_cost"] * site_tolerance, 2)
            feature_dict["machine_cost_inr"] = round(boq["base_machine_cost"] * site_tolerance, 2)
            rows.append(feature_dict)

    df_out = pd.DataFrame(rows)
    return df_out

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    df_data = generate_dataset(n_samples_per_template=100)
    out_file = Path("training_data.csv")
    df_data.to_csv(out_file, index=False)

    print("\n══════════════════════════════════════════════════════════════")
    print(f"[SUCCESS] Saved synthetic dataset to: {out_file.resolve()}")
    print(f"Total Rows:     {len(df_data):,}")
    print(f"Total Columns:  {len(df_data.columns)}")
    print(f"Min Base Cost:  INR {df_data['total_cost_inr'].min():,.2f}")
    print(f"Mean Base Cost: INR {df_data['total_cost_inr'].mean():,.2f}")
    print(f"Max Base Cost:  INR {df_data['total_cost_inr'].max():,.2f}")
    print("══════════════════════════════════════════════════════════════\n")
    print("Feature Columns:")
    print(FEATURE_COLUMNS)
