import os
import sys
from pathlib import Path
import pandas as pd

DATASET_FILENAME = "HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet"

CANDIDATE_PATHS = [
    Path("./data") / DATASET_FILENAME,
    Path("./") / DATASET_FILENAME,
    Path("./data/HI") / DATASET_FILENAME,
    Path("./HI") / DATASET_FILENAME,
]

def get_dataset_path() -> Path:
    # 1. Check local paths first
    for p in CANDIDATE_PATHS:
        if p.exists():
            print(f"[OK] Using local dataset: {p}")
            return p

    # 2. Try to download
    print("[INFO] Dataset not found locally. Attempting download from Hugging Face...")
    try:
        from huggingface_hub import hf_hub_download
        os.makedirs("./data", exist_ok=True)
        downloaded = hf_hub_download(
            repo_id="DataDrivenConstruction/cwicr-construction-rates",
            filename="HI/HI_MUMBAI_workitems_costs_resources_DDC_CWICR.parquet",
            repo_type="dataset",
            local_dir="./data",
        )
        print(f"[OK] Downloaded dataset to: {downloaded}")
        return Path(downloaded)
    except Exception as e:
        raise RuntimeError(
            "Dataset could not be found locally and download failed. "
            "Please manually download the file from "
            "https://huggingface.co/datasets/DataDrivenConstruction/cwicr-construction-rates/tree/main/HI "
            f"and place it in ./data/. Original error: {e}"
        )

def load_dataset() -> pd.DataFrame:
    dataset_path = get_dataset_path()
    df = pd.read_parquet(dataset_path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Handle column aliases for CWICR parquet variations
    if "total_material_cost_per_position" in df.columns and "total_material_cost" not in df.columns:
        df["total_material_cost"] = df["total_material_cost_per_position"]
    elif "total_material_cost" not in df.columns:
        df["total_material_cost"] = 0.0

    if "cost_of_working_hours" in df.columns and "total_labor_cost" not in df.columns:
        df["total_labor_cost"] = df["cost_of_working_hours"]
    elif "cost_operator_sum" in df.columns and "total_labor_cost" not in df.columns:
        df["total_labor_cost"] = df["cost_operator_sum"]
    elif "total_labor_cost" not in df.columns:
        df["total_labor_cost"] = 0.0

    if ("is_scope" not in df.columns or df["is_scope"].sum() == 0) and "row_type" in df.columns:
        df["is_scope"] = df["row_type"].astype(str).str.contains("कार्यों", na=False)

    return df

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    df = load_dataset()

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist()[:15], f"... (total {len(df.columns)} columns)")
    print("\nFirst 5 work items (is_scope == True):")
    cols_to_show = [
        "rate_code", "rate_original_name", "rate_unit",
        "total_cost_per_position", "total_material_cost", "total_labor_cost"
    ]
    print(df[df["is_scope"] == True][cols_to_show].drop_duplicates(subset=["rate_code"]).head().to_string())
    print("\nUnique rate_unit values (first 10):", df["rate_unit"].dropna().unique()[:10].tolist())
    print("Work item count:", int((df["is_scope"] == True).sum()))
