import json
import logging
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def train_and_evaluate(data_path: str = "training_data.csv"):
    df = pd.read_csv(data_path)
    print(f"[INFO] Loaded training data: {len(df)} rows, {len(df.columns)} columns.")

    feature_cols = [c for c in df.columns if c != "total_cost_inr"]
    target_col = "total_cost_inr"

    X = df[feature_cols]
    y = df[target_col]

    print(f"[INFO] Feature count: {len(feature_cols)}")
    print(f"[INFO] Features: {feature_cols}")

    # Initialize models
    model_linear = LinearRegression()
    model_rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    print("\n══════════════════════════════════════════════════════════════")
    print("5-FOLD CROSS-VALIDATION EVALUATION")
    print("══════════════════════════════════════════════════════════════")

    models = {
        "Linear Regression": model_linear,
        "Random Forest Regressor": model_rf,
    }

    results = {}
    for name, model in models.items():
        r2_scores = cross_val_score(model, X, y, cv=kf, scoring="r2")
        neg_mae_scores = cross_val_score(model, X, y, cv=kf, scoring="neg_mean_absolute_error")
        mae_scores = -neg_mae_scores

        r2_mean = float(np.mean(r2_scores))
        r2_std = float(np.std(r2_scores))
        mae_mean = float(np.mean(mae_scores))
        mae_std = float(np.std(mae_scores))

        results[name] = {
            "r2_mean": r2_mean,
            "r2_std": r2_std,
            "mae_mean": mae_mean,
            "mae_std": mae_std,
        }

        print(f"\nModel: {name}")
        print(f"  R² Score:  {r2_mean:.4f} ± {r2_std:.4f}")
        print(f"  MAE (₹):   ₹{mae_mean:,.2f} ± ₹{mae_std:,.2f}")

        if r2_mean < 0.85:
            logging.warning(f"R² for {name} is {r2_mean:.4f} (< 0.85 threshold). Continuing as required.")
        else:
            print(f"  [OK] R² exceeds 0.85 threshold!")

    # Train final models on the entire dataset
    print("\n[INFO] Fitting final models on entire dataset...")
    model_linear.fit(X, y)
    model_rf.fit(X, y)

    # Save artifacts
    linear_path = Path("model_linear.pkl")
    rf_path = Path("model_rf.pkl")
    features_path = Path("model_features.json")

    joblib.dump(model_linear, linear_path)
    joblib.dump(model_rf, rf_path)

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    print("\n══════════════════════════════════════════════════════════════")
    print(f"[SUCCESS] Saved Linear Regression model: {linear_path.resolve()}")
    print(f"[SUCCESS] Saved Random Forest model:    {rf_path.resolve()}")
    print(f"[SUCCESS] Saved feature column ordering: {features_path.resolve()}")
    print("══════════════════════════════════════════════════════════════\n")

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    train_and_evaluate()
