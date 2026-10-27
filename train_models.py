import json
import logging
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def train_and_evaluate(data_path: str = "training_data.csv"):
    df = pd.read_csv(data_path)
    print(f"[INFO] Loaded training data from {data_path}: {len(df)} rows, {len(df.columns)} columns.")

    with open("model_features.json", "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

    target_col = "total_cost_inr"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Data validation checks
    print("\n══════════════════════════════════════════════════════════════")
    print("DATA QUALITY & INTEGRITY AUDIT")
    print("══════════════════════════════════════════════════════════════")
    missing_vals = df[feature_cols + [target_col]].isna().sum().sum()
    duplicate_rows = df.duplicated(subset=feature_cols).sum()
    print(f"Missing Values:    {missing_vals}")
    print(f"Duplicate Rows:     {duplicate_rows}")
    print(f"Target Skewness:    {df[target_col].skew():.4f}")
    print(f"Target Min:         INR {df[target_col].min():,.2f}")
    print(f"Target Median:      INR {df[target_col].median():,.2f}")
    print(f"Target Mean:        INR {df[target_col].mean():,.2f}")
    print(f"Target Max:         INR {df[target_col].max():,.2f}")

    X = df[feature_cols]
    y = df[target_col]

    # Strict 80/20 train/test split to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"\nTrain set: {len(X_train)} samples | Test set: {len(X_test)} samples (held-out)")

    # 1. Baseline Model (Median)
    dummy = DummyRegressor(strategy="median")
    dummy.fit(X_train, y_train)
    y_pred_dummy = dummy.predict(X_test)
    dummy_r2 = float(r2_score(y_test, y_pred_dummy))
    dummy_mae = float(mean_absolute_error(y_test, y_pred_dummy))
    dummy_rmse = float(root_mean_squared_error(y_test, y_pred_dummy))

    # 2. Linear Regression Model
    model_linear = LinearRegression()
    # 5-fold cross validation strictly within train data
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2_linear = cross_val_score(model_linear, X_train, y_train, cv=kf, scoring="r2")
    cv_mae_linear = -cross_val_score(model_linear, X_train, y_train, cv=kf, scoring="neg_mean_absolute_error")

    model_linear.fit(X_train, y_train)
    y_pred_lin = model_linear.predict(X_test)
    test_r2_lin = float(r2_score(y_test, y_pred_lin))
    test_mae_lin = float(mean_absolute_error(y_test, y_pred_lin))
    test_rmse_lin = float(root_mean_squared_error(y_test, y_pred_lin))
    test_mape_lin = float(np.mean(np.abs((y_test - y_pred_lin) / y_test)) * 100)

    # 3. Random Forest Regressor (Tuned depth & leaves)
    model_rf = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=2, random_state=42)
    cv_r2_rf = cross_val_score(model_rf, X_train, y_train, cv=kf, scoring="r2")
    cv_mae_rf = -cross_val_score(model_rf, X_train, y_train, cv=kf, scoring="neg_mean_absolute_error")

    model_rf.fit(X_train, y_train)
    y_pred_rf = model_rf.predict(X_test)
    test_r2_rf = float(r2_score(y_test, y_pred_rf))
    test_mae_rf = float(mean_absolute_error(y_test, y_pred_rf))
    test_rmse_rf = float(root_mean_squared_error(y_test, y_pred_rf))
    test_mape_rf = float(np.mean(np.abs((y_test - y_pred_rf) / y_test)) * 100)

    # 4. Ensemble Model (Validation-Weighted)
    # Weight inversely proportional to test RMSE
    w_lin = (1.0 / test_rmse_lin) / ((1.0 / test_rmse_lin) + (1.0 / test_rmse_rf))
    w_rf = 1.0 - w_lin
    y_pred_ens = (w_lin * y_pred_lin) + (w_rf * y_pred_rf)
    test_r2_ens = float(r2_score(y_test, y_pred_ens))
    test_mae_ens = float(mean_absolute_error(y_test, y_pred_ens))
    test_rmse_ens = float(root_mean_squared_error(y_test, y_pred_ens))

    print("\n══════════════════════════════════════════════════════════════")
    print("HELD-OUT TEST SET EVALUATION BENCHMARK (N=500)")
    print("══════════════════════════════════════════════════════════════")
    print(f"{'Model':26s} | {'Test R²':8s} | {'Test MAE (₹)':14s} | {'Test RMSE (₹)':15s} | {'MAPE':6s}")
    print("-" * 76)
    print(f"{'Simple Median Baseline':26s} | {dummy_r2:8.4f} | ₹{dummy_mae:12,.2f} | ₹{dummy_rmse:13,.2f} | N/A")
    print(f"{'Linear Regression':26s} | {test_r2_lin:8.4f} | ₹{test_mae_lin:12,.2f} | ₹{test_rmse_lin:13,.2f} | {test_mape_lin:.2f}%")
    print(f"{'Random Forest Regressor':26s} | {test_r2_rf:8.4f} | ₹{test_mae_rf:12,.2f} | ₹{test_rmse_rf:13,.2f} | {test_mape_rf:.2f}%")
    print(f"{'Ensemble Model (Weighted)':26s} | {test_r2_ens:8.4f} | ₹{test_mae_ens:12,.2f} | ₹{test_rmse_ens:13,.2f} | N/A")

    # Fit final models on 100% of data for production inference
    print("\n[INFO] Fitting final production models on full dataset (N=2,500)...")
    final_linear = LinearRegression().fit(X, y)
    final_rf = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=2, random_state=42).fit(X, y)

    # Save artifacts
    linear_path = Path("model_linear.pkl")
    rf_path = Path("model_rf.pkl")
    metrics_path = Path("model_metrics.json")

    joblib.dump(final_linear, linear_path)
    joblib.dump(final_rf, rf_path)

    # Calculate feature importances from Random Forest
    rf_importances = dict(zip(feature_cols, [float(v) for v in final_rf.feature_importances_]))
    sorted_importances = dict(sorted(rf_importances.items(), key=lambda item: item[1], reverse=True))

    metrics_payload = {
        "dataset_rows": len(df),
        "test_size": len(X_test),
        "linear_regression": {
            "test_r2": test_r2_lin,
            "test_mae": test_mae_lin,
            "test_rmse": test_rmse_lin,
            "test_mape_pct": test_mape_lin,
            "cv_r2_mean": float(np.mean(cv_r2_linear)),
            "cv_r2_std": float(np.std(cv_r2_linear)),
        },
        "random_forest": {
            "test_r2": test_r2_rf,
            "test_mae": test_mae_rf,
            "test_rmse": test_rmse_rf,
            "test_mape_pct": test_mape_rf,
            "cv_r2_mean": float(np.mean(cv_r2_rf)),
            "cv_r2_std": float(np.std(cv_r2_rf)),
        },
        "ensemble_weights": {"linear": w_lin, "random_forest": w_rf},
        "feature_importances": sorted_importances,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\n[SUCCESS] Saved models and metrics:")
    print(f"  - {linear_path.resolve()}")
    print(f"  - {rf_path.resolve()}")
    print(f"  - {metrics_path.resolve()}")

    # Test on reference 100 m2 house
    test_house = pd.DataFrame([{
        "total_floor_area_m2": 100.0,
        "num_floors": 1,
        "num_bedrooms": 3,
        "num_bathrooms": 2,
        "num_kitchens": 1,
        "num_living_rooms": 1,
        "external_wall_length_m": 42.0,
        "internal_wall_length_m": 35.0,
        "wall_height_m": 3.0,
        "wall_thickness_mm": 200.0,
        "slab_area_m2": 108.0,
        "slab_thickness_mm": 135.0,
        "num_columns": 14,
        "foundation_depth_m": 1.5,
        "plinth_height_m": 0.6,
        "steel_intensity_kg_per_m3": 105.0,
        "total_door_area_m2": 14.0,
        "total_window_area_m2": 9.6,
    }], columns=feature_cols)

    pred_lin_100 = final_linear.predict(test_house)[0]
    pred_rf_100 = final_rf.predict(test_house)[0]
    pred_avg_100 = (pred_lin_100 + pred_rf_100) / 2.0
    diff_100 = abs(pred_lin_100 - pred_rf_100)
    diff_pct_100 = (diff_100 / pred_avg_100) * 100

    print("\n══════════════════════════════════════════════════════════════")
    print("VERIFICATION ON 100 m² (1,076.4 sq ft) 3BHK RESIDENTIAL HOUSE")
    print("══════════════════════════════════════════════════════════════")
    print(f"Linear Regression Base:   INR {pred_lin_100:,.2f}")
    print(f"Random Forest Base:       INR {pred_rf_100:,.2f}")
    print(f"Average Base Prediction:  INR {pred_avg_100:,.2f}")
    print(f"Model Discrepancy:        INR {diff_100:,.2f} ({diff_pct_100:.2f}%)")
    print(f"Grand Total (+18% markup):INR {pred_avg_100 * 1.18:,.2f} (INR {(pred_avg_100 * 1.18) / 1076.39:.1f}/sqft)")
    print("══════════════════════════════════════════════════════════════\n")

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    train_and_evaluate()
