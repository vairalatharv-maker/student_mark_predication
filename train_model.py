"""Student Mark Prediction - training pipeline.

Completes the notebook workflow (studentmarkpredication.ipynb): loads
mat2.csv (semicolon-separated student performance data), one-hot encodes
categorical features, and compares regression models that predict the
final grade G3. Evaluates with MAE / RMSE / R2 and saves the best model.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "G3"


def main():
    parser = argparse.ArgumentParser(description="Train student mark model")
    parser.add_argument("--data", default="mat2.csv")
    parser.add_argument("--out", default="models/student_mark_model.joblib")
    args = parser.parse_args()

    df = pd.read_csv(args.data, sep=";")
    print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    categorical = X.select_dtypes(include="object").columns.tolist()
    numerical = [c for c in X.columns if c not in categorical]
    print(f"Categorical: {len(categorical)}  Numerical: {len(numerical)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numerical),
    ])
    candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }
    best_name, best_pipe, best_r2 = None, None, -np.inf
    for name, model in candidates.items():
        pipe = Pipeline([("preprocess", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = np.clip(pipe.predict(X_test), 0, 20)
        r2 = r2_score(y_test, pred)
        print(f"{name:18s} MAE={mean_absolute_error(y_test, pred):.3f}  "
              f"RMSE={mean_squared_error(y_test, pred) ** 0.5:.3f}  R2={r2:.4f}")
        if r2 > best_r2:
            best_name, best_pipe, best_r2 = name, pipe, r2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, out)
    print(f"Best model: {best_name} (R2={best_r2:.4f}) saved to {out}")


if __name__ == "__main__":
    main()
