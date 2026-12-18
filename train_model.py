"""Retrain the heart disease KNN model and export clean artifacts.

Uses the 918-row Heart Failure Prediction dataset (heart.csv) without
double-scaling, integer truncation, or the unrecoverable Cholesterol_bin
feature. Exports:
  - KNN_heart_model.pkl
  - heart_scaler.pkl
  - Heart_columns.pkl
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "heart.csv"

EXPECTED_RAW_COLUMNS = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
    "HeartDisease",
]

FEATURE_COLUMNS = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "MaxHR",
    "Oldpeak",
    "Sex_M",
    "ChestPainType_ATA",
    "ChestPainType_NAP",
    "ChestPainType_TA",
    "RestingECG_Normal",
    "RestingECG_ST",
    "ExerciseAngina_Y",
    "ST_Slope_Flat",
    "ST_Slope_Up",
]


def load_and_encode(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(csv_path)
    missing = [c for c in EXPECTED_RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns in {csv_path.name}: {missing}")

    X_raw = df.drop(columns=["HeartDisease"]).copy()
    y = df["HeartDisease"].astype(int).copy()

    # Encode categorical columns with fixed reference categories so column names
    # and baselines are deterministic regardless of row ordering.
    X_encoded = pd.get_dummies(
        X_raw,
        columns=["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"],
        drop_first=True,
        dtype=float,
    )

    for col in FEATURE_COLUMNS:
        if col not in X_encoded.columns:
            X_encoded[col] = 0.0

    X = X_encoded[FEATURE_COLUMNS].astype(float)
    return X, y


def main() -> None:
    X, y = load_and_encode(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Replace physiologically impossible zero values using training-fold medians only.
    for col in ["RestingBP", "Cholesterol"]:
        train_nonzero = X_train.loc[X_train[col] > 0, col]
        median_val = float(train_nonzero.median())
        X_train = X_train.copy()
        X_test = X_test.copy()
        X_train.loc[X_train[col] == 0, col] = median_val
        X_test.loc[X_test[col] == 0, col] = median_val

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipeline = make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)
    )
    cv_scores = cross_val_score(cv_pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"5-fold CV accuracy (train): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification report (test set):")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Heart Disease"]))

    print("Scaler feature means/stds (raw clinical scale):")
    for name, mean, scale in zip(FEATURE_COLUMNS, scaler.mean_, scaler.scale_):
        print(f"  {name:20s} mean={mean:8.3f}  std={scale:8.3f}")

    # Persist artifacts alongside this script.
    joblib.dump(model, BASE_DIR / "KNN_heart_model.pkl")
    joblib.dump(scaler, BASE_DIR / "heart_scaler.pkl")
    joblib.dump(FEATURE_COLUMNS, BASE_DIR / "Heart_columns.pkl")
    print(f"\nSaved artifacts to {BASE_DIR}")
    print(f"Note: zero RestingBP/Cholesterol values imputed from training medians.")
    print(f"Verify feature bounds: Oldpeak [{X['Oldpeak'].min()}, {X['Oldpeak'].max()}], "
          f"Cholesterol [{X.loc[X['Cholesterol']>0, 'Cholesterol'].min()}, {X['Cholesterol'].max()}], "
          f"Age [{X['Age'].min()}, {X['Age'].max()}], "
          f"RestingBP [{X.loc[X['RestingBP']>0, 'RestingBP'].min()}, {X['RestingBP'].max()}], "
          f"MaxHR [{X['MaxHR'].min()}, {X['MaxHR'].max()}]")


if __name__ == "__main__":
    main()
