import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

# Load data
data = pd.read_csv("data/water_quality.csv")

X = data.drop("Potability", axis=1)
y = data["Potability"]

# Pipeline with imputation and class balancing
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])

pipeline.fit(X, y)

joblib.dump(
    pipeline,
    "C:/Users/Dhruv Parashar/OneDrive/Desktop/WaterProb-ai/models/quality_model.pkl"
)

print("Water Quality Model Trained with class balancing")
