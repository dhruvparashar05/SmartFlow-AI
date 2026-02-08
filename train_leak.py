import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

data = pd.read_csv("data/leak_data.csv")
X = data[["Flow Rate (L/s)", "Pressure (bar)"]]

model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X)

joblib.dump(model, "C:/Users/Dhruv Parashar/OneDrive/Desktop/WaterProb-ai/models/leak_model.pkl")
print("Leak Detection Model Trained")