import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = "pakistan_used_cars_clean.csv"
MODEL_PATH = "model.joblib"
META_PATH = "model_meta.json"

MODELS = [
    "Mehran VXR",
    "Alto",
    "Cultus VXR",
    "City IVTEC",
    "Civic VTi Oriel Prosmatec",
    "Corolla GLI",
]

df = pd.read_csv(DATA_PATH)
df["Age"] = 2020 - df["Year"]

cars = df[
    df["Model"].isin(MODELS)
    & (df["Transaction Type"] == "Cash")
    & df["Year"].between(2005, 2018)
    & df["Fuel"].isin(["Petrol", "CNG"])
    & df["Price_lakh"].between(1, 40)
    & df["KMs Driven"].between(1000, 300000)
].copy()

cars["Model"] = cars["Model"].replace({"Civic VTi Oriel Prosmatec": "Civic"})
cars["KM_k"] = cars["KMs Driven"] / 1000.0
cars["CNG"] = (cars["Fuel"] == "CNG").astype(int)

X = pd.get_dummies(
    cars[["Age", "KM_k", "CNG", "Model"]],
    columns=["Model"],
    drop_first=True,
    dtype=int,
)
y = cars["Price_lakh"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print(f"Saved model -> {MODEL_PATH}")
print(f"Test MAE:  {mae:.3f} lakh")
print(f"Test RMSE: {rmse:.3f} lakh")
print(f"Test R2:   {r2:.3f}")

joblib.dump(model, MODEL_PATH)

meta = {
    "feature_columns": X.columns.tolist(),
    "available_models": sorted(cars["Model"].unique().tolist()),
    "fuel_types": ["Petrol", "CNG"],
    "year_min": 2005,
    "year_max": 2018,
    "km_min": 1000,
    "km_max": 300000,
    "age_reference_year": 2020,
    "metrics": {
        "test_mae_lakh": round(float(mae), 3),
        "test_rmse_lakh": round(float(rmse), 3),
        "test_r2": round(float(r2), 3),
    },
}
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Saved metadata -> {META_PATH}")
