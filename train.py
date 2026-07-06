"""Train the model and save it. Run once: python train.py"""

import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

FEATURES = ["wheelbase", "carlength", "carwidth", "curbweight", "boreratio", "horsepower"]

df = pd.read_csv("CarPrice_Assignment.csv")
x = df[FEATURES]
y = df["price"]

scaler = StandardScaler()
poly = PolynomialFeatures()
x_poly = poly.fit_transform(scaler.fit_transform(x))

model = LinearRegression().fit(x_poly, y)

joblib.dump((scaler, poly, model), "model.joblib")
print("Saved model.joblib")