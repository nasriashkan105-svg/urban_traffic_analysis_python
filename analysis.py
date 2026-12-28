# %%
# ==========================================
# Stage 1: Introduction
# ==========================================

# Project Title:
# Traffic Volume Analysis and Prediction Using Python

# Project Objective:
# Analyze historical traffic data, identify traffic patterns,
# and predict traffic volume using machine learning.


# %%
# ==========================================
# Stage 2: Data Loading and Understanding
# ==========================================

# 1. Import the Pandas library
import pandas as pd

# 2. Load the dataset
df = pd.read_csv("Metro_Interstate_Traffic_Volume.csv.gz")

# 3. Display dataset dimensions
print("Dataset Shape:")
print(df.shape)

# 4. Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# 5. Display the first five rows
print("\nFirst 5 Rows:")
print(df.head())

# 6. Display dataset information
print("\nDataset Information:")
df.info()

# 7. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 8. Count duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# 9. Display statistical summary
print("\nStatistical Summary:")
print(df.describe())


# %%
# ==========================================
# Stage 3: Data Cleaning and Preparation
# ==========================================

# 1. Import required libraries
import pandas as pd
import numpy as np

# 2. Load the dataset and preserve the "None" holiday values
df = pd.read_csv(
    "Metro_Interstate_Traffic_Volume.csv.gz",
    keep_default_na=False
)

print("Initial Dataset Shape:")
print(df.shape)

# 3. Check holiday values
print("\nHoliday Values:")
print(df["holiday"].value_counts())

# 4. Remove duplicate rows
rows_before = len(df)
df = df.drop_duplicates().copy()
rows_after = len(df)

print("\nDuplicate Removal:")
print("Rows Before:", rows_before)
print("Rows After:", rows_after)
print("Removed Rows:", rows_before - rows_after)

# 5. Convert date_time column to datetime format
df["date_time"] = pd.to_datetime(
    df["date_time"],
    errors="coerce"
)

print("\nDate Conversion:")
print("Invalid Dates:", df["date_time"].isna().sum())

rows_before = len(df)
df = df.dropna(subset=["date_time"]).copy()

print("Rows Before:", rows_before)
print("Rows After:", len(df))

# 6. Convert numerical columns to numeric format
numeric_columns = [
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "traffic_volume"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# 7. Identify invalid temperature values
df.loc[df["temp"] == 0, "temp"] = np.nan

print("\nZero Temperature Values:")
print(df["temp"].isna().sum())

# 8. Identify extreme rainfall values
print("\nMaximum Rainfall:")
print(df["rain_1h"].max())

df.loc[df["rain_1h"] > 1000, "rain_1h"] = np.nan

print("\nExtreme Rainfall Values:")
print(df["rain_1h"].isna().sum())

# 9. Check missing values before correction
print("\nMissing Values Before Correction:")
print(df.isnull().sum())

# 10. Replace missing numerical values with median values
for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

# 11. Create new time-based features
df["hour"] = df["date_time"].dt.hour
df["day_of_week"] = df["date_time"].dt.day_of_week
df["month"] = df["date_time"].dt.month

# 12. Convert temperature from Kelvin to Celsius
df["temp_c"] = df["temp"] - 273.15

# 13. Display final dataset dimensions
print("\nFinal Dataset Shape:")
print(df.shape)

# 14. Check missing values after cleaning
print("\nMissing Values After Correction:")
print(df.isnull().sum())

# 15. Check remaining duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())


# %%
# ==========================================
# Stage 4: Exploratory Data Analysis
# ==========================================

# 1. Import required libraries
import pandas as pd
import matplotlib.pyplot as plt

# 2. Analyze average traffic by hour
hourly_traffic = df.groupby("hour")["traffic_volume"].mean()

# 3. Analyze average traffic by day of the week
daily_traffic = df.groupby("day_of_week")["traffic_volume"].mean()

# 4. Analyze average traffic by month
monthly_traffic = df.groupby("month")["traffic_volume"].mean()

# 5. Analyze average traffic by weather condition
weather_traffic = df.groupby("weather_main")["traffic_volume"].mean()

# 6. Create a figure with four subplots
plt.figure(figsize=(16, 12))

# 7. Plot average traffic by hour
plt.subplot(2, 2, 1)
hourly_traffic.plot(kind="line", marker="o")
plt.title("Average Traffic by Hour")
plt.xlabel("Hour")
plt.ylabel("Average Traffic Volume")
plt.grid(True)

# 8. Plot average traffic by day of the week
plt.subplot(2, 2, 2)
daily_traffic.plot(kind="bar")
plt.title("Average Traffic by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Average Traffic Volume")
plt.grid(axis="y")

# 9. Plot average traffic by month
plt.subplot(2, 2, 3)
monthly_traffic.plot(kind="bar")
plt.title("Average Traffic by Month")
plt.xlabel("Month")
plt.ylabel("Average Traffic Volume")
plt.grid(axis="y")

# 10. Plot average traffic by weather condition
plt.subplot(2, 2, 4)
weather_traffic.plot(kind="bar")
plt.title("Average Traffic by Weather")
plt.xlabel("Weather Condition")
plt.ylabel("Average Traffic Volume")
plt.xticks(rotation=45)
plt.grid(axis="y")

# 11. Adjust layout and display charts
plt.tight_layout()
plt.show()

# 12. Display important analytical results
print("\nPeak Traffic Hour:")
print(hourly_traffic.idxmax(), hourly_traffic.max())

print("\nLowest Traffic Hour:")
print(hourly_traffic.idxmin(), hourly_traffic.min())

print("\nBusiest Day:")
print(daily_traffic.idxmax(), daily_traffic.max())

print("\nBusiest Month:")
print(monthly_traffic.idxmax(), monthly_traffic.max())

print("\nHighest Traffic Weather:")
print(weather_traffic.idxmax(), weather_traffic.max())

print("\nLowest Traffic Weather:")
print(weather_traffic.idxmin(), weather_traffic.min())


# %%
# ==========================================
# Stage 5: Traffic Volume Prediction Using Machine Learning
# ==========================================

# 1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Sort data by date and time
df = df.sort_values("date_time").reset_index(drop=True)

# 3. Select input features and target variable
features = [
    "hour",
    "day_of_week",
    "month",
    "temp_c",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main"
]

X = df[features].copy()
y = df["traffic_volume"].copy()

# 4. Convert weather information into numerical data
X = pd.get_dummies(X, columns=["weather_main"], dtype=int)

# 5. Split data into training and testing sets
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 6. Create and train the Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 7. Predict traffic volume
predictions = model.predict(X_test)

# 8. Evaluate model performance
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("Model Evaluation:")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 9. Compare actual and predicted values
comparison = pd.DataFrame({
    "Actual Traffic": y_test.iloc[:10].values,
    "Predicted Traffic": np.round(predictions[:10])
})

print("\nActual vs Predicted:")
print(comparison)

# 10. Plot actual vs predicted values
plt.figure(figsize=(10, 5))

plt.scatter(y_test, predictions, alpha=0.3)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual Traffic Volume")
plt.ylabel("Predicted Traffic Volume")
plt.title("Actual vs Predicted Traffic Volume")

plt.grid(True)
plt.tight_layout()
plt.show()