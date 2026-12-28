
# %% مرحل 1:معرفی دیتا ست و بررسی اولیه داده ها
import pandas as pd

# خواندن دیتاست
df = pd.read_csv("Metro_Interstate_Traffic_Volume.csv.gz")

# بررسی ابعاد دیتاست
print("Dataset Shape:")
print(df.shape)

# نمایش نام ستون‌ها
print("\nColumn Names:")
print(df.columns.tolist())

# نمایش پنج ردیف اول
print("\nFirst 5 Rows:")
print(df.head())

# بررسی اطلاعات کلی دیتاست
print("\nDataset Information:")
df.info()

# بررسی مقادیر گمشده
print("\nMissing Values:")
print(df.isnull().sum())

# بررسی ردیف‌های تکراری
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# خلاصه آماری داده‌ها
print("\nStatistical Summary:")
print(df.describe())

# %% مرحله 2:پاک سازی و آماده سازی داده ها

import pandas as pd
import numpy as np


# ۱. بارگذاری مجدد دیتاست و اصلاح نحوه خواندن مقادیر ستون تعطیلات

df = pd.read_csv(
    "Metro_Interstate_Traffic_Volume.csv.gz",
    keep_default_na=False
)

print("Initial Dataset Shape:", df.shape)

print("\nHoliday Values:")
print(df["holiday"].value_counts(dropna=False))


# ۲. حذف ردیف‌های تکراری

before = len(df)

df = df.drop_duplicates()

after = len(df)

print("\nDuplicate Removal:")
print("Rows Before:", before)
print("Rows After:", after)
print("Removed Rows:", before - after)


# ۳. تبدیل ستون تاریخ به فرمت استاندارد و حذف تاریخ‌های نامعتبر

before = len(df)

df["date_time"] = pd.to_datetime(
    df["date_time"],
    errors="coerce"
)

invalid_dates = df["date_time"].isna().sum()

df = df.dropna(subset=["date_time"])

after = len(df)

print("\nDate Conversion:")
print("Invalid Dates:", invalid_dates)
print("Rows Before:", before)
print("Rows After:", after)


# ۴. مرتب‌سازی زمانی و استخراج ویژگی‌های جدید

df = df.sort_values("date_time")

df["hour"] = df["date_time"].dt.hour
df["day_of_week"] = df["date_time"].dt.day_of_week
df["month"] = df["date_time"].dt.month


# ۵. شناسایی و اصلاح مقادیر غیرعادی دما و بارش

before = len(df)

print("\nZero Temperature Values:")
print((df["temp"] == 0).sum())

print("\nMaximum Rainfall:")
print(df["rain_1h"].max())

print("\nExtreme Rainfall Values:")
print((df["rain_1h"] > 1000).sum())

df.loc[df["temp"] == 0, "temp"] = np.nan
df.loc[df["rain_1h"] > 1000, "rain_1h"] = np.nan

print("\nMissing Values After Correction:")
print(df[["temp", "rain_1h"]].isnull().sum())


# ۶. جایگزینی مقادیر نامعتبر با میانه و تبدیل دما به سانتی‌گراد

df["temp"] = df["temp"].fillna(df["temp"].median())
df["rain_1h"] = df["rain_1h"].fillna(df["rain_1h"].median())

df["temp_c"] = df["temp"] - 273.15

after = len(df)

print("\nRows Before:", before)
print("Rows After:", after)


# ۷. بررسی نهایی کیفیت دیتاست پاک‌سازی‌شده

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nFinal Dataset Information:")
df.info()

print("\nFinal Dataset Preview:")
print(df.head())
# %% مرحله 3:تحلیل اکتشافی داده ها و رسم نمودار ها 

import matplotlib.pyplot as plt


# ۱. محاسبه میانگین حجم ترافیک در ساعت‌های مختلف

hourly_traffic = df.groupby("hour")["traffic_volume"].mean()

print("Average Traffic by Hour:")
print(hourly_traffic)


# ۲. محاسبه میانگین حجم ترافیک در روزهای مختلف هفته

daily_traffic = df.groupby("day_of_week")["traffic_volume"].mean()

print("\nAverage Traffic by Day:")
print(daily_traffic)


# ۳. محاسبه میانگین حجم ترافیک در ماه‌های مختلف

monthly_traffic = df.groupby("month")["traffic_volume"].mean()

print("\nAverage Traffic by Month:")
print(monthly_traffic)


# ۴. محاسبه میانگین حجم ترافیک در شرایط آب‌وهوایی مختلف

weather_traffic = df.groupby("weather_main")["traffic_volume"].mean().sort_values(ascending=False)

print("\nAverage Traffic by Weather:")
print(weather_traffic)


# ۵. رسم نمودارهای تحلیل ترافیک

fig, axes = plt.subplots(2, 2, figsize=(15, 10))


# نمودار اول: میانگین ترافیک در ساعت‌های مختلف

axes[0, 0].plot(hourly_traffic.index, hourly_traffic.values, marker="o")
axes[0, 0].set_title("Average Traffic by Hour")
axes[0, 0].set_xlabel("Hour")
axes[0, 0].set_ylabel("Average Traffic Volume")
axes[0, 0].set_xticks(range(24))
axes[0, 0].grid(True)


# نمودار دوم: میانگین ترافیک در روزهای هفته

day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

axes[0, 1].bar(day_names, daily_traffic.reindex(range(7)).values)
axes[0, 1].set_title("Average Traffic by Day of Week")
axes[0, 1].set_xlabel("Day of Week")
axes[0, 1].set_ylabel("Average Traffic Volume")
axes[0, 1].tick_params(axis="x", rotation=30)


# نمودار سوم: میانگین ترافیک در ماه‌های سال

axes[1, 0].plot(monthly_traffic.index, monthly_traffic.values, marker="o")
axes[1, 0].set_title("Average Traffic by Month")
axes[1, 0].set_xlabel("Month")
axes[1, 0].set_ylabel("Average Traffic Volume")
axes[1, 0].set_xticks(range(1, 13))
axes[1, 0].grid(True)


# نمودار چهارم: میانگین ترافیک در شرایط آب‌وهوایی مختلف

axes[1, 1].bar(weather_traffic.index, weather_traffic.values)
axes[1, 1].set_title("Average Traffic by Weather")
axes[1, 1].set_xlabel("Weather Condition")
axes[1, 1].set_ylabel("Average Traffic Volume")
axes[1, 1].tick_params(axis="x", rotation=45)


# ۶. تنظیم چیدمان و نمایش نمودارها

fig.suptitle("Exploratory Data Analysis of Traffic Volume", fontsize=16)
plt.tight_layout()
plt.show()

# %% مرحله 4:پیش‌ بینی حجم ترافیک با یادگیری ماشین

# ۱. وارد کردن کتابخانه‌ها و ابزارهای موردنیاز
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ۲. مرتب‌سازی داده‌ها بر اساس زمان
df = df.sort_values("date_time").reset_index(drop=True)


# ۳. انتخاب ویژگی‌های ورودی و متغیر هدف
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


# ۴. تبدیل اطلاعات آب‌وهوا به داده‌های عددی
X = pd.get_dummies(X, columns=["weather_main"], dtype=int)


# ۵. تقسیم داده‌ها به مجموعه آموزشی و آزمایشی
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


# ۶. ساخت و آموزش مدل جنگل تصادفی
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# ۷. پیش‌بینی حجم ترافیک
predictions = model.predict(X_test)


# ۸. ارزیابی عملکرد مدل
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("Model Evaluation:")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))


# ۹. مقایسه مقادیر واقعی و پیش‌بینی‌شده
comparison = pd.DataFrame({
    "Actual Traffic": y_test.iloc[:10].values,
    "Predicted Traffic": np.round(predictions[:10])
})

print("\nActual vs Predicted:")
print(comparison)


# ۱۰. رسم نمودار مقادیر واقعی و پیش‌بینی‌شده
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

# %%
