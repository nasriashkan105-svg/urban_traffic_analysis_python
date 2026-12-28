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