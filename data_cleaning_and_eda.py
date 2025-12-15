import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

# 1) Load dataset
df = pd.read_csv("tourism_data.csv")

# 2) Clean whitespace
df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

# 3) Rename columns (adjust automatically)
cols_map = {}
for c in df.columns:
    cl = c.lower()
    if "arrival" in cl: cols_map[c] = "Arrival Date"
    if "depart" in cl: cols_map[c] = "Departure Date"
    if "spend" in cl: cols_map[c] = "Spending (USD)"
    if "purpose" in cl: cols_map[c] = "Purpose of Visit"
    if "gender" in cl: cols_map[c] = "Gender"
    if "age" in cl: cols_map[c] = "Age"
    if "country" in cl: cols_map[c] = "Country"
    if "name" in cl: cols_map[c] = "Tourist Name"
    if "feedback" in cl: cols_map[c] = "Feedback"

if cols_map:
    df = df.rename(columns=cols_map)

# 4) Convert dates
for col in ["Arrival Date", "Departure Date"]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce')

# 5) Convert Age to numeric
if "Age" in df.columns:
    df["Age"] = pd.to_numeric(df["Age"], errors='coerce')

# 6) Convert Spending text → numeric
def parse_spending(x):
    if pd.isna(x):
        return np.nan
    s = str(x).lower()
    s = s.split(",")[0].strip()
    s = s.replace("one thousand", "1000")
    s = s.replace("thousand", "000")
    s_clean = re.sub(r"[^\d\.]", "", s)
    try:
        return float(s_clean)
    except:
        return np.nan

if "Spending (USD)" in df.columns:
    df["Spending (USD)"] = df["Spending (USD)"].apply(parse_spending)
    df["Spending (USD)"] = df["Spending (USD)"].fillna(df["Spending (USD)"].median())

# 7) Clean categorical text
for c in ["Gender", "Purpose of Visit", "Country", "Feedback"]:
    if c in df.columns:
        df[c] = df[c].astype(str).str.title().str.strip()

# Fix gender inconsistencies
if "Gender" in df.columns:
    df["Gender"] = df["Gender"].replace({
        "M": "Male", "Male.": "Male", "F": "Female", "Female.": "Female"
    })

# 8) Handle missing values
for col in df.columns:
    if df[col].dtype in [np.float64, np.int64]:
        df[col] = df[col].fillna(df[col].median())
    else:
        try:
            df[col] = df[col].fillna(df[col].mode()[0])
        except:
            df[col] = df[col].fillna("Unknown")

# 9) Create new column: Trip Duration
if ("Arrival Date" in df.columns) and ("Departure Date" in df.columns):
    df["Trip Duration"] = (df["Departure Date"] - df["Arrival Date"]).dt.days
    df["Trip Duration"] = df["Trip Duration"].apply(lambda x: np.nan if pd.isna(x) or x < 0 else x)
    df["Trip Duration"] = df["Trip Duration"].fillna(df["Trip Duration"].median())

# 10) Save cleaned file
df.to_csv("tourism_data_cleaned.csv", index=False)

# ----------------- EDA -----------------

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Boxplot
plot_cols = [c for c in ["Age", "Spending (USD)", "Trip Duration"] if c in df.columns]
if plot_cols:
    plt.figure(figsize=(8,6))
    df[plot_cols].boxplot()
    plt.title("Boxplot of Numeric Features")
    plt.savefig("boxplot.png")
    plt.close()

# Scatter (first two numeric columns)
if len(num_cols) >= 2:
    x = num_cols[0]
    y = num_cols[1]
    plt.figure(figsize=(8,6))
    plt.scatter(df[x], df[y])
    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(f"Scatter: {x} vs {y}")
    plt.savefig("scatter.png")
    plt.close()

# Heatmap
if len(num_cols) >= 2:
    corr = df[num_cols].corr()
    plt.figure(figsize=(8,6))
    plt.imshow(corr, interpolation='nearest')
    plt.colorbar()
    plt.xticks(range(len(num_cols)), num_cols, rotation=45)
    plt.yticks(range(len(num_cols)), num_cols)
    plt.title("Correlation Heatmap")
    plt.savefig("heatmap.png")
    plt.close()

print("Done.")
