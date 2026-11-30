from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# ----------------------------------------------------
# Paths (relative to this file, so it runs from anywhere)
# ----------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "docs"
DOCS_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------
# Custom Gaussian Smoothing Function
# ----------------------------------------------------
def gaussian_smooth(x, y, grid, sd):
    weights = np.transpose([stats.norm.pdf(grid, m, sd) for m in x])
    weights = weights / weights.sum(0)
    return (weights * y).sum(1)

# ----------------------------------------------------
# IMPORT DATA EXTRACTION
# ----------------------------------------------------
df = pd.read_csv(DATA_DIR / "Coffee_import.csv")
df["Country"] = df["Country"].str.strip()

year_cols = [c for c in df.columns if c.isdigit() and int(c) >= 1990]
df = df[["Country"] + year_cols].copy()
df[year_cols] = df[year_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

# KG - Tonnes
df[year_cols] = df[year_cols] / 1_000_000_000

# Top 10 Importing Countries
df["Total_import"] = df[year_cols].sum(axis=1)
df = df.sort_values("Total_import", ascending=False)
df_top = df.head(10)

years = np.array([int(y) for y in year_cols])
x = np.arange(len(years))
grid = x
sd = 2.0

# Defining colors for the countries
colors = [
    "#3B2F2F", "#6F4E37", "#8B6C42", "#A67B5B", "#C9A67A",
    "#D9C2A3", "#B88860", "#7F5539", "#4E342E", "#2D1E1A",
]

# ----------------------------------------------------
# PRODUCTION DATA EXTRACTION
# ----------------------------------------------------
prod = pd.read_csv(DATA_DIR / "Coffee_production.csv")
prod["Country"] = prod["Country"].str.strip()

# Ensure Numeric Order
prod[year_cols] = prod[year_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

# KG - Tonnes
prod[year_cols] = prod[year_cols] / 1_000_000_000

# Top 3 production countries
prod["Total_production"] = prod[year_cols].sum(axis=1)
prod = prod.sort_values("Total_production", ascending=False)
prod_top3 = prod.head(3)

# Mean production of top 3 producers
global_mean = prod_top3[year_cols].mean(axis=0).values.astype(float)

# Production Global Mean Smoothing
global_mean_smooth = gaussian_smooth(
    x, global_mean, grid, sd=3.5
).astype(float)

# ----------------------------------------------------
# Plot Import Data
# ----------------------------------------------------
plt.figure(figsize=(14, 7))

# enumerate gives a clean 0-9 index, so each country gets its own colour
for i, (_, row) in enumerate(df_top.iterrows()):
    y_raw = row[year_cols].values.astype(float)
    y_smooth = gaussian_smooth(x, y_raw, grid, sd).astype(float)
    c = colors[i % len(colors)]
    plt.fill_between(years, y_smooth, alpha=0.55, color=c)
    plt.plot(years, y_smooth, color=c, linewidth=3.2, label=row["Country"])

# ----------------------------------------------------
# Second CSV Extraction (Coffee Production Global Mean)
# ----------------------------------------------------
plt.plot(
    years,
    global_mean_smooth,
    color="black",
    linewidth=2,
    linestyle="--",
    label="Top 3 Global Producers (Countries)"
)

# ----------------------------------------------------
# Labels & Save Chart
# ----------------------------------------------------
plt.title("Coffee Imports by Country vs Top 3 Average Producing Countries")
plt.xlabel("Year")
plt.ylabel("Imports / Production (Million Tonnes)")
plt.legend(fontsize=7, ncol=2)
plt.tight_layout()

output_path = DOCS_DIR / "coffee_chart.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")
print(f"Chart saved to {output_path}")