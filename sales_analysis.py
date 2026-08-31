"""
sales_analysis.py
End-to-end sales analysis: cleaning, EDA, trend analysis,
segmentation, and a simple linear forecast.

Run: python3 sales_analysis.py
Outputs: charts/*.png  +  printed insights in the console
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
PALETTE = "viridis"

# ---------------------------------------------------------
# 1. LOAD & CLEAN
# ---------------------------------------------------------
df = pd.read_csv("sales_data.csv", parse_dates=["date"])

# Basic cleaning checks
df = df.drop_duplicates()
df = df.dropna()
df = df[df["revenue"] > 0]

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["month_name"] = df["date"].dt.strftime("%b")
df["year_month"] = df["date"].dt.to_period("M").astype(str)
df["day_of_week"] = df["date"].dt.day_name()
df["quarter"] = df["date"].dt.to_period("Q").astype(str)

print("=" * 60)
print("DATA OVERVIEW")
print("=" * 60)
print(f"Rows: {len(df):,} | Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Total Revenue: ${df['revenue'].sum():,.2f}")
print(f"Total Units Sold: {df['quantity'].sum():,}")
print(f"Average Order Value: ${df['revenue'].mean():.2f}")
print(f"Unique Products: {df['product'].nunique()} | Categories: {df['category'].nunique()}")

# ---------------------------------------------------------
# 2. REVENUE OVER TIME (+ growth)
# ---------------------------------------------------------
monthly = df.groupby("year_month")["revenue"].sum().reset_index()
monthly["growth_pct"] = monthly["revenue"].pct_change() * 100

y2024 = df[df["year"] == 2024]["revenue"].sum()
y2025 = df[df["year"] == 2025]["revenue"].sum()
yoy_growth = (y2025 - y2024) / y2024 * 100

print("\n" + "=" * 60)
print("YEAR-OVER-YEAR GROWTH")
print("=" * 60)
print(f"2024 Revenue: ${y2024:,.2f}")
print(f"2025 Revenue: ${y2025:,.2f}")
print(f"YoY Growth: {yoy_growth:+.1f}%")

plt.figure(figsize=(11, 5))
plt.plot(monthly["year_month"], monthly["revenue"], marker="o", color="#3b6e8f", linewidth=2)
plt.xticks(rotation=45, ha="right")
plt.title("Monthly Revenue Trend (2024–2025)", fontsize=14, fontweight="bold")
plt.ylabel("Revenue ($)")
plt.xlabel("Month")
plt.tight_layout()
plt.savefig("charts/01_monthly_revenue_trend.png")
plt.close()

# ---------------------------------------------------------
# 3. TOP PRODUCTS
# ---------------------------------------------------------
top_products = df.groupby("product")["revenue"].sum().sort_values(ascending=False).head(10)

print("\n" + "=" * 60)
print("TOP 10 PRODUCTS BY REVENUE")
print("=" * 60)
print(top_products.round(2))

plt.figure(figsize=(10, 6))
sns.barplot(x=top_products.values, y=top_products.index, palette=PALETTE)
plt.title("Top 10 Products by Revenue", fontsize=14, fontweight="bold")
plt.xlabel("Revenue ($)")
plt.ylabel("")
plt.tight_layout()
plt.savefig("charts/02_top_products.png")
plt.close()

# ---------------------------------------------------------
# 4. REGIONAL BREAKDOWN
# ---------------------------------------------------------
region_rev = df.groupby("region")["revenue"].sum().sort_values(ascending=False)

print("\n" + "=" * 60)
print("REVENUE BY REGION")
print("=" * 60)
print(region_rev.round(2))

plt.figure(figsize=(8, 6))
colors = sns.color_palette(PALETTE, len(region_rev))
plt.pie(region_rev.values, labels=region_rev.index, autopct="%1.1f%%",
        colors=colors, startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 1.5})
plt.title("Revenue Share by Region", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/03_revenue_by_region.png")
plt.close()

# ---------------------------------------------------------
# 5. CATEGORY x MONTH HEATMAP
# ---------------------------------------------------------
pivot = df.pivot_table(index="category", columns="month", values="revenue", aggfunc="sum", fill_value=0)
month_labels = [pd.Timestamp(2024, m, 1).strftime("%b") for m in pivot.columns]

plt.figure(figsize=(12, 5))
sns.heatmap(pivot, cmap="YlGnBu", annot=False, xticklabels=month_labels,
            cbar_kws={"label": "Revenue ($)"})
plt.title("Category Revenue Heatmap by Month", fontsize=14, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Category")
plt.tight_layout()
plt.savefig("charts/04_category_month_heatmap.png")
plt.close()

# ---------------------------------------------------------
# 6. CUSTOMER SEGMENT ANALYSIS
# ---------------------------------------------------------
segment_stats = df.groupby("customer_segment").agg(
    total_revenue=("revenue", "sum"),
    orders=("order_id", "count"),
    avg_order_value=("revenue", "mean"),
).round(2).sort_values("total_revenue", ascending=False)

print("\n" + "=" * 60)
print("CUSTOMER SEGMENT ANALYSIS")
print("=" * 60)
print(segment_stats)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.barplot(x=segment_stats.index, y=segment_stats["total_revenue"], palette=PALETTE, ax=axes[0])
axes[0].set_title("Total Revenue by Customer Segment", fontweight="bold")
axes[0].set_ylabel("Revenue ($)")
axes[0].set_xlabel("")

sns.barplot(x=segment_stats.index, y=segment_stats["avg_order_value"], palette=PALETTE, ax=axes[1])
axes[1].set_title("Average Order Value by Segment", fontweight="bold")
axes[1].set_ylabel("Avg Order Value ($)")
axes[1].set_xlabel("")
plt.tight_layout()
plt.savefig("charts/05_customer_segments.png")
plt.close()

# ---------------------------------------------------------
# 7. DAY-OF-WEEK PATTERN
# ---------------------------------------------------------
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow_rev = df.groupby("day_of_week")["revenue"].sum().reindex(dow_order)

plt.figure(figsize=(9, 5))
sns.barplot(x=dow_rev.index, y=dow_rev.values, palette=PALETTE)
plt.title("Revenue by Day of Week", fontsize=14, fontweight="bold")
plt.ylabel("Revenue ($)")
plt.xlabel("")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("charts/06_day_of_week.png")
plt.close()

# ---------------------------------------------------------
# 8. SIMPLE FORECAST (linear trend, next 3 months)
# ---------------------------------------------------------
monthly_idx = monthly.reset_index(drop=True).copy()
monthly_idx["t"] = np.arange(len(monthly_idx))

model = LinearRegression()
model.fit(monthly_idx[["t"]], monthly_idx["revenue"])

future_t = np.arange(len(monthly_idx), len(monthly_idx) + 3).reshape(-1, 1)
forecast = model.predict(future_t)

future_labels = pd.period_range(
    pd.Period(monthly_idx["year_month"].iloc[-1]) + 1, periods=3, freq="M"
).astype(str)

print("\n" + "=" * 60)
print("3-MONTH REVENUE FORECAST (Linear Trend)")
print("=" * 60)
for label, val in zip(future_labels, forecast):
    print(f"{label}: ${val:,.2f}")

plt.figure(figsize=(11, 5))
plt.plot(monthly_idx["year_month"], monthly_idx["revenue"], marker="o", label="Actual", color="#3b6e8f")
plt.plot(future_labels, forecast, marker="o", linestyle="--", label="Forecast", color="#d9822b")
plt.xticks(rotation=45, ha="right")
plt.title("Revenue Forecast — Next 3 Months", fontsize=14, fontweight="bold")
plt.ylabel("Revenue ($)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/07_forecast.png")
plt.close()

print("\nAll charts saved to the 'charts/' folder.")
print("Analysis complete.")
