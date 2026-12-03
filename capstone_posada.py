import pandas as pd
import matplotlib.pyplot as plt

# 1. LOAD AND INSPECT DATA

df = pd.read_csv("data/capstone_shipments.csv")

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nWarehouse categories:")
print(df["Warehouse"].value_counts())

print("\nCarrier categories:")
print(df["Carrier"].value_counts())

print("\nProduct categories:")
print(df["Product Category"].value_counts())

print("\nMoney examples:")
print(df[["Order Value", "Freight Cost"]].head(10))

print("\nInvalid or missing dates:")
print(pd.to_datetime(df["Ship Date"], format="mixed",
                     errors="coerce").isna().sum())

#The original dataset contains 5,000 rows and 10 columns
#There are 40 duplicate rows
#There are 19 missing shipping dates
#There are 43 invalid or missing dates combined 
#There are 126 missing warehouse names
#There are 99 missing actual delivery dates
#The carrier names have misspellings and inconsistencies and spaces
#The monetary columns have dollar signs and commas stored as text
#There are suspicious values of 0 and 9,999 units
#The column names have spaces and capital letters



# 2. CLEAN

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
df = df.drop_duplicates()

print("\nShape after removing duplicates:", df.shape)
print(df.columns)

# Convert shipping dates to datetime format
df["ship_date"] = pd.to_datetime(
    df["ship_date"], format="mixed", errors="coerce"
)

print("\nMissing or invalid shipping dates:")
print(df["ship_date"].isna().sum())

# Convert monetary columns to numeric values
df["order_value"] = df["order_value"].str.replace(
    "$", "", regex=False
).str.replace(",", "", regex=False).astype(float)

df["freight_cost"] = df["freight_cost"].str.replace(
    "$", "", regex=False
).str.replace(",", "", regex=False).astype(float)

print("\nMonetary columns after cleaning:")
print(df[["order_value", "freight_cost"]].describe())

print("\nNegative freight costs:")
print((df["freight_cost"] < 0).sum())

# Standardize carrier names to prevent inconsistent grouping
df["carrier"] = df["carrier"].str.strip().str.title()

# Remove extra spaces between words
df["carrier"] = df["carrier"].str.replace(
    r"\s+", " ", regex=True
)

print("\nCarrier names after standardizing:")
print(df["carrier"].value_counts())

# Correct carrier misspelling to ensure accurate grouping
df["carrier"] = df["carrier"].replace({
    "Costal Express": "Coastal Express"
})

print("\nCorrected carrier names:")
print(df["carrier"].value_counts())

print("\nExact carrier names:")
for name in df["carrier"].unique():
    print(repr(name))

print("\nShipments with zero units:")
print((df["units"] == 0).sum())

print("\nShipments with 9999 units:")
print((df["units"] == 9999).sum())

print("\nLargest shipment quantities:")
print(df["units"].nlargest(10)) 

# Remove invalid shipment quantities
df = df[(df["units"] > 0) & (df["units"] != 9999)]

print("\nShape after removing invalid units:")
print(df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nActual delivery days statistics:")
print(df["actual_days"].describe())

# Handle missing values
df = df.dropna(subset=[
    "ship_date", "warehouse", "actual_days"
])

print("\nFinal clean shape:")
print(df.shape)

print("\nFinal missing values:")
print(df.isnull().sum())

print("\nRemaining duplicates:")
print(df.duplicated().sum())

#I decided to remove duplicate rows because it would improve the realibity of my analysis and avoids guessing missing information. Since the columns have a smaller precent of missing values, removing incomplete rows is reasonable.


# 3. DERIVED COLUMNS

df["days_difference"] = df["actual_days"] - df["promised_days"]
df["month"] = df["ship_date"].dt.month
df["quarter"] = df["ship_date"].dt.quarter
print("\nDataset with derived columns:")
print(df.head())
print(df.shape)
df["is_late"] = df["actual_days"] > df["promised_days"]


# 4. DESCRIPTIVE SUMMARY

print("\nDescriptive statistics (clean):")
print(df.describe())

print("\nShipments by carrier:")
print(df["carrier"].value_counts())

print("\nShipments by warehouse:")
print(df["warehouse"].value_counts())

print("\nShipments by product category:")
print(df["product_category"].value_counts())


late_rate = df.groupby("carrier")["is_late"].mean() * 100

print("\nLate delivery percentage by carrier:")
print(late_rate.sort_values(ascending=False))

average_cost = df.groupby("carrier")["freight_cost"].mean()

print("\nAverage net freight cost by carrier:")
print(average_cost.sort_values())

# Chart 1: Carrier cost vs. late delivery rate

plt.figure(figsize=(10, 6))
plt.scatter(average_cost, late_rate)

for carrier in average_cost.index:
    plt.annotate(
        carrier,
        (average_cost[carrier], late_rate[carrier]),
        xytext=(5, 5),
        textcoords="offset points"
    )

plt.title("Carrier Cost vs. Late Delivery Rate")
plt.xlabel("Average Net Freight Cost ($)")
plt.ylabel("Late Delivery Rate (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("charts/question3.png",
            dpi=150, bbox_inches="tight")
plt.close()


warehouse_late = df.groupby("warehouse")["is_late"].mean() * 100

print("\nLate delivery percentage by warehouse:")
print(warehouse_late.sort_values(ascending=False))
monthly_late = df.groupby(
    ["month", "warehouse"]
)["is_late"].mean() * 100

monthly_late = monthly_late.unstack()

print("\nMonthly late delivery rates by warehouse:")
print(monthly_late.round(2))
# Chart 2: Monthly late delivery rates by warehouse

plt.figure(figsize=(10, 6))

for warehouse in monthly_late.columns:
    plt.plot(
        monthly_late.index,
        monthly_late[warehouse],
        marker="o",
        label=warehouse
    )

plt.title("Monthly Late Delivery Rates by Warehouse")
plt.xlabel("Month")
plt.ylabel("Late Delivery Rate (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(range(1, 13),
           ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
           rotation=45)
plt.tight_layout()

plt.savefig("charts/question3.png",
            dpi=150, bbox_inches="tight")
plt.close()


refunds = df[df["freight_cost"] < 0]

total_refunds = -refunds["freight_cost"].sum()

print("\nTotal freight refunds:")
print(round(total_refunds, 2))

refunds_by_carrier = -refunds.groupby("carrier")["freight_cost"].sum()

print("\nFreight refunds by carrier:")
print(refunds_by_carrier.sort_values(ascending=False))

# Chart 3: Freight refunds by carrier

refunds_by_carrier = refunds_by_carrier.reindex(
    df["carrier"].unique(), fill_value=0
)

refunds_by_carrier = refunds_by_carrier.sort_values(
    ascending=False
)

plt.figure(figsize=(10, 6))

plt.bar(refunds_by_carrier.index,
        refunds_by_carrier.values,
        color="steelblue")

plt.title("Total Freight Refunds by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Total Freight Refunds ($)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("charts/question3.png",
            dpi=150, bbox_inches="tight")plt.savefig("charts/question3.png")
plt.close()


# Save cleaned dataset
df.to_csv("data/clean_data.csv", index=False)