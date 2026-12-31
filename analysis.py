
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("E-Commerce Sales Analysis Project")

# Load Excel dataset
df = pd.read_excel("dataset/online_retail_II.xlsx")

# Display first 5 records
print("\nFirst 5 Rows:")
print(df.head())

# Display total rows and columns
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns)

# Display dataset information
print("\nDataset Information:")
print(df.info())


# Data Understanding

print("\nTotal Records:")
print(len(df))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nData Types:")
print(df.dtypes)


# STEP 7: DATA CLEANING

# Create a copy of original dataset
clean_df = df.copy()

# 1. Remove duplicate records
clean_df = clean_df.drop_duplicates()

print("\nAfter Removing Duplicates:")
print(clean_df.shape)

# 2. Remove rows with missing product descriptions
clean_df = clean_df.dropna(subset=["Description"])

# 3. Convert InvoiceDate into datetime format
clean_df["InvoiceDate"] = pd.to_datetime(
    clean_df["InvoiceDate"],
    errors="coerce"
)

# 4. Remove invalid dates
clean_df = clean_df.dropna(subset=["InvoiceDate"])

# 5. Remove zero quantity and negative prices
clean_df = clean_df[
    (clean_df["Quantity"] != 0) &
    (clean_df["Price"] > 0)
]

# Display cleaned dataset
print("\nCleaned Dataset:")
print(clean_df.head())

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(clean_df.isnull().sum())

# Final dataset shape
print("\nFinal Dataset Shape:")
print(clean_df.shape)


# STEP 8: FEATURE ENGINEERING

# Create Total Sales column
clean_df["Total_Sales"] = (
    clean_df["Quantity"] * clean_df["Price"]
)

# Extract Year from InvoiceDate
clean_df["Year"] = clean_df["InvoiceDate"].dt.year

# Extract Month number
clean_df["Month"] = clean_df["InvoiceDate"].dt.month

# Extract Month name
clean_df["Month_Name"] = clean_df["InvoiceDate"].dt.month_name()

# Extract Day
clean_df["Day"] = clean_df["InvoiceDate"].dt.day

# Extract Weekday
clean_df["Weekday"] = clean_df["InvoiceDate"].dt.day_name()

# Display new columns
print("\nFeature Engineered Dataset:")
print(clean_df.head())

# Display total sales
print("\nTotal Sales Revenue:")
print(clean_df["Total_Sales"].sum())


# STEP 9: EXPLORATORY DATA ANALYSIS

# 1. Total Sales Revenue
total_revenue = clean_df["Total_Sales"].sum()

print("\n========== SALES ANALYSIS ==========")

print("\nTotal Sales Revenue:")
print(round(total_revenue, 2))

# 2. Total Orders
total_orders = clean_df["Invoice"].nunique()

print("\nTotal Orders:")
print(total_orders)

# 3. Total Customers
total_customers = clean_df["Customer ID"].nunique()

print("\nTotal Customers:")
print(total_customers)

# 4. Total Products Sold
total_quantity = clean_df["Quantity"].sum()

print("\nTotal Products Sold:")
print(total_quantity)

# 5. Average Order Value
average_order_value = total_revenue / total_orders

print("\nAverage Order Value:")
print(round(average_order_value, 2))


# STEP 10: PRODUCT-WISE SALES ANALYSIS

# Calculate quantity sold for each product
top_products = clean_df.groupby(
    "Description"
)["Quantity"].sum().sort_values(
    ascending=False
).head(10)

print("\n========== TOP 10 BEST-SELLING PRODUCTS ==========")
print(top_products)

# Calculate revenue for each product
top_revenue_products = clean_df.groupby(
    "Description"
)["Total_Sales"].sum().sort_values(
    ascending=False
).head(10)

print("\n========== TOP 10 REVENUE-GENERATING PRODUCTS ==========")
print(top_revenue_products)


# STEP 11: COUNTRY-WISE SALES ANALYSIS

# Calculate total sales for each country
country_sales = clean_df.groupby(
    "Country"
)["Total_Sales"].sum().sort_values(
    ascending=False
)

print("\n========== COUNTRY-WISE SALES ==========")
print(country_sales)

# Top 10 countries by revenue
top_10_countries = country_sales.head(10)

print("\n========== TOP 10 COUNTRIES ==========")
print(top_10_countries)

# Country with highest revenue
highest_country = country_sales.idxmax()
highest_revenue = country_sales.max()

print("\nCountry with Highest Revenue:")
print(highest_country)

print("Revenue:")
print(round(highest_revenue, 2))


# STEP 12: MONTHLY SALES ANALYSIS

# Group sales by month
monthly_sales = clean_df.groupby(
    "Month_Name"
)["Total_Sales"].sum()

# Arrange months in calendar order
month_order = [
    "January", "February", "March",
    "April", "May", "June",
    "July", "August", "September",
    "October", "November", "December"
]

monthly_sales = monthly_sales.reindex(
    month_order
).dropna()

print("\n========== MONTHLY SALES ==========")
print(monthly_sales)

# Find highest sales month
best_month = monthly_sales.idxmax()
best_month_sales = monthly_sales.max()

print("\nHighest Sales Month:")
print(best_month)

print("Highest Monthly Revenue:")
print(round(best_month_sales, 2))


# STEP 13: DATA VISUALIZATION

# 1. Monthly Sales Trend

plt.figure(figsize=(10, 5))

plt.plot(
    monthly_sales.index,
    monthly_sales.values,
    marker="o"
)

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Revenue")
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.savefig("outputs/monthly_sales.png")
plt.show()


# 2. Top 10 Products Chart

plt.figure(figsize=(10, 6))

top_products.sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Best-Selling Products")
plt.xlabel("Quantity Sold")
plt.ylabel("Product Name")

plt.tight_layout()
plt.savefig("outputs/top_products.png")
plt.show()


# 3. Top 10 Countries Chart

plt.figure(figsize=(10, 6))

top_10_countries.sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Countries by Revenue")
plt.xlabel("Total Revenue")
plt.ylabel("Country")

plt.tight_layout()
plt.savefig("outputs/top_countries.png")
plt.show()


# 4. Sales Distribution Chart

plt.figure(figsize=(8, 8))

top_10_countries.plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.title("Sales Distribution by Country")
plt.ylabel("")

plt.tight_layout()
plt.savefig("outputs/sales_distribution.png")
plt.show()


# STEP 14: CUSTOMER ANALYSIS

# Remove records without Customer ID
customer_df = clean_df.dropna(
    subset=["Customer ID"]
).copy()

# Convert Customer ID to integer
customer_df["Customer ID"] = (
    customer_df["Customer ID"].astype(int)
)

# 1. Total spending by each customer
customer_sales = customer_df.groupby(
    "Customer ID"
)["Total_Sales"].sum().sort_values(
    ascending=False
)

print("\n========== TOP 10 CUSTOMERS BY REVENUE ==========")
print(customer_sales.head(10))

# 2. Number of orders by each customer
customer_orders = customer_df.groupby(
    "Customer ID"
)["Invoice"].nunique().sort_values(
    ascending=False
)

print("\n========== TOP 10 CUSTOMERS BY ORDERS ==========")
print(customer_orders.head(10))

# 3. Total unique customers
print("\nTotal Unique Customers:")
print(customer_df["Customer ID"].nunique())

# Top 10 Customer Revenue Chart

plt.figure(figsize=(10, 6))

customer_sales.head(10).sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Customers by Revenue")
plt.xlabel("Total Revenue")
plt.ylabel("Customer ID")

plt.tight_layout()
plt.savefig("outputs/top_customers.png")
plt.show()


# STEP 15: RETURN AND CANCELLATION ANALYSIS

# Identify cancelled invoices
cancelled_orders = clean_df[
    clean_df["Invoice"].astype(str).str.startswith("C")
]

# Identify returned products
returned_products = clean_df[
    clean_df["Quantity"] < 0
]

# Calculate cancellation count
total_cancelled_orders = (
    cancelled_orders["Invoice"].nunique()
)

# Calculate returned quantity
total_returned_quantity = abs(
    returned_products["Quantity"].sum()
)

# Calculate return value
total_return_value = abs(
    returned_products["Total_Sales"].sum()
)

print("\n========== RETURN AND CANCELLATION ANALYSIS ==========")

print("\nTotal Cancelled Orders:")
print(total_cancelled_orders)

print("\nTotal Returned Quantity:")
print(total_returned_quantity)

print("\nTotal Return Value:")
print(round(total_return_value, 2))

# STEP 16: BUSINESS INSIGHTS

print("\n========== BUSINESS INSIGHTS ==========")

# 1. Highest Revenue Country
best_country = country_sales.idxmax()

print("\n1. Highest Revenue Country:")
print(best_country)

# 2. Best Selling Product
best_product = top_products.idxmax()

print("\n2. Best Selling Product:")
print(best_product)

# 3. Highest Sales Month
print("\n3. Highest Sales Month:")
print(best_month)

# 4. Total Revenue
print("\n4. Total Business Revenue:")
print(round(total_revenue, 2))

# 5. Total Customers
print("\n5. Total Customers:")
print(total_customers)

# 6. Average Order Value
print("\n6. Average Order Value:")
print(round(average_order_value, 2))
