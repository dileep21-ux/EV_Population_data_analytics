import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

EV_data = pd.read_csv('c:\\Users\\ASUS\\Downloads\\Electric_Vehicle_Population_Data (2).csv')

# Dataset Overview
print("\nDataset Overview \n")
print(f"Total rows, columns: ",{EV_data.shape})
print("\nData Types:", EV_data.dtypes)
print("\nMissing Values:\n",EV_data.isnull().sum())
print("\nSample Data:")
print(EV_data.head())

# Summary Statistics
print("\n--- Summary Statistics ---")
print(EV_data[['Electric Range','Base MSRP']].describe())
print("\n--- Summary by Electric Vehicle Type ---")
print(EV_data.groupby('Electric Vehicle Type')[['Electric Range','Base MSRP']].describe())

# Univariate Analysis - Countplot
plt.figure(figsize=(5,3))
sns.countplot(x="Electric Vehicle Type", data=EV_data)
plt.title("Electric Vehicle Type Distribution")
plt.xlabel("Type")
plt.ylabel("Count")
plt.show()

# Bar plot to identify the most common EV manufacturers
top_10_makes = EV_data["Make"].value_counts().head(10)

plt.figure(figsize=(6,3))
sns.barplot(x=top_10_makes.index, y=top_10_makes.values)
plt.title("Top 10 EV Manufacturers")
plt.xlabel("Manufacturers")
plt.ylabel("Number of EVs")
plt.xticks(rotation=45)
plt.show()

# Count plot to see how EV registrations vary by model year
plt.figure(figsize=(10,4))
sns.countplot(x="Model Year", data=EV_data, order=sorted(EV_data["Model Year"].unique()))
plt.title("EV registration by Model Year")
plt.xlabel("Model Year")
plt.xticks(rotation=45)
plt.ylabel("Count")
plt.show()

# Histogram + KDE to analyze the range of EVs
plt.figure(figsize=(5,4))
sns.histplot(EV_data["Electric Range"].dropna(), bins=30, kde=True)
plt.title("Electric Range Distribution")
plt.xlabel("Electric Range (miles)")
plt.show()

# Correlation Analysis
plt.figure(figsize=(6,4))
corr = EV_data.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Outlier Detection
EV_data_clean = EV_data[EV_data["Electric Range"] > 0]
high_range_evs = EV_data_clean[EV_data_clean["Electric Range"] >= 320]

print("Number of high-range EVs (>=320 miles):", len(high_range_evs))
print(high_range_evs[["Make", "Model", "Electric Range"]])


# Analyze which counties have the most EVs (Top 10)
top_counties = EV_data["County"].value_counts().head(10)
plt.figure(figsize=(12, 4))
sns.barplot(x=top_counties.index, y=top_counties.values)
plt.title("Top 10 Counties with most EVs")
plt.xticks(rotation=45)
plt.ylabel("Counties")
plt.show()

# County-Level EV Adoption (Top 10)
top_counties = EV_data["County"].value_counts().head(10)
plt.figure(figsize=(12,4))
sns.barplot(x=top_counties.index, y=top_counties.values)
plt.title("Top 10 Counties with Most EVs")
plt.xticks(rotation=45)
plt.ylabel("Count")
plt.show()

# Violin plot of Electric Range by EV Type
plt.figure(figsize=(6,3))
sns.violinplot(x="Electric Vehicle Type", y="Electric Range", data=EV_data_clean)
plt.title("Electric Range by EV Type")
plt.xlabel("EV Type")
plt.ylabel("Electric Range (miles)")
plt.show()