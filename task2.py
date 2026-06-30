import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("titanic.csv")

# -----------------------------
# Basic Information
# -----------------------------
print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# -----------------------------
# Summary Statistics
# -----------------------------
print("\nSummary Statistics")
print(df.describe(include='all'))

# -----------------------------
# Histograms
# -----------------------------
df.hist(figsize=(12,10))
plt.suptitle("Histograms of Numerical Features")
plt.show()

# -----------------------------
# Boxplots
# -----------------------------
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
sns.boxplot(y=df["Age"])
plt.title("Boxplot of Age")

plt.subplot(1,2,2)
sns.boxplot(y=df["Fare"])
plt.title("Boxplot of Fare")

plt.tight_layout()
plt.show()

# -----------------------------
# Correlation Matrix
# -----------------------------
numeric_df = df.select_dtypes(include=["number"])

plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# -----------------------------
# Pairplot
# -----------------------------
sns.pairplot(
    df[["Age", "Fare", "Pclass", "Survived"]].dropna(),
    hue="Survived"
)
plt.show()

# -----------------------------
# Feature Inferences
# -----------------------------
print("\nBasic Inferences")
print("- Passengers paying higher fares were more likely to survive.")
print("- First-class passengers had higher ticket fares.")
print("- Fare contains several outliers.")
print("- Age is approximately normally distributed with some outliers.")