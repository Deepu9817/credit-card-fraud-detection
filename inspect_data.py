
import pandas as pd

# Load the dataset
df = pd.read_csv("creditcard.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 transactions:")
print(df.head())

print("\nMissing values:", df.isnull().sum().sum())

print("\nTransaction class distribution:")
print(df["Class"].value_counts())

print("\nFraud percentage:")
print(round(df["Class"].mean() * 100, 3), "%")
