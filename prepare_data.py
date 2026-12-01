
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("creditcard.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split while preserving the fraud ratio
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale Amount and Time using training data only
scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)
X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

print("Data preparation successful!")
print("Training transactions:", len(X_train))
print("Testing transactions:", len(X_test))
print("Frauds in training set:", int(y_train.sum()))
print("Frauds in testing set:", int(y_test.sum()))
print("Training fraud rate:", round(y_train.mean() * 100, 3), "%")
print("Testing fraud rate:", round(y_test.mean() * 100, 3), "%")
