
from pathlib import Path
import pickle
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


BASE_DIR = Path(__file__).resolve().parent

# 1. Load dataset
df = pd.read_csv(BASE_DIR / "data" / "titanic.csv")

# 2. Select features and target
features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare"
]

X = df[features].copy()
y = df["Survived"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = X_train.copy()
X_test = X_test.copy()

# 4. Fill missing Age values
age_median = X_train["Age"].median()

X_train["Age"] = X_train["Age"].fillna(age_median)
X_test["Age"] = X_test["Age"].fillna(age_median)

# 5. Encode categorical feature
X_train = pd.get_dummies(X_train, columns=["Sex"], dtype=int)
X_test = pd.get_dummies(X_test, columns=["Sex"], dtype=int)

X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

# 6. Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 7. Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# 8. Save model and preprocessing information
artifact = {
    "model": model,
    "age_median": float(age_median),
    "feature_columns": X_train.columns.tolist()
}

with open(BASE_DIR / "app" / "model.pkl", "wb") as file:
    pickle.dump(artifact, file)

print("Model: LogisticRegression")
print("Dataset size:", len(df))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Age median:", age_median)
print("Features:", X_train.columns.tolist())
print(f"Accuracy: {accuracy:.4f}")
print("Model saved: app/model.pkl")
