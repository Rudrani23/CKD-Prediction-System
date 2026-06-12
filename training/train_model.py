import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
df = pd.read_csv("data/ckd_symptom_dataset.csv")

print("Dataset Loaded ✅")

# Encode target (ckd / notckd → 1 / 0)
le = LabelEncoder()
df["classification"] = le.fit_transform(df["classification"])

# Features & Target
X = df.drop("classification", axis=1)
y = df["classification"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model
with open("ckd_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as ckd_model.pkl")
