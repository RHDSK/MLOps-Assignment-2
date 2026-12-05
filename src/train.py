import mlflow
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Create MLflow experiment
mlflow.set_experiment("Telco_Churn_Prediction")

# Load dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Remove customer ID
df = df.drop(columns=["customerID"])

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Remove rows with missing values
df = df.dropna()

# Encode target variable
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# One-hot encode categorical columns
df = pd.get_dummies(
    df,
    drop_first=True
)

# Features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Logistic Regression Experiment
# ==========================================

print("Training Logistic Regression...")

with mlflow.start_run(run_name="Logistic_Regression"):

    lr = LogisticRegression(
        max_iter=2000
    )

    lr.fit(
        X_train,
        y_train
    )

    lr_pred = lr.predict(X_test)

    lr_acc = accuracy_score(
        y_test,
        lr_pred
    )

    mlflow.log_param(
        "model",
        "LogisticRegression"
    )

    mlflow.log_param(
        "max_iter",
        2000
    )

    mlflow.log_metric(
        "accuracy",
        lr_acc
    )

print(f"Logistic Regression Accuracy: {lr_acc:.4f}")

# ==========================================
# Random Forest Experiment
# ==========================================

print("\nTraining Random Forest...")

with mlflow.start_run(run_name="Random_Forest"):

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    rf.fit(
        X_train,
        y_train
    )

    rf_pred = rf.predict(X_test)

    rf_acc = accuracy_score(
        y_test,
        rf_pred
    )

    mlflow.log_param(
        "model",
        "RandomForest"
    )

    mlflow.log_param(
        "n_estimators",
        100
    )

    mlflow.log_metric(
        "accuracy",
        rf_acc
    )

print(f"Random Forest Accuracy: {rf_acc:.4f}")

# ==========================================
# Save Best Model
# ==========================================

best_model = rf if rf_acc > lr_acc else lr

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print("\nBest model saved to models/best_model.pkl")

# ==========================================
# Classification Report
# ==========================================

print("\nClassification Report:\n")

if rf_acc > lr_acc:
    print(classification_report(y_test, rf_pred))
else:
    print(classification_report(y_test, lr_pred))