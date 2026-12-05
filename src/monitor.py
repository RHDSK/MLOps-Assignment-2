import pandas as pd

# Training reference values
TRAINING_MEAN = 65.0

# Current dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

current_mean = df["MonthlyCharges"].mean()

print(f"Training Mean: {TRAINING_MEAN}")
print(f"Current Mean : {current_mean:.2f}")

if abs(current_mean - TRAINING_MEAN) > 5:
    print("WARNING: Data drift detected")
else:
    print("No significant data drift detected")