
# ===== 1. Import the libraries =====
import shutil
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ===== 2. Read and prepare the data =====
df = pd.read_csv("churn_data.csv")

# Separate features (X) and target (y)
# Convert the categorical column "abonnement" into numerical columns
X = pd.get_dummies(
    df.drop(columns=["churn"]),
    columns=["abonnement"]
)

y = df["churn"]

# ===== 3. Train the model =====
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# ===== 4. Save the model into the model folder =====
# Delete the previous model if it exists
shutil.rmtree("model", ignore_errors=True)

# Save locally without requiring an MLflow server
mlflow.sklearn.save_model(
    model,
    "model",
    serialization_format="cloudpickle"
)

print("Model trained and written to the model/ folder")
