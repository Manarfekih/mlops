
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier

# 1. Connect to the MLflow server in Docker
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("churn-docker")

# 2. Read and prepare the dataset
df = pd.read_csv("churn_data.csv")

X = pd.get_dummies(
    df.drop(columns=["churn"]),
    columns=["abonnement"]
)
y = df["churn"]

# 3. Train the model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X, y)

# 4. Register the model in the Docker MLflow Registry
with mlflow.start_run():
    mlflow.sklearn.log_model(
        model,
        name="model",
        registered_model_name="churn-model",
        serialization_format="cloudpickle",
    )

# 5. Assign the champion alias
client = MlflowClient()

versions = client.search_model_versions(
    "name='churn-model'"
)

version = versions[0].version

client.set_registered_model_alias(
    "churn-model",
    "champion",
    version
)

print(
    f"Version {version} of churn-model "
    "registered with the champion alias"
)
