"""Machine learning pipeline for customer churn prediction."""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

import joblib
import mlflow
import mlflow.sklearn


def prepare_data(data_path="Churn_Modelling.csv"):
    """Prepare, split, and scale the customer churn dataset."""
    encoder = LabelEncoder()

    # Chargement des données
    data = pd.read_csv(data_path)

    # Suppression des colonnes inutiles
    data = data.drop(["Surname", "Geography"], axis=1)

    # Encodage de Gender
    data["Gender"] = encoder.fit_transform(data["Gender"])

    # Suppression des valeurs manquantes
    data = data.dropna()

    # Séparation des caractéristiques et de la cible
    x = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    # Division en données d'entraînement et de test
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    # Normalisation
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler
    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(
    x_train,
    y_train,
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
):
    """Train a configurable Random Forest classification model."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=1,
    )

    model.fit(x_train, y_train)

    return model


def evaluate_model(model, x_test, y_test):
    """Evaluate the model and return its accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Model Accuracy:", accuracy)

    return accuracy


def save_model(model, model_path="model.joblib"):
    """Save the trained model to a file."""
    # Sauvegarde du modèle entraîné
    joblib.dump(model, model_path)

    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Load a trained model from a file."""
    # Chargement du modèle sauvegardé
    model = joblib.load(model_path)

    print(f"Model loaded from {model_path}")

    return model


def predict(features, model=None, scaler=None):
    """Generate predictions using the saved model and optional scaler."""

    if model is None:
        model = load_model("model.joblib")

    if scaler is not None:
        features = scaler.transform(features)

    prediction = model.predict(features)

    return prediction


def run_pipeline():
    """Run the complete machine learning pipeline with MLflow tracking."""
    # Configuration MLflow
    mlflow.set_experiment("Customer-Churn-Prediction")

    with mlflow.start_run():

        # Préparation des données
        x_train, x_test, y_train, y_test = prepare_data()

        # Entraînement
        model = train_model(x_train, y_train)

        # Évaluation
        accuracy = evaluate_model(model, x_test, y_test)

        # Enregistrement des paramètres
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("random_state", 1)

        # Enregistrement de la métrique
        mlflow.log_metric("accuracy", accuracy)

        # Sauvegarde du modèle dans MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print("MLflow tracking completed!")


if __name__ == "__main__":
    run_pipeline()
