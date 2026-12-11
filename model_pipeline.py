"""Machine learning pipeline for customer churn prediction.

Atelier 5 : chaque entraînement est tracé dans MLflow
(paramètres, tags, modèle, métriques et artefacts dans un même run).
"""

import getpass
import os
import shutil
import subprocess  # nosec B404

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

plt.switch_backend("Agg")  # pas de fenêtre graphique (WSL / serveur)

# Configuration MLflow : à définir AVANT tout autre appel MLflow.
# On peut changer l'adresse sans toucher au code :
#   export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT_NAME = "Customer-Churn-Prediction"
REGISTERED_MODEL_NAME = "customer-churn-model"

# Paramètres du découpage (logués dans MLflow)
TEST_SIZE = 0.2
RANDOM_STATE = 1

FEATURE_NAMES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
REPORTS_DIR = "reports"
SCALER_PATH = "scaler.joblib"

# Type interne des arbres scikit-learn, à déclarer « de confiance »
# pour que MLflow 3 (sérialisation skops) accepte le RandomForest.
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def setup_mlflow():
    """Select the MLflow experiment (needs the tracking server running)."""
    mlflow.set_experiment(EXPERIMENT_NAME)


def get_git_commit():
    """Return the short hash of the current Git commit, or 'unknown'."""
    git_executable = shutil.which("git")
    if git_executable is None:
        return "unknown"
    result = subprocess.run(  # nosec B603
        [git_executable, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "unknown"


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
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Normalisation
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Sauvegarde du scaler
    joblib.dump(scaler, SCALER_PATH)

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
        random_state=RANDOM_STATE,
    )

    model.fit(x_train, y_train)

    return model


def train_model_with_mlflow(
    x_train,
    y_train,
    hyperparams=None,
    run_name=None,
):
    """Train the model inside a new MLflow run.

    Returns (model, run_id): the run_id lets the evaluation task
    log its metrics in the same run.
    """
    hyperparams = {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        **(hyperparams or {}),
    }
    run_name = run_name or (
        f"rf-{hyperparams['n_estimators']}-arbres"
        f"-depth-{hyperparams['max_depth']}"
        f"-split-{hyperparams['min_samples_split']}"
    )

    setup_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        model = train_model(x_train, y_train, **hyperparams)

        # Paramètres : une seule fois chaque clé par run
        mlflow.log_params(
            {
                "model_type": "RandomForestClassifier",
                **hyperparams,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "n_train_rows": len(x_train),
                "n_features": x_train.shape[1],
            }
        )

        # Tags : qui, quoi, quelle version du code
        mlflow.set_tags(
            {
                "author": getpass.getuser(),
                "model_name": "random_forest",
                "git_commit": get_git_commit(),
                "project": "Customer Churn Prediction",
                "framework": "scikit-learn",
            }
        )

        # Modèle + exemple d'entrée (=> signature : 9 colonnes numériques)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=pd.DataFrame(x_train[:5], columns=FEATURE_NAMES),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        # Le scaler est indispensable pour prédire : on le garde avec le run
        if os.path.isfile(SCALER_PATH):
            mlflow.log_artifact(SCALER_PATH, artifact_path="preprocessing")

        return model, run.info.run_id


def evaluate_model(model, x_test, y_test):
    """Evaluate the model and return its accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Model Accuracy:", accuracy)

    return accuracy


def compute_metrics(model, x_test, y_test):
    """Return the classification metrics of the model on the test set."""
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def save_evaluation_reports(model, x_test, y_test, output_dir=REPORTS_DIR):
    """Write the confusion matrix, feature importances and report to disk."""
    os.makedirs(output_dir, exist_ok=True)
    y_pred = model.predict(x_test)

    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Reste", "Part"]
    )
    plt.title("Matrice de confusion")
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()

    fi_path = os.path.join(output_dir, "feature_importances.png")
    importances = pd.Series(model.feature_importances_, index=FEATURE_NAMES)
    importances.sort_values().plot.barh(title="Importance des variables")
    plt.savefig(fi_path, bbox_inches="tight")
    plt.close()

    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write(classification_report(y_test, y_pred, zero_division=0))

    return [cm_path, fi_path, report_path]


def evaluate_model_with_mlflow(model, x_test, y_test, run_id):
    """Log metrics and evaluation artefacts in the training run."""
    metrics = compute_metrics(model, x_test, y_test)
    artefacts = save_evaluation_reports(model, x_test, y_test)

    # On ROUVRE le run de l'entraînement : tout reste dans le même run
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
        for path in artefacts:
            mlflow.log_artifact(path, artifact_path="evaluation")

    print("Metrics:", {k: round(v, 4) for k, v in metrics.items()})
    return metrics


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
    x_train, x_test, y_train, y_test = prepare_data()
    model, run_id = train_model_with_mlflow(x_train, y_train)
    evaluate_model_with_mlflow(model, x_test, y_test, run_id)
    save_model(model)
    print(f"MLflow tracking completed! run_id={run_id}")


if __name__ == "__main__":
    run_pipeline()
