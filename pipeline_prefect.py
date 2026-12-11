"""Prefect workflows for the customer churn machine learning pipeline."""

import argparse
import shutil
import subprocess  # nosec B404
import sys
import time
import urllib.request
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from prefect import flow, get_run_logger, task

from model_pipeline import (
    EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    evaluate_model,
    evaluate_model_with_mlflow,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model_with_mlflow,
)

# Écoute sur toutes les interfaces : accès depuis Windows quand on est dans WSL
ALL_INTERFACES = "0.0.0.0"  # nosec B104
MLFLOW_PORT = MLFLOW_TRACKING_URI.rsplit(":", 1)[-1].strip("/")


@task(name="Install Dependencies")
def install_dependencies():
    """Install project dependencies from requirements.txt."""
    print("Installing project dependencies...")

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )

    print("Dependencies installed successfully!")


@task(name="Clone Git Repository")
def clone_repository():
    """Clone or update the project from the remote Git repository."""
    git_executable = shutil.which("git")
    repository_url = "".join(
        (
            "https://github.com/fakherbaklouti/",
            "fakher-baklouti-4DAS12-ml_project.git",
        )
    )

    destination = Path.home() / "ml_project_clone"

    if destination.exists():
        subprocess.run(
            [git_executable, "-C", str(destination), "pull"],
            check=True,
        )
    else:
        subprocess.run(
            [git_executable, "clone", repository_url, str(destination)],
            check=True,
        )

    print("Git repository retrieved successfully!")


@task(name="Format Code")
def format_code():
    """Format Python files using Black."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
            "test_model.py",
        ],
        check=True,
    )


@task(name="Check Code Quality")
def check_code_quality():
    """Analyze Python code quality using Pylint."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pylint",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
            "test_model.py",
        ],
        check=True,
    )


@task(name="Check Code Security")
def check_code_security():
    """Scan Python files for security issues using Bandit."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-r",
            "-s",
            "B404,B603,B101",
            "model_pipeline.py",
            "main.py",
            "pipeline_prefect.py",
            "test_model.py",
        ],
        check=True,
    )


@task(name="Run Unit Tests")
def run_unit_tests():
    """Execute unit tests using Pytest."""
    subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        check=True,
    )


@task(name="Run FastAPI")
def run_api_server():
    """Start the FastAPI server using Uvicorn."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            ALL_INTERFACES,
            "--port",
            "8000",
        ],
        check=True,
    )


@task(name="Run Streamlit")
def run_streamlit_server():
    """Start the Streamlit web interface."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "streamlit_app.py",
            "--server.port",
            "8501",
        ],
        check=True,
    )


@task(name="Prepare Data")
def prepare_data_task():
    """Prepare and return the training and testing datasets."""
    print("Preparing data...")
    return prepare_data()


@task(name="Train Model")
def train_model_task(x_train, y_train, hyperparams=None, run_name=None):
    """Train the model in a new MLflow run and return (model, run_id)."""
    print("Training model...")
    model, run_id = train_model_with_mlflow(
        x_train, y_train, hyperparams=hyperparams, run_name=run_name
    )
    print(f"Training logged to MLflow (run_id={run_id})")
    return model, run_id


@task(name="Log Evaluation To MLflow")
def evaluate_and_log_task(model, x_test, y_test, run_id):
    """Compute metrics and artefacts, and log them in the training run."""
    print("Evaluating model and logging to MLflow...")
    return evaluate_model_with_mlflow(model, x_test, y_test, run_id)


@task(name="Check MLflow Server")
def is_mlflow_up():
    """Return True if the MLflow tracking server answers on /health."""
    try:
        with urllib.request.urlopen(  # nosec B310
            f"{MLFLOW_TRACKING_URI}/health", timeout=2
        ) as response:
            return response.read().decode().strip() == "OK"
    except OSError:
        return False


@task(name="Start MLflow Server")
def start_mlflow_server():
    """Start the MLflow tracking server (SQLite backend) in the background."""
    with open("mlflow.log", "ab") as log_file:
        subprocess.Popen(  # pylint: disable=consider-using-with
            [
                sys.executable,
                "-m",
                "mlflow",
                "server",
                "--backend-store-uri",
                "sqlite:///mlflow.db",
                "--host",
                ALL_INTERFACES,
                "--port",
                MLFLOW_PORT,
            ],
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
        )


@task(name="Wait For MLflow", retries=15, retry_delay_seconds=2)
def wait_for_mlflow():
    """Fail (and let Prefect retry) until the server answers."""
    if not is_mlflow_up.fn():
        raise RuntimeError("MLflow server is not ready yet")
    return True


@task(name="Stop MLflow Server")
def stop_mlflow_server():
    """Stop the MLflow tracking server."""
    pkill = shutil.which("pkill")
    if pkill:
        subprocess.run([pkill, "-f", "mlflow server"], check=False)  # nosec B603


@task(name="Register Best Models")
def register_best_models_task(metric="f1"):
    """Register the 2 best runs: champion (best) and challenger (2nd)."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"attributes.status = 'FINISHED' and metrics.{metric} > 0",
        order_by=[f"metrics.{metric} DESC", "metrics.roc_auc DESC"],
        max_results=2,
    )
    result = {}
    for alias, run in zip(["champion", "challenger"], runs):
        # MLflow 3 : le modèle est un « Logged Model » lié au run
        logged_model = client.search_logged_models(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"source_run_id = '{run.info.run_id}'",
        )[0]
        version = mlflow.register_model(
            f"models:/{logged_model.model_id}", REGISTERED_MODEL_NAME
        )
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, alias, version.version)
        result[alias] = version.version
        print(
            f"{alias}: version {version.version} <- {run.info.run_name} "
            f"({metric}={run.data.metrics[metric]:.4f})"
        )
    return result


@task(name="Save Model")
def save_model_task(model):
    """Save the trained model."""
    print("Saving model...")
    save_model(model)


@task(name="Load Model")
def load_model_task():
    """Load the saved machine learning model."""
    print("Loading model...")
    return load_model()


@task(name="Evaluate Model")
def evaluate_model_task(model, x_test, y_test):
    """Evaluate the model using the test dataset."""
    print("Evaluating model...")
    return evaluate_model(model, x_test, y_test)


@flow(name="code")
def code():
    """Run code formatting, quality, security, and unit tests."""
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()


@flow(name="mlflow")
def mlflow_server():
    """Start the MLflow tracking server if it is not already running."""
    logger = get_run_logger()
    if is_mlflow_up():
        logger.info("MLflow already running on %s", MLFLOW_TRACKING_URI)
        return
    start_mlflow_server()
    time.sleep(2)
    wait_for_mlflow()
    logger.info("MLflow started on %s", MLFLOW_TRACKING_URI)


@flow(name="mlflow-stop")
def mlflow_stop():
    """Stop the MLflow tracking server."""
    stop_mlflow_server()


@flow(name="train")
def train(hyperparams=None, run_name=None):
    """Prepare data, train, evaluate and save the model (tracked in MLflow)."""
    mlflow_server()
    x_train, x_test, y_train, y_test = prepare_data_task()

    model, run_id = train_model_task(x_train, y_train, hyperparams, run_name)
    metrics = evaluate_and_log_task(model, x_test, y_test, run_id)
    save_model_task(model)

    return metrics


@flow(name="register")
def register(metric="f1"):
    """Register the best runs in the Model Registry (champion/challenger)."""
    mlflow_server()
    return register_best_models_task(metric)


@flow(name="evaluate")
def evaluate():
    """Load and evaluate the saved machine learning model."""
    data = prepare_data_task()
    _, x_test, _, y_test = data

    model = load_model_task()

    return evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    """Generate a prediction using the saved machine learning model."""
    data = prepare_data_task()
    _, x_test, _, _ = data

    features = x_test[:1]
    prediction = predict(features)

    print("Prediction result:", prediction)

    return prediction


@flow(name="install")
def install():
    """Install project dependencies."""
    install_dependencies()


@flow(name="clean")
def clean():
    """Remove temporary project files."""
    for directory in [".pytest_cache", "__pycache__"]:
        path = Path(directory)
        if path.exists():
            shutil.rmtree(path)
            print(f"Removed {directory}")

    print("Project cleanup completed!")


@flow(name="api")
def api():
    """Run the FastAPI server through Prefect."""
    run_api_server()


@flow(name="ui")
def ui():
    """Run the Streamlit interface through Prefect."""
    run_streamlit_server()


@flow(name="all")
def run_all():
    """Execute setup, quality checks, then training with MLflow tracking."""
    clone_repository()
    install_dependencies()
    code()
    return train()


if __name__ == "__main__":
    description = "Prefect Machine Learning Pipeline"
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "evaluate",
            "code",
            "predict",
            "install",
            "clean",
            "api",
            "ui",
            "mlflow",
            "mlflow-stop",
            "register",
        ],
        required=True,
    )
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-split", type=int, default=2)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--metric", default="f1")

    args = parser.parse_args()
    cli_hyperparams = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "min_samples_split": args.min_samples_split,
    }

    if args.flow == "all":
        run_all()
    elif args.flow == "train":
        train(cli_hyperparams, args.run_name)
    elif args.flow == "evaluate":
        evaluate()
    elif args.flow == "code":
        code()
    elif args.flow == "predict":
        predict_flow()
    elif args.flow == "install":
        install()
    elif args.flow == "clean":
        clean()
    elif args.flow == "api":
        api()
    elif args.flow == "ui":
        ui()
    elif args.flow == "mlflow":
        mlflow_server()
    elif args.flow == "mlflow-stop":
        mlflow_stop()
    elif args.flow == "register":
        register(args.metric)
