"""Prefect workflows for the customer churn machine learning pipeline."""

import argparse
import subprocess
import sys
import shutil
from pathlib import Path
from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
    predict,
)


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
            "0.0.0.0",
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
def train_model_task(x_train, y_train):
    """Train the machine learning model."""
    print("Training model...")
    return train_model(x_train, y_train)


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


@flow(name="train")
def train():
    """Prepare data and train the machine learning model."""
    data = prepare_data_task()
    x_train, _, y_train, _ = data

    return train_model_task(x_train, y_train)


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
    """Execute preparation, training, saving, and evaluation."""
    clone_repository()
    install_dependencies()
    code()
    data = prepare_data_task()
    x_train, x_test, y_train, y_test = data

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    return evaluate_model_task(model, x_test, y_test)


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
        ],
        required=True,
    )

    args = parser.parse_args()

    if args.flow == "all":
        run_all()
    elif args.flow == "train":
        train()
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
