"""Create Prefect deployments for the ML pipeline."""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    run_all,
    train,
    predict_flow,
    evaluate,
    install,
    clean,
    code,
    mlflow_server,
    mlflow_stop,
    register,
)

TZ = "Africa/Tunis"

if __name__ == "__main__":
    all_deployment = run_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[CronSchedule(cron="0 2 * * *", timezone=TZ)],
        tags=["ml-pipeline", "mlops"],
    )
    train_deployment = train.to_deployment(
        name="ml-pipeline-train",
        parameters={
            "hyperparams": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_split": 2,
            },
            "run_name": None,
        },
        schedules=[CronSchedule(cron="0 3 * * 1", timezone=TZ)],
        tags=["training", "mlops"],
    )
    predict_deployment = predict_flow.to_deployment(
        name="ml-pipeline-predict",
        schedules=[CronSchedule(cron="0 * * * *", timezone=TZ)],
        tags=["prediction", "mlops"],
    )
    evaluate_deployment = evaluate.to_deployment(
        name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
    )
    install_deployment = install.to_deployment(
        name="ml-pipeline-install", tags=["installation", "mlops"]
    )
    clean_deployment = clean.to_deployment(
        name="ml-pipeline-clean", tags=["cleanup", "mlops"]
    )
    code_deployment = code.to_deployment(
        name="ml-pipeline-code", tags=["quality", "mlops"]
    )

    # Atelier 5 - MLflow
    mlflow_deployment = mlflow_server.to_deployment(
        name="mlflow-server",
        schedules=[CronSchedule(cron="*/15 * * * *", timezone=TZ)],
        tags=["mlflow", "mlops"],
    )
    mlflow_stop_deployment = mlflow_stop.to_deployment(
        name="mlflow-stop", tags=["mlflow", "mlops"]
    )
    register_deployment = register.to_deployment(
        name="ml-pipeline-register",
        parameters={"metric": "f1"},
        schedules=[CronSchedule(cron="30 3 * * 1", timezone=TZ)],
        tags=["mlflow", "registry", "mlops"],
    )

    serve(
        all_deployment,
        train_deployment,
        predict_deployment,
        evaluate_deployment,
        install_deployment,
        clean_deployment,
        code_deployment,
        mlflow_deployment,
        mlflow_stop_deployment,
        register_deployment,
    )
