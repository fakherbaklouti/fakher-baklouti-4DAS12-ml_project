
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
)


if __name__ == "__main__":
    all_deployment = run_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[
            CronSchedule(
                cron="0 2 * * *",
                timezone="Africa/Tunis",
            )
        ],
        tags=["ml-pipeline", "mlops"],
    )

    train_deployment = train.to_deployment(
        name="ml-pipeline-train",
        schedules=[
            CronSchedule(
                cron="0 3 * * 1",
                timezone="Africa/Tunis",
            )
        ],
        tags=["training", "mlops"],
    )

    predict_deployment = predict_flow.to_deployment(
        name="ml-pipeline-predict",
        schedules=[
            CronSchedule(
                cron="0 * * * *",
                timezone="Africa/Tunis",
            )
        ],
        tags=["prediction", "mlops"],
    )

    evaluate_deployment = evaluate.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["evaluation", "mlops"],
    )

    install_deployment = install.to_deployment(
        name="ml-pipeline-install",
        tags=["installation", "mlops"],
    )

    clean_deployment = clean.to_deployment(
        name="ml-pipeline-clean",
        tags=["cleanup", "mlops"],
    )

    code_deployment = code.to_deployment(
        name="ml-pipeline-code",
        tags=["quality", "mlops"],
    )

    serve(
        all_deployment,
        train_deployment,
        predict_deployment,
        evaluate_deployment,
        install_deployment,
        clean_deployment,
        code_deployment,
    )

