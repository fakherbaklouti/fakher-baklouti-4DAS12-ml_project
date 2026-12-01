"""Create scheduled Prefect deployments for the ML pipeline."""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import run_all, train


if __name__ == "__main__":
    all_deployment = run_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[
            CronSchedule(
                cron="0 8 * * *",
                timezone="Africa/Tunis",
            )
        ],
        tags=["ml-pipeline", "mlops"],
    )

    train_deployment = train.to_deployment(
        name="ml-pipeline-train",
        schedules=[
            CronSchedule(
                cron="0 9 * * *",
                timezone="Africa/Tunis",
            )
        ],
        tags=["training", "mlops"],
    )

    serve(all_deployment, train_deployment)
