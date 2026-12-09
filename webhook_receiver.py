
"""GitHub webhook receiver for triggering Prefect deployments."""

import hashlib
import hmac
import os

from fastapi import FastAPI, HTTPException, Request
from prefect import get_client

app = FastAPI(title="GitHub Prefect Webhook")


@app.get("/health")
async def health():
    """Check whether the webhook receiver is running."""
    return {"status": "online"}


@app.post("/webhook")
async def github_webhook(request: Request):
    """Receive GitHub push events and trigger the Prefect code deployment."""

    secret = os.getenv("WEBHOOK_SECRET")
    if not secret:
        raise HTTPException(status_code=500, detail="Webhook secret not configured")

    body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256", "")

    expected_signature = "sha256=" + hmac.new(
        secret.encode("utf-8"),
        body,
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        raise HTTPException(status_code=401, detail="Invalid signature")

    event = request.headers.get("X-GitHub-Event")

    if event != "push":
        return {"message": f"Event '{event}' ignored"}

    try:
        async with get_client() as client:
            deployment = await client.read_deployment_by_name(
                "code/ml-pipeline-code"
            )

            flow_run = await client.create_flow_run_from_deployment(
                deployment_id=deployment.id
            )

        return {
            "message": "Prefect deployment triggered successfully",
            "flow_run_id": str(flow_run.id),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not trigger Prefect deployment: {exc}",
        ) from exc
