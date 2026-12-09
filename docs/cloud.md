# Cloud: deployment and training on Microsoft Azure

Subscription: Azure for Students. Everything is in resource group `remotion-rg`, region Canada Central.

## What runs where

| Azure resource | Name | What it does |
| --- | --- | --- |
| Container Registry (Basic) | `remotiondj2026.azurecr.io` | Stores the two Docker images: `remotion-api` (serving) and `remotion-train` (training) |
| Container Apps environment | `remotion-env` | Hosts the two web services below (scale to zero when idle) |
| Container App | `remotion-api` | FastAPI service, port 8000: https://remotion-api.ambitiousflower-47adba64.canadacentral.azurecontainerapps.io/docs |
| Container App | `remotion-app` | Streamlit app, port 8501, calls the API: https://remotion-app.ambitiousflower-47adba64.canadacentral.azurecontainerapps.io |
| Storage account | `remotiondata2026`, container `training` | IntelliRehabDS + our recordings (inputs) and every training run's outputs (`runs/<UTC time>/`) |
| Container Instances | `remotion-train-run1` (deleted after the run) | One training run: 2 vCPU, 4 GB, restart policy Never |
| Log Analytics workspace | created with the environment | Container logs |

## Session summaries: Pi and web app -> Azure

1. The game always saves the summary on the device (`data/sessions/`). With `--api-url`
   (or `$REMOTION_API`) it also sends it to `POST /sessions` (5 s timeout; offline only prints a
   warning). `$REMOTION_API_KEY` is sent as the `X-API-Key` header.
2. The web app's "Check a recording" tab has *Save session to Patient progress*: `/analyze`
   returns a summary when a patient name is given, and the button posts it to `POST /sessions`.
3. The API stores summaries in Azure Blob Storage (container `sessions` in `remotiondata2026`)
   when `AZURE_STORAGE_CONNECTION_STRING` is set, else in `$REMOTION_DATA/sessions/`
   (`cloud/storage.py`). `GET /patients` and `GET /sessions/{patient}` read the same place,
   so sessions survive container restarts. With `REMOTION_API_KEY` set, writes need the key.

```bash
# On the Pi: upload every finished session to the Azure API
export REMOTION_API=https://remotion-api.ambitiousflower-47adba64.canadacentral.azurecontainerapps.io
export REMOTION_API_KEY=<the key>
python -m experiments.play --headless --exercise arm_raise --patient divyansh
```

## How an image gets to Azure

ACR Tasks (`az acr build`) are blocked on student subscriptions (`TasksOperationsNotAllowed`), so
the images are built by GitHub Actions instead (`.github/workflows/deploy.yml`) on every push to
`main` or `feature/mlops`:

1. build `Dockerfile` -> smoke test `/health` -> push `remotion-api:<commit>` and `:latest`
2. build `Dockerfile.train` -> check its imports -> push `remotion-train:<commit>` and `:latest`

Registry login comes from the GitHub secrets `ACR_USERNAME` / `ACR_PASSWORD`.

## Cloud training run

`cloud/train_job.py` (image `remotion-train`): download data from Blob Storage -> run
`model/template_eval.py` (person cross-validation, then the final encoder on all 30 people,
.tflite export, threshold fit) -> MLflow run in `mlflow.db` -> upload results to Blob Storage.

Container Apps Jobs could not be used: the environment is an "express" environment, which does not
support jobs (`ExpressEnvironmentResourceNotSupported`). The run used Azure Container Instances.

Run of 2026-12-09 (files in `cloud_runs/runs/20261209-030544/`):

| Field | Value |
| --- | --- |
| Commit | `da75805` |
| Platform | azure-container-instances, 2 vCPU, 4 GB |
| Data | 2590 IntelliRehabDS files (2577 reps, 30 people), 7 of our recordings |
| Epochs | 30 |
| Training + evaluation time | 15.9 min |
| Fitted threshold | 0.525 |
| MLflow run | `18c93e4561fc47bb968d64787dba4961` (experiment `reference-judging`) |
| Report | `cloud_runs/runs/20261209-030544/template_eval.md` |

## Commands (Azure CLI, from the ReMotion folder)

```bash
# Start one training run (about 16 min)
az container create -g remotion-rg -n remotion-train-run1 -l canadacentral --os-type Linux \
  --image remotiondj2026.azurecr.io/remotion-train:latest \
  --registry-login-server remotiondj2026.azurecr.io --registry-username remotiondj2026 --registry-password "$PW" \
  --cpu 2 --memory 4 --restart-policy Never \
  --secure-environment-variables AZURE_STORAGE_CONNECTION_STRING="$CONN" --environment-variables EPOCHS=30
az container logs -g remotion-rg -n remotion-train-run1          # progress
az container delete -g remotion-rg -n remotion-train-run1 -y     # after it finished

# Keep the demo services awake (no cold start) and back to scale-to-zero afterwards
az containerapp update -n remotion-api -g remotion-rg --min-replicas 1
az containerapp update -n remotion-app -g remotion-rg --min-replicas 1
az containerapp update -n remotion-api -g remotion-rg --min-replicas 0
az containerapp update -n remotion-app -g remotion-rg --min-replicas 0

# Put a new image into the running apps after a push. Use the commit tag, not :latest:
# with the same tag the app keeps its old image.
SHA=$(git rev-parse HEAD)
az containerapp update -n remotion-api -g remotion-rg --image remotiondj2026.azurecr.io/remotion-api:$SHA
az containerapp update -n remotion-app -g remotion-rg --image remotiondj2026.azurecr.io/remotion-api:$SHA
```
