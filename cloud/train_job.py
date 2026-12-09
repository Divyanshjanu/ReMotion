"""
ReMotion - training job that runs in the cloud (Azure Container Apps Job).

What one run does:
  1. downloads IntelliRehabDS and our own recordings from Azure Blob Storage
     (container "training": intellirehab/SkeletonData/Simplified/*.txt and raw/*.csv)
  2. runs the full reference-judging experiment (python -m model.template_eval):
     person cross-validation, then trains the final rep encoder on everyone,
     exports the .tflite copy and fits the distance threshold
  3. uploads the results to runs/<UTC time>/ in the same container:
     rep_encoder.tflite / .json / .keras, docs/template_eval.md, mlflow.db, train_job.json

Environment:
  AZURE_STORAGE_CONNECTION_STRING   (required, stored as a Container Apps secret)
  EPOCHS                            (optional, default 30)
  MLFLOW_TRACKING_URI               (default sqlite:///mlflow.db, uploaded at the end)

Locally (same thing, for testing):  python -m cloud.train_job
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

CONTAINER = os.environ.get("REMOTION_BLOB_CONTAINER", "training")
PUBLIC_PREFIX = "intellirehab/SkeletonData/Simplified/"
OURS_PREFIX = "raw/"
OURS_FOLDER = Path("data/raw")
REPORT = Path("docs/template_eval.md")
SAVED = Path("model/saved_models")
OUTPUTS = [SAVED / "rep_encoder.tflite", SAVED / "rep_encoder.json", SAVED / "rep_encoder.keras",
           REPORT, Path("mlflow.db")]


def download(client, prefix, dest):
    """Copy every blob under prefix into dest (folder structure kept). Returns the file count."""
    count = 0
    for blob in client.list_blobs(name_starts_with=prefix):
        relative = blob.name[len(prefix):]
        if not relative or relative.endswith("/"):
            continue
        target = Path(dest) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(client.download_blob(blob.name).readall())
        count += 1
    return count


def upload(client, run_prefix, paths):
    """Upload the files that exist to run_prefix/<file name>. Returns the blob names."""
    names = []
    for path in map(Path, paths):
        if path.exists():
            name = f"{run_prefix}/{path.name}"
            with open(path, "rb") as f:
                client.upload_blob(name, f, overwrite=True)
            names.append(name)
    return names


def run_stamp(now=None):
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")


def main():
    from azure.storage.blob import ContainerClient
    from model import intellirehab, template_eval

    client = ContainerClient.from_connection_string(os.environ["AZURE_STORAGE_CONNECTION_STRING"], CONTAINER)
    os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    epochs = int(os.environ.get("EPOCHS", "30"))

    start = time.time()
    public = download(client, PUBLIC_PREFIX, intellirehab.DEFAULT_FOLDER)
    ours = download(client, OURS_PREFIX, OURS_FOLDER)
    print(f"Downloaded {public} IntelliRehabDS files and {ours} of our recordings in {time.time() - start:.0f} s")
    if public == 0:
        raise SystemExit(f"No files under {CONTAINER}/{PUBLIC_PREFIX}: upload the dataset first")

    start = time.time()
    template_eval.main(intellirehab.DEFAULT_FOLDER, str(OURS_FOLDER / "*.csv"), template_eval.METHODS,
                       epochs, str(REPORT))
    minutes = (time.time() - start) / 60

    prefix = f"runs/{run_stamp()}"
    summary = Path("train_job.json")
    summary.write_text(json.dumps({"epochs": epochs, "public_files": public, "our_recordings": ours,
                                   "train_minutes": round(minutes, 1), "git_commit": os.environ.get("GIT_COMMIT"),
                                   "platform": os.environ.get("REMOTION_PLATFORM")}, indent=2))
    names = upload(client, prefix, OUTPUTS + [summary])
    print(f"Training took {minutes:.1f} min. Uploaded to {CONTAINER}/{prefix}:")
    for name in names:
        print("  " + name)


if __name__ == "__main__":
    main()
