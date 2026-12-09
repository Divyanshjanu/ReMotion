"""
ReMotion - where session summaries are kept (used by the API).

    Azure Blob Storage   when AZURE_STORAGE_CONNECTION_STRING is set
                         (container REMOTION_STORAGE_CONTAINER, default "sessions"),
                         so sessions survive restarts of the cloud containers
    local folder         otherwise: $REMOTION_DATA/sessions/*.json (laptop, Pi, tests)

The Azure SDK (azure-storage-blob) is imported only when the connection string is
set, so the Raspberry Pi and the test suite never need it.

    store = session_store(data_dir)
    store.save(summary)            -> name of the saved file / blob
    store.load(patient=None)       -> summaries, oldest first
"""
import json
import os
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path

CONN_ENV = "AZURE_STORAGE_CONNECTION_STRING"
CONTAINER_ENV = "REMOTION_STORAGE_CONTAINER"
DEFAULT_CONTAINER = "sessions"


def slug(text):
    """Safe file / blob name part: lowercase letters, digits, - and _ only (no paths)."""
    out = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text).strip().lower())
    return out.strip("_") or "patient"


def same_patient(a, b):
    return str(a or "").strip().lower() == str(b or "").strip().lower()


def _stamp():
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:4]}"   # sorts in save order


def _oldest_first(sessions):
    return sorted(sessions, key=lambda s: s.get("date", ""))


class LocalSessionStore:
    kind = "local"

    def __init__(self, folder):
        self.folder = Path(folder)

    def save(self, summary):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{slug(summary.get('patient'))}_{_stamp()}.json"
        path.write_text(json.dumps(summary, indent=2))
        return path.name

    def load(self, patient=None):
        sessions = []
        for path in sorted(self.folder.glob("*.json")) if self.folder.exists() else []:
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue                               # a broken file must not break the page
            if patient is None or same_patient(data.get("patient"), patient):
                sessions.append(data)
        return _oldest_first(sessions)


class BlobSessionStore:
    """One JSON blob per session: <patient slug>/<date>_<random>.json."""
    kind = "blob"

    def __init__(self, container_client):
        self.client = container_client

    def save(self, summary):
        name = f"{slug(summary.get('patient'))}/{_stamp()}.json"
        self.client.upload_blob(name, json.dumps(summary, indent=2).encode(), overwrite=False)
        return name

    def load(self, patient=None):
        prefix = f"{slug(patient)}/" if patient is not None else None
        sessions = []
        for blob in self.client.list_blobs(name_starts_with=prefix):
            if not blob.name.endswith(".json"):
                continue
            try:
                data = json.loads(self.client.download_blob(blob.name).readall())
            except ValueError:
                continue
            if patient is None or same_patient(data.get("patient"), patient):
                sessions.append(data)
        return _oldest_first(sessions)


@lru_cache(maxsize=4)
def _blob_store(conn, container):
    from azure.storage.blob import ContainerClient           # only when Azure is configured
    client = ContainerClient.from_connection_string(conn, container)
    if not client.exists():
        client.create_container()
    return BlobSessionStore(client)


def session_store(data_dir):
    """Blob Storage if the connection string is set, else the local sessions folder."""
    conn = os.environ.get(CONN_ENV)
    if conn:
        return _blob_store(conn, os.environ.get(CONTAINER_ENV) or DEFAULT_CONTAINER)
    return LocalSessionStore(Path(data_dir) / "sessions")
