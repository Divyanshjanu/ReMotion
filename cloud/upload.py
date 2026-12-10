"""
ReMotion - save session summaries.

Default: a local JSON file per session in data/sessions/ (no account needed).
Optional: the ReMotion API (POST /sessions, e.g. on Azure), when an API address is given;
          a failed upload only prints a warning, the local copy is always kept.
Optional: Firebase Firestore, when a service-account key file is provided.
"""
import json
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

SESSIONS_DIR = Path("data/sessions")


def save_local(summary, folder=SESSIONS_DIR):
    """Write the summary to data/sessions/<patient>_<date>.json and return the path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = folder / f"{summary.get('patient', 'demo')}_{stamp}.json"
    n = 2
    while path.exists():
        path = folder / f"{summary.get('patient', 'demo')}_{stamp}_{n}.json"
        n += 1
    path.write_text(json.dumps(summary, indent=2))
    return path


def same_patient(a, b):
    """Patient names match ignoring capitals and extra spaces ("Ravi " == "ravi")."""
    return str(a or "").strip().lower() == str(b or "").strip().lower()


def load_local(folder=SESSIONS_DIR, patient=None):
    """All saved summaries, oldest first (optionally for one patient)."""
    sessions = []
    for path in sorted(Path(folder).glob("*.json")):
        data = json.loads(path.read_text())
        if patient is None or same_patient(data.get("patient"), patient):
            sessions.append(data)
    return sorted(sessions, key=lambda s: s.get("date", ""))


def upload_firebase(summary, key_file, collection="sessions"):
    """
    Upload one summary to Firebase Firestore.
    Needs: pip install firebase-admin, and a service-account key JSON from the
    Firebase console (Project settings -> Service accounts -> Generate new private key).
    Never commit that key file to GitHub.
    """
    import firebase_admin
    from firebase_admin import credentials, firestore

    if not firebase_admin._apps:
        firebase_admin.initialize_app(credentials.Certificate(key_file))
    doc = firestore.client().collection(collection).add(summary)
    return doc[1].id


def post_session(summary, api_url, api_key=None, timeout=20.0):
    """
    Send one summary to {api_url}/sessions. Returns (ok, message); never raises, so a Pi
    without internet keeps working (the session is still saved locally).
    20 s timeout: Azure Container Apps scale to zero, and the first request after an idle
    period waits for a cold start (5 s timed out on the Pi; a warm upload takes ~0.5 s).
    No automatic retry: a timed-out request may still have been saved, and a retry would
    store the session twice.
    """
    url = api_url.rstrip("/") + "/sessions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = urllib.request.Request(url, data=json.dumps(summary).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read() or b"{}")
            return True, f"uploaded to {url} ({body.get('storage', '?')}: {body.get('saved', '?')})"
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")[:200]
        return False, f"upload to {url} refused: HTTP {err.code} {detail}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
        return False, f"upload to {url} failed ({err}); kept the local copy only"


def save_session(summary, firebase_key=None, api_url=None, api_key=None, folder=SESSIONS_DIR):
    """
    Always save locally first; then upload to the ReMotion API if api_url is given,
    and to Firebase if a key file is given. Returns (path, doc_id, upload) where
    upload is (ok, message) or None when no api_url was given.
    """
    path = save_local(summary, folder)
    upload = post_session(summary, api_url, api_key) if api_url else None
    if upload and not upload[0]:
        print(f"WARNING: {upload[1]}")
    doc_id = upload_firebase(summary, firebase_key) if firebase_key else None
    return path, doc_id, upload
