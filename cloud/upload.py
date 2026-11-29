"""
ReMotion - save session summaries.

Default: a local JSON file per session in data/sessions/ (no account needed).
Optional: Firebase Firestore, when a service-account key file is provided.
"""
import json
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


def save_session(summary, firebase_key=None):
    """Always save locally; also upload to Firebase if a key file is given."""
    path = save_local(summary)
    doc_id = upload_firebase(summary, firebase_key) if firebase_key else None
    return path, doc_id
