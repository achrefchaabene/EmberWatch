"""Local acceptance storage, immutable evidence and versioned human decisions."""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager


def now():
    return datetime.now(timezone.utc).isoformat()


class ReviewConflict(ValueError):
    pass


class ReviewStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL,
                    context TEXT NOT NULL, image BLOB NOT NULL, media TEXT NOT NULL,
                    origin TEXT NOT NULL, created TEXT NOT NULL,
                    status TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY, alert_id TEXT NOT NULL,
                    previous_status TEXT NOT NULL, status TEXT NOT NULL,
                    reviewer TEXT NOT NULL, reason TEXT NOT NULL,
                    timestamp TEXT NOT NULL, revision INTEGER NOT NULL);
            ''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, alert, image, media, origin, context):
        # Re-import never resets a decision or replaces original evidence.
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO alerts VALUES (?,?,?,?,?,?,?,?,0)',
                       (alert['alert_id'], json.dumps(alert, allow_nan=False),
                        json.dumps(context, allow_nan=False), image, media, origin,
                        now(), alert['status']))
        return self.get(alert['alert_id'])

    def get(self, alert_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM alerts WHERE id=?', (alert_id,)).fetchone()
            if row is None:
                raise KeyError(alert_id)
            history = db.execute('SELECT previous_status,status,reviewer,reason,timestamp,revision '
                                 'FROM decisions WHERE alert_id=? ORDER BY revision', (alert_id,)).fetchall()
        return dict(alert_id=row['id'], source_detection=json.loads(row['source']),
                    context=json.loads(row['context']), origin=row['origin'], created_at=row['created'],
                    review_status=row['status'], revision=row['revision'],
                    decisions=[dict(x) for x in history],
                    image_url=f"/api/v1/review/alerts/{row['id']}/image")

    def list(self, limit=50):
        with self.connect() as db:
            ids = db.execute('SELECT id FROM alerts ORDER BY created DESC LIMIT ?', (limit,)).fetchall()
        return [self.get(row['id']) for row in ids]

    def image(self, alert_id):
        with self.connect() as db:
            row = db.execute('SELECT image,media FROM alerts WHERE id=?', (alert_id,)).fetchone()
        if row is None:
            raise KeyError(alert_id)
        return row['image'], row['media']

    def decide(self, alert_id, status, reviewer, reason, revision):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT status,revision FROM alerts WHERE id=?', (alert_id,)).fetchone()
            if row is None:
                raise KeyError(alert_id)
            if row['revision'] != revision:
                raise ReviewConflict('La fiche a changé. Recharger avant de décider.')
            if row['status'] == status:
                raise ReviewConflict('Ce statut est déjà enregistré.')
            next_revision = revision + 1
            db.execute('INSERT INTO decisions(alert_id,previous_status,status,reviewer,reason,timestamp,revision) '
                       'VALUES (?,?,?,?,?,?,?)',
                       (alert_id, row['status'], status, reviewer, reason, now(), next_revision))
            db.execute('UPDATE alerts SET status=?,revision=? WHERE id=?', (status, next_revision, alert_id))
        return self.get(alert_id)


def get_review_store():
    default = Path(__file__).resolve().parents[2] / 'artifacts/runtime/review.sqlite3'
    return ReviewStore(os.environ.get('EMBERWATCH_REVIEW_DB', str(default)))
