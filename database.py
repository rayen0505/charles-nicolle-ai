import sqlite3
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from uuid import uuid4


DB_PATH = Path(__file__).resolve().parent / "data" / "biomed_ai.sqlite3"


@contextmanager
def _connect():
    with closing(sqlite3.connect(DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as connection:
        connection.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL CHECK (length(trim(name)) > 0),
                age INTEGER NOT NULL CHECK (age >= 0)
            );

            CREATE TABLE IF NOT EXISTS deleted_patient_ids (id INTEGER PRIMARY KEY);

            CREATE TABLE IF NOT EXISTS examinations (
                id INTEGER PRIMARY KEY,
                patient_id INTEGER NOT NULL REFERENCES patients(id),
                date TEXT NOT NULL,
                report TEXT NOT NULL CHECK (length(trim(report)) > 0),
                status TEXT NOT NULL CHECK (status IN ('draft', 'approved')),
                image_path TEXT,
                workflow_id TEXT
            );
        """)
        columns = {column["name"] for column in connection.execute("PRAGMA table_info(examinations)")}
        if "image_path" not in columns:
            connection.execute("ALTER TABLE examinations ADD COLUMN image_path TEXT")
        if "workflow_id" not in columns:
            connection.execute("ALTER TABLE examinations ADD COLUMN workflow_id TEXT")
        connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS examination_workflow ON examinations(workflow_id)")


def add_patient(name, age):
    with _connect() as connection:
        cursor = connection.execute(
            """INSERT INTO patients (id, name, age)
               SELECT COALESCE(MAX(id), 0) + 1, ?, ? FROM (
                   SELECT id FROM patients UNION ALL SELECT id FROM deleted_patient_ids
               )""", (name.strip(), age)
        )
        return cursor.lastrowid


def delete_patient(patient_id):
    """Delete one patient's records and return whether any unshared files could not be removed."""
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        images = connection.execute(
            "SELECT DISTINCT image_path FROM examinations WHERE patient_id = ? AND image_path IS NOT NULL",
            (patient_id,),
        ).fetchall()
        connection.execute("DELETE FROM examinations WHERE patient_id = ?", (patient_id,))
        deleted = connection.execute("DELETE FROM patients WHERE id = ?", (patient_id,)).rowcount
        if deleted:
            # Session and checkpoint state use patient IDs. Do not reassign a deleted ID.
            connection.execute("INSERT INTO deleted_patient_ids (id) VALUES (?)", (patient_id,))

    if not images:
        return False
    root = DB_PATH.parent.resolve()
    cleanup_failed = False
    try:
        with _connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            in_use = {
                (root / row["image_path"]).resolve()
                for row in connection.execute("SELECT DISTINCT image_path FROM examinations WHERE image_path IS NOT NULL")
            }
            for image in images:
                try:
                    path = (root / image["image_path"]).resolve()
                    if path.parent == root / "xrays" and path not in in_use:
                        path.unlink(missing_ok=True)
                except (OSError, RuntimeError):
                    cleanup_failed = True
    except (OSError, RuntimeError, sqlite3.Error):
        cleanup_failed = True
    return cleanup_failed


def get_patients():
    with _connect() as connection:
        return connection.execute("SELECT id, name, age FROM patients ORDER BY id").fetchall()


def patient_exists(patient_id):
    with _connect() as connection:
        return connection.execute("SELECT 1 FROM patients WHERE id = ?", (patient_id,)).fetchone() is not None


def get_workflow_examination_id(patient_id, workflow_id):
    with _connect() as connection:
        return _workflow_examination_id(connection, patient_id, workflow_id)


def _workflow_examination_id(connection, patient_id, workflow_id):
    row = connection.execute(
        "SELECT id, patient_id FROM examinations WHERE workflow_id = ?", (workflow_id,)
    ).fetchone()
    if row is None:
        return None
    if row["patient_id"] != patient_id:
        raise sqlite3.IntegrityError("Workflow belongs to another patient.")
    return row["id"]


def examination_date_text(value):
    """Validate a date and return the canonical SQLite date string."""
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value)
        except ValueError:
            raise ValueError("Enter a valid examination date.") from None
    if type(value) is not date:
        raise ValueError("Enter a valid examination date.")
    if value > date.today():
        raise ValueError("Examination dates cannot be in the future.")
    return value.isoformat()


def update_examination_date(patient_id, examination_id, examination_date):
    value = examination_date_text(examination_date)
    with _connect() as connection:
        result = connection.execute(
            "UPDATE examinations SET date = ? WHERE patient_id = ? AND id = ?",
            (value, patient_id, examination_id),
        )
        return result.rowcount == 1


def save_examination(
    patient_id, report, status="draft", *, examination_date=None, image_bytes=None,
    image_path=None, workflow_id=None,
):
    examination_date = examination_date_text(date.today() if examination_date is None else examination_date)
    if image_bytes is not None:
        if image_path is not None:
            raise ValueError("Provide one X-ray image source.")
        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            suffix = ".png"
        elif image_bytes.startswith(b"\xff\xd8\xff"):
            suffix = ".jpg"
        else:
            raise ValueError("Upload a PNG or JPEG X-ray.")
        image_path = Path("xrays") / f"{uuid4().hex}{suffix}"

    saved_image = None
    try:
        with _connect() as connection:
            cursor = connection.execute(
                """INSERT INTO examinations (patient_id, date, report, status, image_path, workflow_id)
                   VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(workflow_id) DO NOTHING""",
                (patient_id, examination_date, report.strip(), status,
                 Path(image_path).as_posix() if image_path else None, workflow_id),
            )
            if cursor.rowcount == 0:
                return _workflow_examination_id(connection, patient_id, workflow_id)
            if image_bytes is not None:
                image_dir = DB_PATH.parent / image_path.parent
                image_dir.mkdir(parents=True, exist_ok=True)
                saved_image = DB_PATH.parent / image_path
                saved_image.write_bytes(image_bytes)
            elif image_path is not None and not (DB_PATH.parent / image_path).is_file():
                raise FileNotFoundError("The saved X-ray is no longer available.")
            return cursor.lastrowid
    except (OSError, sqlite3.Error):
        if saved_image is not None:
            saved_image.unlink(missing_ok=True)
        raise


def read_xray(image_path):
    return (DB_PATH.parent / image_path).read_bytes()


def get_patient_history(patient_id, *, approved_only=False):
    """Return a patient's examination rows, including drafts unless approved_only is set."""
    with _connect() as connection:
        return connection.execute(
            """SELECT id, patient_id, date, report, status, image_path
               FROM examinations WHERE patient_id = ? AND (NOT ? OR status = 'approved')
               ORDER BY date DESC, id DESC""",
            (patient_id, approved_only),
        ).fetchall()


def approve_examination(examination_id, report):
    with _connect() as connection:
        cursor = connection.execute(
            """UPDATE examinations SET report = ?, status = 'approved'
               WHERE id = ? AND status = 'draft'""",
            (report.strip(), examination_id),
        )
        return cursor.rowcount == 1
