"""SQLite storage. Each operation owns a short transaction and its connection."""

import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .demo import EXAMPLES


class NotFound(Exception):
    pass


class StaleTurn(Exception):
    pass


@dataclass(frozen=True)
class Revision:
    prompt_id: int
    last_id: int
    prompt: str


def _as_chat(row: sqlite3.Row) -> dict:
    return {**row, "pinned": bool(row["pinned"])}


def _summary(db: sqlite3.Connection, chat_id: int) -> dict:
    row = db.execute("SELECT * FROM conversations WHERE id = ?", (chat_id,)).fetchone()
    if row is None:
        raise NotFound
    return _as_chat(row)


def _append(db, chat_id, role, content, timestamp, status="complete"):
    db.execute(
        """INSERT INTO messages (conversation_id, role, content, created_at, status)
           VALUES (?, ?, ?, ?, ?)""",
        (chat_id, role, content, timestamp, status),
    )
    db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (timestamp, chat_id))


def _create(db, title, timestamp):
    return db.execute(
        "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
        (title, timestamp, timestamp),
    ).lastrowid


def _initialize_v1(db):
    db.execute("""CREATE TABLE conversations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""")
    db.execute("""CREATE TABLE messages (
        id INTEGER PRIMARY KEY,
        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        created_at TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('complete', 'stopped'))
    )""")
    db.execute("CREATE INDEX by_conversation ON messages(conversation_id, id)")
    now = datetime.now()
    for i, (title, days, lines) in enumerate(EXAMPLES):
        stamp = (now - timedelta(days=days, microseconds=i)).astimezone(UTC).isoformat()
        chat_id = _create(db, title, stamp)
        for n, content in enumerate(lines):
            _append(db, chat_id, "assistant" if n % 2 else "user", content, stamp)
    db.execute("PRAGMA user_version = 1")


def _check_last(db, chat_id, last_id):
    latest = db.execute("SELECT MAX(id) FROM messages WHERE conversation_id = ?", (chat_id,))
    if latest.fetchone()[0] != last_id:
        raise StaleTurn


def _revision(db, chat_id, replace_id, last_id, content):
    """Resolve an edit or regeneration to its prompt and immediate reply."""
    _check_last(db, chat_id, last_id)
    rows = db.execute(
        """SELECT id, role, content FROM messages
           WHERE conversation_id = ? AND id <= ? ORDER BY id DESC LIMIT 2""",
        (chat_id, replace_id),
    ).fetchall()
    if not rows or rows[0]["id"] != replace_id:
        raise StaleTurn
    target = rows[0]
    if target["role"] == "assistant":
        if len(rows) != 2 or rows[1]["role"] != "user":
            raise StaleTurn
        prompt, previous = rows[1], target["content"]
        content = prompt["content"]
    else:
        prompt, previous = target, None

    reply = db.execute(
        """SELECT id, role FROM messages WHERE conversation_id = ? AND id > ?
           ORDER BY id LIMIT 1""",
        (chat_id, prompt["id"]),
    ).fetchone()
    latest = reply is None or (reply["role"] == "assistant" and reply["id"] == last_id)
    return Revision(prompt["id"], last_id, content), previous, latest


def _fork(db, chat, before, stamp):
    new_id = _create(db, chat["title"][:73].rstrip() + " (fork)", stamp)
    db.execute(
        """INSERT INTO messages (conversation_id, role, content, created_at, status)
           SELECT ?, role, content, created_at, status FROM messages
           WHERE conversation_id = ? AND id < ? ORDER BY id""",
        (new_id, chat["id"], before),
    )
    return new_id


class Store:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                _initialize_v1(db)
            if version < 2:
                db.execute("ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
                db.execute("PRAGMA user_version = 2")

    def summaries(self, query: str = "") -> list[dict]:
        with self.connect() as db:
            # Literal substring matching, including non-ASCII case pairs and % or _.
            db.create_function("casefold", 1, str.casefold)
            rows = db.execute(
                """SELECT * FROM conversations AS c
                   WHERE :q = '' OR instr(casefold(c.title), :q) OR EXISTS (
                       SELECT 1 FROM messages AS m
                       WHERE m.conversation_id = c.id AND instr(casefold(m.content), :q)
                   )
                   ORDER BY pinned DESC, updated_at DESC, id DESC""",
                {"q": query.strip().casefold()},
            )
            return [_as_chat(row) for row in rows]

    def detail(self, chat_id: int) -> dict:
        with self.connect() as db:
            db.execute("BEGIN")
            chat = _summary(db, chat_id)
            rows = db.execute(
                """SELECT id, role, content, created_at, status FROM messages
                   WHERE conversation_id = ? ORDER BY id""",
                (chat_id,),
            )
            return {**chat, "messages": [dict(row) for row in rows]}

    def update(self, chat_id: int, *, title: str | None = None, pinned: bool | None = None) -> dict:
        with self.connect() as db:
            db.execute(
                """UPDATE conversations SET title = COALESCE(?, title),
                   pinned = COALESCE(?, pinned) WHERE id = ?""",
                (title, pinned, chat_id),
            )
            return _summary(db, chat_id)

    def delete(self, chat_id: int):
        with self.connect() as db:
            if not db.execute("DELETE FROM conversations WHERE id = ?", (chat_id,)).rowcount:
                raise NotFound

    def begin(self, chat_id: int | None, content: str, replace_id=None, last_id=None):
        stamp = datetime.now(UTC).isoformat()
        previous = revision = None
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if chat_id is None:
                title = " ".join(content.split())[:45].rstrip()
                chat_id = _create(db, title, stamp)
            else:
                chat = _summary(db, chat_id)
                if replace_id is not None:
                    revision, previous, latest = _revision(db, chat_id, replace_id, last_id, content)
                    content = revision.prompt
                    if not latest:
                        chat_id = _fork(db, chat, revision.prompt_id, stamp)
                        revision = None

            before = revision.prompt_id if revision else None
            rows = db.execute(
                """SELECT content FROM messages WHERE conversation_id = ? AND status = 'complete'
                   AND (? IS NULL OR id < ?) ORDER BY id DESC LIMIT 7""",
                (chat_id, before, before),
            ).fetchall()
            history = [row["content"] for row in reversed(rows)] + [content]
            if revision is None:
                _append(db, chat_id, "user", content, stamp)
            return _summary(db, chat_id), history, previous, revision

    def finish(self, chat_id: int, content: str, status: str, revision: Revision | None = None):
        # Keep the original pair until its replacement finishes successfully.
        if revision and status != "complete":
            return
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if revision:
                _check_last(db, chat_id, revision.last_id)
                db.execute(
                    "UPDATE messages SET content = ? WHERE conversation_id = ? AND id = ?",
                    (revision.prompt, chat_id, revision.prompt_id),
                )
            # Insert first so SQLite allocates a fresh ID for the next stale-write check.
            _append(db, chat_id, "assistant", content, datetime.now(UTC).isoformat(), status)
            if revision and revision.prompt_id != revision.last_id:
                db.execute(
                    "DELETE FROM messages WHERE conversation_id = ? AND id = ?",
                    (chat_id, revision.last_id),
                )
