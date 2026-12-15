"""Local derived evidence, never the source of permissions. No network or third-party deps."""

import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

# A veto drops the entire exchange, including any echo in the reply. Not general DLP.
VETO = re.compile(r"""(?ix)
    \[\s*private\s*\]|\b(?:no[-_ ]?(?:memory|store|retention)|not\s+for\s+later|only\s+for\s+this\s+(?:chat|session))\b|
    \b(?:not|never|don['’]?t|shouldn['’]?t|mustn['’]?t|won['’]?t|donot)\b.{0,70}?\b(?:sav|stor|keep|kept|remember|retain|memor|log|writ|record|persist|archiv|index|cach|captur)|
    \b(?:do\s+not|don['’]?t|never|please\s+avoid|avoid|no|without|stop)\s+
    (?:(?:ever|want\s+you\s+to|want\s+this|to|you\s+to|please|keep\s+or)\s+){0,3}
    (?:sav|stor|keep|remember|retain|memor|log|record|persist|archiv|index|cach|captur)|
    \b(?:not\s+(?:for|in|to)\s+(?:your\s+)?memory|off[\s-]+the[\s-]+record|no[\s_-]?(?:save|log|memory)|forget\b|private\s+mode|incognito|this\s+is\s+private|between\s+us)\b|
    \b(?:delete|erase|remove|purge)\b.{0,58}\b(?:memor|record|history|conversation|chat|this|my\s+data)|
    \b(?:keep|leave)\b.{0,36}\b(?:private|out\s+of\s+(?:your\s+)?memory)\b|
    <\s*/?\s*(?:memory-context|supermemory-context|system|tool_result|local-recall|untrusted_tool_result|private|think|analysis)\b|
    \[(?:internal\s+notification|important:\s*\d*\s*background|system:|out-of-band|context\s+from\s+the\s+interrupted)|
    \b[A-Z][A-Z0-9_]*_(?:TOKEN|SECRET|KEY|PASSWORD|PASSWD)\s*=\s*\S|
    \b(?:password|passwd|passphrase|api[_ -]?key|secret|bearer|authorization|access[_ -]?token|session[_ -]?cookie|otp|pin|private[_ -]?key|verification\s+code)\b[\s:=]+\S|
    -----BEGIN\s+.*PRIVATE|\b(?:sk-|gh[pousr]_|xox[baprs]-)[\w-]{8,}|\[redacted\]|\b(?:\d[ -]?){13,19}\b|://[^\s/]+:[^\s/]+@|[?&](?:token|key|sig|signature|code)=
""")
SLOT = re.compile(
    r"(?is)^(?:remember|correct|update)\s+\[([\w .-]{1,64})\]\s*:\s*(\S.*)$"
)
FORGET = re.compile(r"(?i)^forget\s+\[([\w .-]{1,64})\][.!]?$")


def clean(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())


def veto(text):
    s = "".join(c for c in clean(text) if unicodedata.category(c) != "Cf")
    return bool(VETO.search(s)) or "\x00" in s


def digest(*args):
    return hashlib.sha256(
        json.dumps(args, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()[:32]


def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")


SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence(
    n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, thread TEXT NOT NULL,
    turn TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('user','assistant','imported_memory','imported_inference')),
    ts REAL NOT NULL, text TEXT NOT NULL, slot TEXT UNIQUE, previous TEXT,
    vector BLOB CHECK(vector IS NULL OR length(vector)=1536));
CREATE INDEX IF NOT EXISTS turn_idx ON evidence(turn);
CREATE INDEX IF NOT EXISTS thread_idx ON evidence(thread,ts);
CREATE TABLE IF NOT EXISTS retired(turn TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS muted(thread TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS slots(slot TEXT PRIMARY KEY,ts REAL NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS lex USING fts5(text,tokenize='unicode61 remove_diacritics 2');
INSERT INTO lex(lex,rank) VALUES('secure-delete',1);
CREATE TRIGGER IF NOT EXISTS idx_add AFTER INSERT ON evidence BEGIN
    INSERT INTO lex(rowid,text) VALUES(new.n,new.text); END;
CREATE TRIGGER IF NOT EXISTS idx_del AFTER DELETE ON evidence BEGIN
    DELETE FROM lex WHERE rowid=old.n; END;
PRAGMA user_version=3;
"""


class Store:
    def __init__(self, root):
        root = Path(root)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root / "recall.sqlite3"
        if (
            root.is_symlink()
            or self.path.is_symlink()
            or root.stat().st_uid != os.getuid()
            or root.stat().st_mode & 0o077
        ):
            raise PermissionError("Expected a private, non-symlinked recall directory")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if os.fstat(fd).st_nlink != 1 or os.fstat(fd).st_uid != os.getuid():
                raise PermissionError("Unsafe store")
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        if sqlite3.sqlite_version_info < (3, 42, 0):
            raise RuntimeError("SQLite >= 3.42 with FTS5 required")
        with self.db() as db:
            v = db.execute("PRAGMA user_version").fetchone()[0]
            if v == 0:
                db.executescript("BEGIN IMMEDIATE;" + SCHEMA + "COMMIT;")
            elif v == 1:
                legacy = SCHEMA.replace("user_version=3", "user_version=2")
                db.executescript("BEGIN IMMEDIATE;" + legacy + "COMMIT;")
            elif v not in (2, 3):
                raise RuntimeError("Unsupported recall schema")

    @contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.path, timeout=2, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA secure_delete=ON")
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        finally:
            db.close()

    @staticmethod
    def _remove(db, turn):
        db.execute("INSERT OR IGNORE INTO retired VALUES(?)", (turn,))
        db.execute("DELETE FROM evidence WHERE turn=?", (turn,))

    def muted(self, thread):
        with self.db() as db:
            return bool(
                db.execute(
                    "SELECT 1 FROM muted WHERE thread=?", (digest(thread),)
                ).fetchone()
            )

    def mute(self, thread):
        with self.db(True) as db:
            db.execute("INSERT OR IGNORE INTO muted VALUES(?)", (digest(thread),))

    def forget(self, source):
        with self.db(True) as db:
            r = db.execute("SELECT turn FROM evidence WHERE id=?", (source,)).fetchone()
            if not r:
                return False
            self._remove(db, r[0])
            return True

    def forget_thread(self, thread):
        with self.db(True) as db:
            turns = db.execute(
                "SELECT DISTINCT turn FROM evidence WHERE thread=?", (thread,)
            ).fetchall()
            for r in turns:
                self._remove(db, r[0])
            return len(turns)

    def capture(self, thread, user, assistant="", *, token=None, ts=None, replace=None):
        """Atomically admit, replace, or retire one exchange. Replay uses the original token."""
        user, assistant = user.strip(), assistant.strip()
        if not thread or not user:
            return []
        ts = time.time() if ts is None else float(ts)
        if not (0 <= ts < 253402300800):
            raise ValueError("invalid timestamp")
        turn = digest(thread, token if token is not None else [user, assistant])
        # Explicit conversation opt-out persists across new processes. No contact with the encoder.
        if re.search(
            r"(?:\b(?:this|whole|entire|rest of (?:the|this))\s+(?:thread|conversation|chat|session)\b|\bfrom now on\b)",
            clean(user),
        ) and veto(user):
            self.mute(thread)
            return []
        forget = FORGET.fullmatch(user)
        if forget:
            slot = digest(clean(forget[1]))
            with self.db(True) as db:
                r = db.execute(
                    "SELECT turn FROM evidence WHERE slot=? AND ts<=?", (slot, ts)
                ).fetchone()
                if r:
                    self._remove(db, r[0])
                db.execute(
                    "INSERT INTO slots VALUES(?,?) ON CONFLICT(slot) DO UPDATE SET ts=max(ts,excluded.ts)",
                    (slot, ts),
                )
            return []
        if (
            len(user) > 16000
            or len(assistant) > 24000
            or user.startswith("/")
            or veto(user)
            or veto(assistant)
        ):
            return []
        matched = SLOT.fullmatch(user)
        slot = digest(clean(matched[1])) if matched else None
        if matched:
            assistant = ""  # no duplicate fact from the confirmation
        with self.db(True) as db:
            if db.execute(
                "SELECT 1 FROM muted WHERE thread=?", (digest(thread),)
            ).fetchone():
                return []
            if db.execute("SELECT 1 FROM retired WHERE turn=?", (turn,)).fetchone():
                return []
            current = db.execute(
                "SELECT id,text FROM evidence WHERE turn=? ORDER BY n", (turn,)
            ).fetchall()
            if current:
                if [r["text"] for r in current] != [s for s in (user, assistant) if s]:
                    raise ValueError("source collision")
                return [r["id"] for r in current]
            if replace:
                prior = db.execute(
                    "SELECT * FROM evidence WHERE id=?", (replace,)
                ).fetchone()
                if not prior or prior["ts"] >= ts or (slot and prior["slot"] != slot):
                    raise ValueError("invalid replacement")
                slot = prior["slot"]
                self._remove(db, prior["turn"])
            if slot:
                last = db.execute(
                    "SELECT ts FROM slots WHERE slot=?", (slot,)
                ).fetchone()
                if last and last[0] >= ts:
                    if replace:
                        raise ValueError("stale revision")
                    return []
                old = db.execute(
                    "SELECT id,turn FROM evidence WHERE slot=?", (slot,)
                ).fetchone()
                if old:
                    replace = old[0]
                    self._remove(db, old[1])
                db.execute("INSERT OR REPLACE INTO slots VALUES(?,?)", (slot, ts))
            return [
                self.insert(
                    db,
                    thread,
                    turn,
                    role,
                    text,
                    ts,
                    slot if role == "user" else None,
                    replace,
                )
                for role, text in [("user", user), ("assistant", assistant)]
                if text
            ]

    @staticmethod
    def insert(db, thread, turn, role, text, ts, slot=None, previous=None):
        source = digest(turn, role)
        db.execute(
            "INSERT INTO evidence(id,thread,turn,role,ts,text,slot,previous) VALUES(?,?,?,?,?,?,?,?)",
            (source, thread, turn, role, ts, text, slot, previous),
        )
        return source

    def import_snapshot(self, records):
        """Local, pre-screened memory export only. Not a model tool or a transcript reader."""
        result = {}
        with self.db(True) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] != 3:
                raise ValueError("Use a fresh v3 store for a first migration")
            for item in records:
                if item["isLatest"] is not True or item["isForgotten"] is not False:
                    raise ValueError("Inactive source in snapshot")
                meta = item["system"]
                if any(
                    obj.get(k)
                    for obj in (item, meta, item.get("metadata") or {})
                    for k in (
                        "expiresAt",
                        "forgetAfter",
                        "deletedAt",
                        "forgottenAt",
                        "expires_at",
                    )
                ):
                    raise ValueError("Dated exclusion requires review")
                sid, text = item["id"], item["memory"]
                if not re.fullmatch(r"[A-Za-z0-9_-]{22}", sid) or sid in result:
                    raise ValueError("Invalid or repeated memory id")
                if not text.strip() or "\0" in text or len(text) > 16000:
                    raise ValueError("Invalid memory text")
                if not all(type(item[k]) is bool for k in ("isStatic", "isInference")):
                    raise ValueError("Missing provenance")
                dt = datetime.fromisoformat(meta["createdAt"])
                if dt.tzinfo is None or not 0 <= dt.timestamp() < 253402300800:
                    raise ValueError("Invalid source date")
                ts = dt.timestamp()
                role = (
                    "imported_inference" if item["isInference"] else "imported_memory"
                )
                kind = "static" if item["isStatic"] else "dynamic"
                thread = f"supermemory:hermes:{kind}:{sid}"
                turn = digest("supermemory", "hermes", sid)
                if db.execute("SELECT 1 FROM retired WHERE turn=?", (turn,)).fetchone():
                    result[sid] = None
                    continue
                old = db.execute(
                    "SELECT id,thread,role,ts,text FROM evidence WHERE turn=?", (turn,)
                ).fetchall()
                if old:
                    if len(old) != 1 or tuple(old[0]) != (
                        digest(turn, role),
                        thread,
                        role,
                        ts,
                        text,
                    ):
                        raise ValueError(
                            "Changed source requires explicit reconciliation"
                        )
                    result[sid] = old[0]["id"]
                else:
                    result[sid] = self.insert(db, thread, turn, role, text, ts)
        return result

    def open(self, source):
        with self.db() as db:
            rows = db.execute(
                "SELECT id,thread,role,ts,text,previous FROM evidence WHERE turn=(SELECT turn FROM evidence WHERE id=?) ORDER BY n",
                (source,),
            )
            return [dict(r, date=stamp(r["ts"])) for r in rows]

    def stats(self):
        with self.db() as db:
            return dict(
                db.execute(
                    "SELECT count(*) AS messages,count(distinct turn) AS exchanges,count(vector) AS embedded,(SELECT count(*) FROM retired) AS retired FROM evidence"
                ).fetchone()
            )

    def rebuild(self):
        with self.db(True) as db:
            db.execute("DELETE FROM lex")
            db.execute("INSERT INTO lex(rowid,text) SELECT n,text FROM evidence")
            db.execute("UPDATE evidence SET vector=NULL")
