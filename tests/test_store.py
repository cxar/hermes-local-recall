import concurrent.futures
import sqlite3
import tempfile
import unittest
from pathlib import Path

from recall_local.store import Store


class Storage(unittest.TestCase):
    def setUp(self):
        base = tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.root = Path(base.name) / "scope"
        self.s = Store(self.root)

    def test_reload_scope_date_role(self):
        key, reply = self.s.capture("a", "User said blue", "I suggested cyan", ts=100)
        loaded = Store(self.root).open(reply)
        self.assertEqual(loaded[0]["id"], key)
        self.assertEqual(loaded[0]["role"], "user")
        self.assertEqual(loaded[1]["role"], "assistant")
        self.assertEqual(loaded[1]["thread"], "a")
        self.assertEqual(loaded[0]["date"], "1970-01-01T00:01:40+00:00")
        self.assertFalse(Store(self.root.parent / "other").open(key))
        self.assertEqual(self.s.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)

    def test_no_save(self):
        for p in [
            "Don't remember",
            "SERVICE_REFRESH_TOKEN=fixture_only",
            "Do not put this in memory",
            "Please do not add this to your long term memory",
            "never put this in your memory",
            "This is not to be stored",
            "This should not be saved",
            "Do not write this down",
            "I would rather you did not save this",
            "[PRIVATE]",
            "[NO_MEMORY]",
            "delete this from your records",
            "I do not want this recorded",
            "Do not add this to memory",
            "Shouldn’t keep this",
            "Do not save",
            "please don’t ever store",
            "please avoid logging",
            "off the record",
            "No-save",
            "Never retain",
            "do NOT index",
            "keep this private",
            "[INTERNAL NOTIFICATION",
            "<memory-context>",
            "<think>",
            "bearer",
            "secret:",
            "/reset",
            "Do not sa\u200bve",
            "I do not want you to save",
        ]:
            self.assertEqual(
                self.s.capture("s", p + " FICTIVEMARKER", "echo FICTIVEMARKER"), [], p
            )
        self.assertFalse(
            self.s.capture("s", "ordinary question", "API key: FICTIVEMARKER")
        )
        self.assertEqual(self.s.stats()["messages"], 0)
        self.assertNotIn(b"FICTIVEMARKER", self.s.path.read_bytes())

    def test_replay_and_erasure(self):
        data = ("a", "Uncommon OLDJOINT phrase", "Echo OLDJOINT")
        key, reply = self.s.capture(*data, token="mid1")
        self.assertTrue(self.s.forget(reply))
        self.assertFalse(self.s.forget(reply))
        self.s.rebuild()
        new = Store(self.root)
        self.assertFalse(new.capture(*data, token="mid1"))
        self.assertFalse(new.open(key))
        self.assertNotIn(b"OLDJOINT", new.path.read_bytes())
        self.assertNotIn(b"oldjoint", new.path.read_bytes())

    def test_slots(self):
        first = self.s.capture("x", "Remember [Bike screen]: lap time", ts=11)[0]
        k = self.s.capture("y", "Correct [BIKE  screen]: distance", ts=13)[0]
        self.assertFalse(self.s.open(first))
        self.assertEqual(self.s.open(k)[0]["previous"], first)
        self.assertFalse(self.s.capture("x", "Update [bike screen]: old", ts=12))
        self.s.capture("y", "Forget [bike screen]", ts=14)
        self.assertFalse(self.s.open(k))
        self.assertFalse(self.s.capture("x", "Update [bike screen]: earlier", ts=12))
        self.assertTrue(self.s.capture("z", "Remember [bike screen]: restored", ts=15))

    def test_precise_revision(self):
        old, repli = self.s.capture("thread", "Port city", "Wrong answer", ts=101)
        with self.assertRaises(ValueError):
            self.s.capture("thread", "Earlier", replace=old, ts=100)
        self.assertTrue(self.s.open(old))
        self.assertFalse(
            self.s.capture("thread", "Do not store this", replace=old, ts=150)
        )
        new = self.s.capture(
            "other", "Correction to the port city", replace=old, ts=160
        )[0]
        self.assertEqual(self.s.open(new)[0]["previous"], old)
        self.assertFalse(self.s.open(repli))

    def test_concurrent_idempotency(self):
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            r = list(
                pool.map(
                    lambda x: Store(self.root).capture(
                        "s", "One decision", "One answer", token="key"
                    ),
                    range(20),
                )
            )
        self.assertTrue(all(k == r[0] for k in r))
        self.assertEqual(self.s.stats()["messages"], 2)
        with self.assertRaises(ValueError):
            self.s.capture("s", "Changed", token="key")
        self.assertEqual(self.s.forget_thread("s"), 1)
        self.assertEqual(self.s.stats()["messages"], 0)

    def test_whole_chat_opt_out(self):
        self.s.capture("s", "Do not save anything from this conversation", "Ok")
        new = Store(self.root)
        self.assertTrue(new.muted("s"))
        self.assertFalse(new.muted("x"))
        self.assertFalse(new.capture("s", "LATERPRIVATE", "echo LATERPRIVATE"))
        self.assertNotIn(b"LATERPRIVATE", self.s.path.read_bytes())
        self.assertTrue(new.capture("x", "Different chat"))

    def test_rollback(self):
        with self.assertRaises(sqlite3.IntegrityError):
            with self.s.db(True) as db:
                self.s.insert(db, "s", "k", "user", "Zara", 101)
                self.s.insert(db, "s", "k", "tool", "Zara", 101)
        self.assertEqual(self.s.stats()["messages"], 0)
        with self.s.db() as db:
            self.assertEqual(db.execute("select count(*) from lex").fetchone()[0], 0)

    def test_fail_closed(self):
        link = self.root.parent / "link"
        link.symlink_to(self.root)
        with self.assertRaises(PermissionError):
            Store(link)
        self.root.chmod(0o755)
        with self.assertRaises(PermissionError):
            Store(self.root)
