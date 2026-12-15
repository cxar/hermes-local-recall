import tempfile
import unittest
from pathlib import Path

from recall_local.search import Index
from recall_local.store import Store


class TestOrigin(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "child")
        self.item = dict(
            id="Z" * 22,
            memory="Adopted a dog named Marigold_13.",
            isStatic=True,
            isInference=False,
            isLatest=True,
            isForgotten=False,
            system={"createdAt": "2025-04-15T15:44:25.700+02:00"},
        )

    def test_snapshot(self):
        s = self.store
        items = [self.item, dict(self.item, id="j" * 22, isInference=True)]
        mapping = s.import_snapshot(items)
        self.assertEqual(mapping, s.import_snapshot(items))
        self.assertEqual(s.stats()["messages"], 2)
        first, second = mapping.values()
        original = s.open(first)[0]
        self.assertEqual(original["role"], "imported_memory")
        self.assertEqual(original["text"], self.item["memory"])
        self.assertEqual(original["date"], "2025-04-15T13:44:25+00:00")
        self.assertIn(":static:", original["thread"])
        self.assertEqual(s.open(second)[0]["role"], "imported_inference")
        self.assertEqual(len(Index(s).search("Marigold_13", automatic=True)), 1)
        self.assertTrue(s.forget(second))
        changed = s.capture("s", "A dog named Rosie", replace=first)[0]
        s.rebuild()
        self.assertEqual(list(s.import_snapshot(items).values()), [None, None])
        self.assertFalse(
            s.open(first) or s.open(second) or Index(s).search("Marigold_13")
        )
        self.assertEqual(s.open(changed)[0]["previous"], first)

    def test_fail_closed(self):
        for delta in (
            dict(isLatest=False),
            dict(isForgotten=True),
            dict(expiresAt="2027-01-01"),
            dict(memory=""),
            dict(id="bad"),
        ):
            with self.assertRaises(ValueError):
                self.store.import_snapshot(
                    [self.item, dict(dict(self.item, id="k" * 22), **delta)]
                )
            self.assertEqual(self.store.stats()["messages"], 0)
        self.store.import_snapshot([self.item])
        with self.assertRaises(ValueError):
            self.store.import_snapshot([dict(self.item, memory="changed")])
        self.assertEqual(self.store.stats()["messages"], 1)

    def test_historical_permission_not_injected(self):
        self.store.import_snapshot(
            [dict(self.item, memory="Approved Supermemory archive job JOB_223.")]
        )
        idx = Index(self.store)
        self.assertFalse(idx.search("JOB_223", automatic=True))
        self.assertEqual(len(idx.search("JOB_223")), 1)
