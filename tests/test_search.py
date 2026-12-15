import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from recall_local.search import BGE, Index, terms
from recall_local.store import Store


class Search(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Store(Path(tmp.name) / "scope")
        self.e = BGE(
            self.s,
            os.environ.get("RECALL_PYTHON", sys.executable),
            os.environ.get(
                "RECALL_MODEL", Path(__file__).resolve().parents[1] / ".local-model"
            ),
        )
        self.addCleanup(self.e.close)
        self.i = Index(self.s, self.e)
        self.k = self.s.capture(
            "chat1", "My automobile is parked in the garage.", "You left it indoors."
        )[0]
        self.b = self.s.capture(
            "chat2", "The meeting code is H9_Oriole.", "See you at noon."
        )[0]

    def test_semantic_and_exact(self):
        t = time.perf_counter()
        self.assertEqual(self.i.fill(), 4)
        print("cold 4-row fill ms", round((time.perf_counter() - t) * 1000, 2))
        q = "Where is the car stored?"
        self.assertFalse(self.i.search(q, lexical=True))
        t = time.perf_counter()
        self.assertEqual(self.i.search(q)[0]["id"], self.k)
        print("warm search ms", round((time.perf_counter() - t) * 1000, 2))
        self.assertEqual(self.i.search("H9_Oriole", automatic=True)[0]["id"], self.b)
        self.assertFalse(
            self.i.search("Mesozoic shellfish paleontology", automatic=True)
        )
        self.assertFalse(self.i.search("thanks!", automatic=True))
        self.assertEqual(self.i.fill(), 0)
        self.s.capture("chat3", "A mandolin lives in the basement")
        self.assertEqual(self.i.fill(), 1)
        self.e.close()
        self.assertEqual(self.i.search(q)[0]["id"], self.k)

    def test_fallback(self):
        self.e.py = Path("/missing/python")
        self.assertEqual(self.i.fill(), 0)
        self.assertEqual(self.i.health, "degraded")
        self.assertEqual(self.i.search("H9_Oriole")[0]["id"], self.b)
        self.assertFalse(self.i.search('" * ;( OR -- '))
        self.assertFalse(self.i.search("Do not save H9_Oriole", automatic=True))

    def test_concurrent_forget(self):
        self.assertEqual(self.i.fill(), 4)
        fn = self.e.request

        def race(*args, **kwargs):
            hits = fn(*args, **kwargs)
            self.s.forget(self.b)
            return hits

        self.e.request = race
        self.assertFalse(any(r["id"] == self.b for r in self.i.search("H9_Oriole")))
        self.assertEqual(self.s.stats()["embedded"], 2)
        self.s.rebuild()
        self.assertEqual(self.s.stats()["embedded"], 0)
        self.assertFalse(self.s.open(self.b))
        self.assertFalse(self.i.search("Oriole"))

    def test_forget_during_encoding(self):
        fn = self.e.request

        def race(*args, **kwargs):
            hits = fn(*args, **kwargs)
            self.s.forget(self.b)
            return hits

        self.e.request = race
        self.assertEqual(self.i.fill(), 2)
        self.assertFalse(self.s.open(self.b))

    def test_timeout_falls_back(self):
        self.assertEqual(self.i.fill(), 4)

        def stalled(*args, **kwargs):
            raise TimeoutError("synthetic stall")

        self.e.request = stalled
        self.assertEqual(self.i.search("H9_Oriole", automatic=True)[0]["id"], self.b)
        self.assertEqual(self.i.health, "degraded")

    def test_bad_model_never_indexed(self):
        self.e.weights = self.s.path.parent
        self.assertEqual(self.i.fill(), 0)
        self.assertEqual(self.s.stats()["embedded"], 0)
        self.assertEqual(self.i.health, "degraded")

    def test_control(self):
        self.assertEqual(terms("The snake_case rank?"), ["snake", "case", "rank"])
        self.assertFalse(self.i.search("/private H9_Oriole", automatic=True))
        self.assertFalse(self.i.search("x" * 9000))
