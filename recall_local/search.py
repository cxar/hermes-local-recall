"""No ML libraries loaded into the application. Recheck live row ids after every lookup."""

import base64
import json
import math
import os
import re
import selectors
import subprocess
import threading
import time
from pathlib import Path

from .store import clean, stamp, veto

STOP = set(
    "a an and are as at be by can could did do does for from had has have he her him his how i in is it its me my of on or our she so that the their them they this to was we were what when where which who why will with would you your again tell remind remember about please should last know decided previously finally said say".split()
)


def terms(s):
    return list(
        dict.fromkeys(
            t
            for t in re.findall(r"\w+", clean(s).replace("_", " "))
            if t not in STOP and len(t) > 1
        )
    )[:48]


RECALL_CUE = re.compile(
    r"(?i)\b(my|mine|our|i|we|last|remember|previous\w*|earlier|prior|original\w*|chose|chosen|decid\w*|settled|preferr?\w*|you (?:said|told|suggested)|was|were|did|used to|remind|usually|again|changed|discuss\w*)\b"
)
IDENTIFIER = re.compile(r"\b(?:[a-zA-Z]+\d+[\w.-]*|\w+[_-]\w+)\b")


def relevant(query, words, text, sim, slot, has_vectors):
    # Dense neighbors always exist. Require independent lexical support for auto-injection.
    overlap = set(words) & set(terms(text))
    if not overlap:
        return False
    exact = any(clean(k) in clean(text) for k in IDENTIFIER.findall(query))
    if exact:
        return True
    coverage = len(overlap) / len(words)
    if sim >= 0.8 and (
        len(overlap) >= 2 or (coverage >= 0.5 and max(map(len, overlap)) >= 7)
    ):
        return True
    if not (slot or RECALL_CUE.search(query)):
        return False
    if sim >= 0.74 and len(overlap) >= 2:
        return True
    if coverage < 0.4:
        return False
    if not has_vectors:
        return len(overlap) >= 2 or (slot and coverage == 1)
    if len(overlap) == 1:
        return max(map(len, overlap)) >= 4 and sim >= 0.72
    return (
        sim >= 0.63
        or (len(overlap) >= 3 and coverage >= 0.6)
        or (slot and coverage >= 0.67)
    )


def bound(s):
    return s if len(s) <= 1120 else s[:800] + " ... " + s[-315:]


def excerpt(s, words, limit):
    if len(s) <= limit:
        return s
    pos = min((v for t in words if (v := s.lower().find(t)) >= 0), default=0)
    start = max(0, min(pos - limit // 4, len(s) - limit))
    return (
        ("…" if start else "")
        + s[start : start + limit]
        + ("…" if start + limit < len(s) else "")
    )


class BGE:
    """A per-instance pipe, not a server. Restart on demand after inactivity."""

    def __init__(self, store, python, weights):
        self.store = store
        self.py = Path(python)
        self.weights = Path(weights)
        self.proc = None
        self.lock = threading.Lock()
        if not self.py.is_absolute() or not self.weights.is_absolute():
            raise ValueError("Absolute paths required")

    def _close(self):
        p = self.proc
        self.proc = None
        if p:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=1)
            p.stdin.close()
            p.stdout.close()

    def close(self):
        with self.lock:
            self._close()

    def _start(self):
        if self.proc and self.proc.poll() is None:
            return
        self._close()
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.store.path.parent),
            "TMPDIR": str(self.store.path.parent),
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "2",
            "VECLIB_MAXIMUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        self.proc = subprocess.Popen(
            [
                str(self.py),
                "-I",
                "-B",
                "-u",
                str(Path(__file__).with_name("encoder.py")),
                str(self.weights),
                str(self.store.path),
            ],
            env=env,
            cwd=self.store.path.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

    def request(self, obj, budget=1.5):
        cutoff = time.monotonic() + budget
        if not self.lock.acquire(timeout=budget):
            raise TimeoutError("encoder busy")
        try:
            self._start()
            p = self.proc
            buf = memoryview(json.dumps(obj, ensure_ascii=False).encode() + b"\n")
            out = bytearray()
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdin, selectors.EVENT_WRITE)
                os.set_blocking(p.stdin.fileno(), False)
                while buf:
                    if not sel.select(max(0, cutoff - time.monotonic())):
                        raise TimeoutError("send timed out")
                    n = os.write(p.stdin.fileno(), buf[:4096])
                    buf = buf[n:]
                sel.unregister(p.stdin)
                sel.register(p.stdout, selectors.EVENT_READ)
                while not out.endswith(b"\n"):
                    if not sel.select(max(0, cutoff - time.monotonic())):
                        raise TimeoutError("encoder timed out")
                    part = os.read(p.stdout.fileno(), 65536)
                    if not part or len(out) > 1_000_000:
                        raise OSError("encoder unavailable")
                    out.extend(part)
            return json.loads(out)
        except Exception:
            self._close()
            raise
        finally:
            self.lock.release()


class Index:
    def __init__(self, store, embedder=None):
        self.store = store
        self.bge = embedder
        self.health = "pending" if embedder else "lexical-only"

    def fill(self, batches=1):
        if not self.bge:
            return 0
        count = 0
        for _ in range(batches):
            with self.store.db() as db:
                rows = db.execute(
                    "SELECT n,text FROM evidence WHERE vector IS NULL ORDER BY n DESC LIMIT 24"
                ).fetchall()
            if not rows:
                break
            try:
                data = self.bge.request(
                    {"texts": [bound(r[1]) for r in rows]}, budget=4
                )
                pairs = [
                    (base64.b64decode(v, validate=True), r[0])
                    for r, v in zip(rows, data, strict=True)
                ]
                if any(len(v) != 1536 for v, _ in pairs):
                    raise ValueError("bad vector")
            except (OSError, ValueError, TypeError, RuntimeError):
                self.health = "degraded"
                break
            # A deletion between embedding and commit cannot reintroduce an ID.
            with self.store.db(True) as db:
                c = db.executemany(
                    "UPDATE evidence SET vector=? WHERE n=? AND vector IS NULL", pairs
                )
                count += c.rowcount
            self.health = "hybrid"
        return count

    def search(self, query, limit=8, *, automatic=False, lexical=False):
        if (
            not isinstance(query, str)
            or not 0 < len(query.strip()) <= 2000
            or not 1 <= limit <= 20
        ):
            return []
        words = terms(query)
        if automatic and (not words or veto(query) or query.lstrip().startswith("/")):
            return []
        match = " OR ".join('"' + w + '"' for w in words)
        dense = {}
        with self.store.db() as db:
            lexical_ids = (
                [
                    x[0]
                    for x in db.execute(
                        "SELECT rowid FROM lex WHERE lex MATCH ? ORDER BY bm25(lex),rowid LIMIT 100",
                        (match,),
                    )
                ]
                if match
                else []
            )
            has_vectors = (
                db.execute(
                    "SELECT 1 FROM evidence WHERE vector IS NOT NULL LIMIT 1"
                ).fetchone()
                if self.bge and not lexical
                else False
            )
        if has_vectors:
            try:
                dense = {
                    n: float(score)
                    for n, score in self.bge.request({"query": query})
                    if math.isfinite(score)
                }
                self.health = "hybrid"
            except (OSError, ValueError, TypeError, RuntimeError):
                self.health = "degraded"
        ranks = {}
        for results in (lexical_ids, dense):
            for rank, n in enumerate(results):
                ranks[n] = ranks.get(n, 0) + 1 / (20 + rank)
        if not ranks:
            return []
        with self.store.db() as db:
            params = ",".join("?" * len(ranks))
            rows = db.execute(
                f"SELECT n,id,thread,turn,role,ts,text,slot,previous FROM evidence WHERE n IN ({params})",
                tuple(ranks),
            )
            scored = []
            for r in rows:
                n = r["n"]
                t = r["text"]
                score = ranks[n]
                sim = dense.get(n, 0)
                if automatic:
                    # Do not put old service credentials, permissions or configuration in automatic context.
                    if r["role"].startswith("imported_") and (
                        veto(t)
                        or re.search(
                            r"(?i)\b(?:supermemory|authoriz\w*|permissions?|approval|approv\w*|delegat\w*)\b",
                            t,
                        )
                    ):
                        continue
                    if not relevant(query, words, t, sim, bool(r["slot"]), bool(dense)):
                        continue
                    if r["role"] == "user":
                        score *= 1.16
                    if r["slot"]:
                        score *= 1.2
                    if (
                        re.search(
                            r"(?i)\b(actually|correction|instead|no longer|changed to)\b",
                            t,
                        )
                        and r["role"] == "user"
                    ):
                        score *= 1.1
                scored.append((score, r))
            out = []
            seen = set()
            threads = {}
            for score, r in sorted(
                scored, key=lambda s: (-s[0], -s[1]["ts"], s[1]["n"])
            ):
                if automatic and (
                    clean(r["text"]) in seen or threads.get(r["thread"], 0) >= 2
                ):
                    continue
                threads[r["thread"]] = threads.get(r["thread"], 0) + 1
                seen.add(clean(r["text"]))
                out.append(
                    dict(
                        id=r["id"],
                        thread=r["thread"],
                        date=stamp(r["ts"]),
                        role=r["role"],
                        passage=excerpt(r["text"], words, 360 if automatic else 740),
                        previous=r["previous"],
                    )
                )
                if len(out) >= limit:
                    break
        return out
