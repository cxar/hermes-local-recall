"""Short-lived, offline CPU child. No Hermes imports, network, download or log files."""

import base64
import hashlib
import json
import select
import sqlite3
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

WEIGHTS = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
}


def main(weights, db):
    for name, h in WEIGHTS.items():
        with (weights / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != h:
                raise ValueError("wrong BGE artifact")
    tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
    tok.enable_truncation(max_length=384)
    tok.enable_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model = ort.InferenceSession(
        str(weights / "model.onnx"), opts, providers=["CPUExecutionProvider"]
    )

    def encode(texts):
        batch = tok.encode_batch(texts)
        inp = {
            name: np.asarray([getattr(t, k) for t in batch], dtype=np.int64)
            for name, k in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        a = model.run(None, inp)[0][:, 0, :]
        a = (a / np.linalg.norm(a, axis=1, keepdims=True)).astype("<f4")
        if a.shape != (len(texts), 384) or not np.isfinite(a).all():
            raise ValueError("invalid embedding")
        return a

    def rank(text):
        query = encode([text])[0]
        hits = []
        con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.4)
        try:
            cur = con.execute("SELECT n, vector FROM evidence WHERE vector IS NOT NULL")
            while rows := cur.fetchmany(4096):
                a = np.frombuffer(b"".join(r[1] for r in rows), dtype="<f4").reshape(
                    -1, 384
                )
                scores = a @ query
                hits.extend(
                    (rows[i][0], float(scores[i]))
                    for i in np.argsort(-scores, kind="stable")[:100]
                )
        finally:
            con.close()
        return sorted(hits, key=lambda p: -p[1])[:100]

    while select.select([sys.stdin], [], [], 45)[0]:
        line = sys.stdin.buffer.readline(2_000_000)
        if not line:
            break
        req = json.loads(line)
        if "query" in req:
            result = rank(req["query"])
        else:
            result = [
                base64.b64encode(v.tobytes()).decode("ascii")
                for v in encode(req["texts"])
            ]
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
        del req, line, result


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
