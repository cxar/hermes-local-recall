"""Real Hermes AIAgent -> loopback HTTP assertion endpoint. No reasoning or external credentials."""

import json
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from native import hermes, setup


class Probe(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        doc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = [m["content"] for m in doc["messages"] if m["role"] == "user"][-1]
        self.seen.append(
            (
                str(user),
                [
                    t["function"]["name"]
                    for t in doc.get("tools", [])
                    if "function" in t
                ],
            )
        )
        value = "PROBE_OK"
        header = dict(id="chatcmpl-local-1", model="probe", created=int(time.time()))
        if doc.get("stream"):
            body = b""
            for delta, stop in [
                ({"role": "assistant", "content": value}, None),
                ({}, "stop"),
            ]:
                body += (
                    b"data: "
                    + json.dumps(
                        dict(
                            **header,
                            object="chat.completion.chunk",
                            choices=[dict(index=0, delta=delta, finish_reason=stop)],
                        )
                    ).encode()
                    + b"\n\n"
                )
            body += b"data: [DONE]\n\n"
            kind = "text/event-stream"
        else:
            body = json.dumps(
                dict(
                    **header,
                    object="chat.completion",
                    choices=[
                        dict(
                            index=0,
                            message=dict(role="assistant", content=value),
                            finish_reason="stop",
                        )
                    ],
                )
            ).encode()
            kind = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


with (
    tempfile.TemporaryDirectory(prefix="recall-wire-") as tmp,
    ThreadingHTTPServer(("127.0.0.1", 0), Probe) as api,
):
    home = Path(tmp) / "fixture-home"
    env = setup(home)
    env.update(OPENAI_API_KEY="local-fixture-only", NO_PROXY="127.0.0.1,localhost")
    with (home / "config.yaml").open("a") as f:
        f.write(
            "auxiliary:\n  background_review:\n    enabled: false\n  session_title:\n    enabled: false\n"
        )
    threading.Thread(target=api.serve_forever, daemon=True).start()
    try:

        def ask(query):
            start = len(Probe.seen)
            code = f"""
from run_agent import AIAgent
from hermes_constants import get_hermes_home
assert str(get_hermes_home())=={str(home)!r}
a=AIAgent(provider='custom',api_mode='chat_completions',base_url='http://127.0.0.1:{api.server_port}/v1',api_key='local-fixture-only',model='probe',session_id='sandbox-{start}',platform='desktop',quiet_mode=True,skip_context_files=True,skip_background_review=True,enabled_toolsets=['memory'],max_iterations=2,run_budget_seconds=20)
try:
    reply=a.run_conversation({query!r});print(reply.get('final_response','')[:90]);assert a._memory_manager.flush_pending(8)
finally:
    a.shutdown_memory_provider();a.close()
"""
            args = [
                hermes(),
                "--run-module",
                "timeit",
                "-n",
                "1",
                "-r",
                "1",
                "-s",
                code,
                "pass",
            ]
            p = subprocess.run(
                args, env=env, cwd=tmp, text=True, capture_output=True, timeout=35
            )
            assert p.returncode == 0 and "PROBE_OK" in p.stdout, (
                p.returncode,
                p.stderr[-680:],
                p.stdout[:360],
            )
            hits = [(s, t) for s, t in Probe.seen[start:] if query in s]
            assert len(hits) == 1, len(hits)
            return hits[0]

        first, _ = ask(
            "Remember [Parcel desk]: The delivery desk is called JUNIPER_452."
        )
        assert "<memory-context>" not in first
        follow, tools = ask("What was the name of the parcel delivery desk?")
        assert "JUNIPER_452" in follow and "<memory-context>" in follow, follow[:360]
        assert {"recall_search", "recall_open"} <= set(tools), tools[:10]
        print(
            "Wire test: fresh Hermes agent received the indexed token in its model request, plus both tools."
        )
    finally:
        api.shutdown()
