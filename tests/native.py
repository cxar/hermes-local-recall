"""Two separate native launches. Never accepts an existing profile as input."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def setup(home):
    home.mkdir(mode=0o700, exist_ok=False)
    shutil.copytree(
        root / "recall_local",
        home / "plugins/recall_local",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (home / "config.yaml").write_text(
        "memory:\n  provider: recall_local\n  nudge_interval: 0\nplugins:\n  enabled: [recall_local]\nsecurity:\n  allow_lazy_installs: false\n"
    )
    cfg = home / "recall_local.json"
    cfg.write_text(
        json.dumps(
            dict(
                single_owner=True,
                capture=True,
                prefetch=True,
                python=sys.executable,
                weights=os.environ.get("RECALL_MODEL", str(root / ".local-model")),
            )
        )
    )
    cfg.chmod(0o600)
    return {
        "HOME": str(Path.home()),
        "HERMES_HOME": str(home),
        "TMPDIR": str(home.parent),
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HF_HUB_OFFLINE": "1",
        "NO_COLOR": "1",
        "UV_OFFLINE": "1",
        "PIP_NO_INDEX": "1",
        "HERMES_NO_UPDATE_CHECK": "1",
        "HERMES_NO_TELEMETRY": "1",
        "HERMES_DISABLE_TELEMETRY": "1",
    }


def hermes():
    path = shutil.which("hermes")
    assert path
    return path


def probe(phase):
    from types import SimpleNamespace

    from agent.agent_init_memory_provider import resolve_memory_provider
    from agent.memory_manager import MemoryManager
    from agent.turn_context import (
        _memory_turn_start_and_prefetch,
        compose_user_api_content,
    )
    from hermes_cli.config import load_config
    from hermes_constants import get_hermes_home
    from plugins.memory import find_provider_dir

    home = Path(os.environ["HERMES_HOME"])
    assert get_hermes_home() == home and home.name == "fixture-home"
    name = load_config()["memory"]["provider"]
    assert name == "recall_local"
    assert find_provider_dir(name) == home / "plugins" / name
    sid = "session-" + phase

    def manager(**extra):
        m = MemoryManager()
        p = resolve_memory_provider(name)
        assert p and p.name == name
        m.add_provider(p)
        settings = dict(
            platform="desktop", agent_context="primary", hermes_home=str(home)
        )
        settings.update(extra)
        m.initialize_all(sid, **settings)
        return m, p

    m, p = manager()
    assert p.idx and p.idx.bge
    assert {"recall_open", "recall_search"} == m.get_all_tool_names()

    def sync(u, a, author=None):
        m.sync_all(
            u,
            a,
            session_id=sid,
            messages=[
                {"role": "tool", "content": "NEVER_TOOL_193"},
                {"role": "user", "content": u, "api_content": "NEVER_SIDECAR_193"},
            ],
            turn_author=author,
        )
        assert m.flush_pending(timeout=8)

    def fetch(q):
        agent = SimpleNamespace(
            _memory_manager=m,
            session_id=sid,
            _user_turn_count=1,
            _emit_status=lambda *a: None,
        )
        ctx = _memory_turn_start_and_prefetch(agent, q, None, "")
        return compose_user_api_content(q, ctx, "") if ctx else ""

    def tool(name, **args):
        return json.loads(m.handle_tool_call(name, args))["results"]

    try:
        if phase == "seed":
            sync("Remember [Orion garden]: Plant the acorns in May.", "Noted")
            sync("Correct [Orion garden]: Plant the acorns in October.", "Noted")
            sync(
                "I bought a cobalt suitcase for the ferry.",
                "I suggested a green backpack.",
            )
            sync("Please do not store NEVER_PRIVATE_193", "Echo NEVER_PRIVATE_193")
            sync("Another speaker: NEVER_PEER_193", "Noted", {"id": "x"})
            sync("What about <memory-context>NEVER_FENCE_193", "done")
            assert p.idx.store.stats() == dict(
                messages=3, exchanges=2, embedded=3, retired=1
            ), p.idx.store.stats()
        else:
            assert p.idx.store.stats()["embedded"] == 3
            answer = fetch(
                "When did we decide to plant the acorns in the Orion garden?"
            )
            assert (
                "October" in answer
                and "May" not in answer
                and "<memory-context>" in answer
            ), answer[:470]
            assert "October" not in fetch("What color was my suitcase?")
            assert not fetch("ok") and not p.recall_status()
            h = tool("recall_search", query="cobalt suitcase")[0]
            assert h["role"] == "user"
            pair = tool("recall_open", id=h["id"])
            assert len(pair) == 2 and pair[1]["role"] == "assistant"
            assert "backpack" in pair[1]["text"] and h["thread"] == "session-seed"
            sync("Correct source " + h["id"] + ": I bought a red suitcase.", "Done")
            assert not tool("recall_open", id=h["id"])
            updated = tool("recall_search", query="red suitcase")[0]
            assert updated["previous"] == h["id"]
            sync("Forget source " + updated["id"], "Done")
            assert not tool("recall_open", id=updated["id"])
            sync("Forget [Orion garden]", "Done")
            assert not fetch("Orion garden acorns")
            assert p.idx.store.stats()["messages"] == 0
            for opts in [
                dict(agent_context="cron"),
                dict(platform="telegram", chat_id="x"),
                dict(agent_context="subagent"),
                dict(parent_session_id="x"),
                dict(platform="desktop", user_id="unbound"),
            ]:
                m2, p2 = manager(**opts)
                assert p2 is not p and p2.idx is None
                m2.sync_all("NO_PEER", "NO_PEER")
                m2.shutdown_all()
            assert p.idx.store.stats()["messages"] == 0
            m.on_turn_start(6, "Do not save this private message")
            assert "error" in json.loads(
                m.handle_tool_call("recall_search", {"query": "acorns"})
            )
            m.on_turn_start(7, "ordinary query")
            sync("Do not save this chat", "OK")
            sync("NEXT_MUTED_193", "echo")
            assert (
                not fetch("Orion garden acorns")
                and p.idx.store.stats()["messages"] == 0
            )
            assert not json.loads(
                m.handle_tool_call("recall_open", {"id": h["id"]})
            ).get("results")
            print(
                "Current turn reached real Hermes prompt builder; revision, both tools, deletion, non-owner isolation passed."
            )
        print(phase, p.idx.health, p.idx.store.stats())
        blob = p.idx.store.path.read_bytes()
        for marker in [
            b"NEVER_TOOL",
            b"NEVER_PRIVATE",
            b"NEVER_SIDECAR",
            b"NEVER_PEER",
            b"NEVER_FENCE",
            b"NEXT_MUTED_193",
        ]:
            assert marker not in blob
    finally:
        m.shutdown_all()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="recall-native-") as tmp:
        env = setup(Path(tmp) / "fixture-home")
        for phase in ("seed", "read"):
            code = f'import runpy;runpy.run_path({str(Path(__file__).resolve())!r})["probe"]({phase!r})'
            subprocess.run(
                [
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
                ],
                env=env,
                cwd=tmp,
                check=True,
                timeout=35,
            )
