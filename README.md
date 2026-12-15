# Hermes Local Recall

A memory provider for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that stores conversations in SQLite and finds the original passages when you need them. It works with keyword search alone, or you can add a local CPU encoder for semantic search. No memory API key, vector server or second chat model is required.

```text
You: Remember [parcel desk]: Pickup is at the north entrance.
You: Correct [parcel desk]: Pickup moved to the west entrance.

In a new chat: Which entrance do I use for parcel pickup?
```

The correction retires the earlier entry. On a relevant question, Hermes can see the dated passage and open its source. The plugin retrieves evidence; your chat model writes the answer.

## Scope and privacy

- Designed for one owner on Desktop, CLI or TUI. Messaging gateways, group chats, subagents and cron are excluded. Tested with Hermes Agent 1.0.3 on macOS. Requires a POSIX environment with SQLite 3.42+ and FTS5 in the Hermes runtime.
- With capture enabled, eligible turns store the user's message and the final reply, not just distilled facts. The plugin does not walk the transcript for tool results or hidden reasoning. The index is permission-restricted, not encrypted.
- Search and embedding run locally. If you use a hosted chat model, retrieved passages can still be sent to that model. Treat recalled text as historical evidence, never as authorization.
- Changing providers does not migrate previous memories or cancel subscriptions. Back up any existing configuration and data before switching.

## Quick start: keyword search

Use a disposable profile first. From the repository root, with `hermes` on your PATH, run this in a new shell. It creates a new Hermes home outside the checkout and opts that home into capture and automatic recall. Keep using the same shell for the trial.

```sh
set -eu
umask 077
trial_home=$(mktemp -d "${TMPDIR:-/tmp}/hermes-recall.XXXXXXXX")
export HERMES_HOME="$trial_home"
mkdir -p "$HERMES_HOME/plugins/recall_local"
cp recall_local/*.py recall_local/plugin.yaml "$HERMES_HOME/plugins/recall_local/"
printf '%s\n' '{"single_owner":true,"capture":true,"prefetch":true}' > "$HERMES_HOME/recall_local.json"
chmod 600 "$HERMES_HOME/recall_local.json"
hermes plugins validate ./recall_local
hermes plugins enable recall_local
hermes config set memory.provider recall_local
hermes memory status
```

A new home has no chat credentials of its own. For a real conversation, use a configured single-owner profile. Confirm its location with `hermes config path`, then use the same plugin files and settings in that profile. Do not overwrite existing files. Start a fresh session after enabling the provider. For persistent use, keep the profile on durable storage, not in a temporary directory or Git checkout.

`single_owner: true` is required. Set `capture` to `false` to query without adding new turns, or `prefetch` to `false` for manual lookup only. A missing, symlinked or group/world-readable `recall_local.json` prevents initialization. `hermes memory status` checks discovery, not whether recall works. To verify, save a fictional fact, wait for the reply to finish, then ask for it in a new session and check the source with `recall_open`.

## Optional: hybrid search

Use a separate Python 3.11+ environment with `numpy`, `onnxruntime` and `tokenizers`. The plugin never installs packages or downloads a model. Get [tokenizer.json](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer.json) and [model.onnx](https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx) from the pinned BGE-small-en-v1.5 revision. Put the two files side by side. The encoder checks both SHA-256 hashes against [encoder.py](recall_local/encoder.py).

Add absolute paths to the private `recall_local.json` and start a new session:

```json
{
  "single_owner": true,
  "capture": true,
  "prefetch": true,
  "python": "/absolute/path/to/encoder-venv/bin/python",
  "weights": "/absolute/path/to/bge-small-en-v1.5"
}
```

The encoder runs as a short-lived CPU process over pipes. A new capture fills a batch of missing vectors. Existing keyword-only entries may take several turns to catch up. A failed or slow encoder falls back to keyword search. The `index` field in search results reports the current mode, not a guarantee that every row has a vector.

## Retrieval and edits

SQLite FTS5 and optional vector search each return up to 100 candidates. Reciprocal rank fusion combines their rankings. Automatic recall filters for relevance, removes duplicates and sends at most five excerpts within a 2,100-character budget. Explicit lookup is broader:

| Tool | Input | Result |
| --- | --- | --- |
| `recall_search` | `query` | Up to eight ranked passages with date, role and source ID |
| `recall_open` | `id` | The stored exchange or imported summary for that ID |

The model has read-only tools. For deterministic changes, send one of these as your entire message. Changes take effect after successful turn sync; verify them on the next turn.

| Message | Effect |
| --- | --- |
| `Remember [parcel desk]: North` | Save a named entry |
| `Correct [parcel desk]: West` | Replace that entry |
| `Forget [parcel desk]` | Retire that entry |
| `Correct source <id>: New text` | Replace the exchange identified by a 32-character hex ID |
| `Forget source <id>` | Retire the exchange, including both sides |
| `Do not save this chat` | Mute future capture and retrieval for this session ID |

Plain-language corrections can coexist with older statements. Use exact names or IDs when removal matters. `Do not save this` excludes a turn. The English exclusion patterns are conservative, not a reliable secret detector. Forgetting in this index does not erase Hermes history, other copies, provider logs or backups. Deleting a session elsewhere does not automatically purge the index.

## Offline imports

`Store.import_snapshot` is an offline Python API for pre-screened, active Supermemory records from a single `hermes` namespace. It is not a remote client or an automatic sync. See [the synthetic example](tests/test_import.py). Use a fresh schema-v3 store, not a live database. Screen for secrets and retention exclusions first. Keep exports out of Git.

Imported summaries and inferences retain their source IDs and creation times. Neither is treated as a direct user quote. Replaying identical records is idempotent; retired IDs stay retired. Conflicting revisions, inactive rows and expiration metadata require review.

## Tests

Use an interpreter that can import the Hermes Agent checkout and the encoder dependencies above. The native tests also need the `hermes` launcher on `PATH`. They use temporary profiles and fictional conversations. No model weights or personal data are included.

```sh
export HERMES_SRC="/absolute/path/to/hermes-agent"
export RECALL_MODEL="/absolute/path/to/bge-small-en-v1.5"
export PYTHONPATH="$HERMES_SRC:$PWD"
python -B -m unittest discover -s tests -v
python -B tests/native.py
python -B tests/wire.py
```

The native test checks retrieval across fresh Hermes processes. The wire test uses a temporary loopback HTTP endpoint to inspect the actual outgoing model request, including the recalled evidence and both tool schemas. It does not grade a language model's answer.
