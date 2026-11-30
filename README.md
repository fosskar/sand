# sand

Semantic memory for AI agents. Local-first, MCP-native.

sand is a hard fork of [Sediment](https://github.com/rendro/sediment) by [rendro](https://github.com/rendro), rewritten around a single-file SQLite engine combining exact vector search, FTS5 BM25 keyword search, and a relationship graph in one lightweight binary.

## Why sand?

- **Single binary, single SQLite file, zero config** — no Docker, no Postgres, no Qdrant, no LanceDB compaction. Just `sand` and `~/.sand/sand.db`.
- **4-tool focused API** — `store`, `recall`, `list`, `forget`. That's it.
- **True hybrid recall** — exact cosine similarity unioned with SQLite FTS5 BM25 keyword search, project scoping, temporal decay, and 1-hop graph expansion.
- **100% local** — embeddings run on-device via Candle (SHA-256 verified weights, no API keys).

## Install

Releases contain static `musl` binaries for Linux (`x86_64` and `aarch64` — runs on any distribution including Alpine and NixOS, with no `glibc` version requirement) and prebuilt binaries for macOS (`aarch64` Apple Silicon and `x86_64`, accelerated via Apple's `Accelerate` framework):

```bash
curl -fsSL https://raw.githubusercontent.com/fosskar/sand/main/install.sh | sh
```

Build from source on any platform:

```bash
# From this repository
cargo install --git https://github.com/fosskar/sand

# From a checkout
cargo install --path .
```

With Nix, `nix run github:fosskar/sand` runs it, and `packages.<system>.sand` installs it.

## Differences from Sediment

- **Single-file SQLite storage (`~/.sand/sand.db`)**: Replaces LanceDB + `access.db` with one WAL-mode SQLite file storing vectors, FTS5 full-text indexes, the relationship graph, consolidation queue, and project IDs. Drops ~400 transitive crates (`lancedb`, `datafusion`, `arrow`, `tantivy`, `tokio`, `hf-hub`, `oniguruma`, `zstd`, `protoc`) and eliminates storage compaction (`sand compact`).
- **True hybrid union search**: FTS5 BM25 matches are unioned with exact cosine vector matches (across both items and chunks), so exact identifier, symbol, and error-code queries are never dropped when outside top vector hits.
- **Ranking & consolidation fixes**:
  - Age decay is measured from `created_at` (never reset on recall), keeping newer versions ranked above superseded ones.
  - Removed Sediment's access-frequency and trust bonuses, which caused earlier recalls to bias unrelated later queries.
  - Consolidation merges only notes with identical normalized text; similar notes with distinct facts are linked (`RELATED`) rather than deleted.
- **Better embedding support**: Defaults to **`mdbr-leaf-ir`** (`MongoDB/mdbr-leaf-ir`, 384-dim) for new databases while automatically using the model recorded in `meta` on existing databases; fixes CLS pooling for `bge-small-en-v1.5`, `bge-base-en-v1.5`, and Snowflake Arctic models; verifies SHA-256 hashes and mmaps verified weights zero-copy for fast `hook recall` cold starts.
- **Dynamic workspace switching (MCP `roots`)**: Automatically follows workspace changes via `roots/list` and `notifications/roots/list_changed`, falling back to the starting directory when a client does not advertise `roots`.
- **Zero marker directories**: Git repositories derive their project ID from the root commit hash on every start; non-git folders store a UUID in `sand.db`.
- **Portable JSONL `export` / `import`**: Back up, migrate from pre-SQLite releases, or re-embed your entire store when switching embedding models.
- **`sand hook recall`**: Automatic memory injection for Claude Code and Codex `UserPromptSubmit` hooks.

### Breaking Changes in 1.0.0 (vs. Sediment & sand <= 0.7)

`sand 1.0.0` intentionally breaks compatibility with the original [Sediment](https://github.com/rendro/sediment) (`0.5.1`) and pre-1.0 `sand` (`<= 0.7.0`):

- **Incompatible on-disk format (`~/.sand/sand.db`)**: Storage moved from a LanceDB directory + `access.db` (`~/.sand/data/` or `~/.sediment/data/`) to a single SQLite file at `~/.sand/sand.db`. Neither Sediment nor `sand <= 0.7` can read `sand.db`, and `sand 1.0` does not read `.lance` directories directly.
- **Removed pre-1.0 Sediment compatibility shims**:
  - Removed the `sediment` executable alias (use `sand` in MCP configs and hooks).
  - Removed `SEDIMENT_*` environment variable fallbacks (`SEDIMENT_DB`, `SEDIMENT_EMBEDDING_MODEL`, etc. — use `SAND_*`).
  - Removed the `~/.sediment/data` default directory fallback and `.sediment/config` project ID reader.
- **Removed `sand compact`**: SQLite reuses pages in place and updates FTS5 synchronously inside transactions, so manual or background fragment compaction is no longer needed.
- **Model metadata enforcement**: `sand.db` records which `SAND_EMBEDDING_MODEL` created its vectors and refuses to mix incompatible models on the same database without re-importing.

To bring memories into `sand 1.0` (or switch embedding models), use JSONL import/export:

```bash
sand export > backup.jsonl
SAND_DB=~/.sand/sand.db sand import backup.jsonl
```

## Setup

Add `sand` to your MCP client configuration:

### Claude Desktop / Claude Code / Cursor / Windsurf

```json
{
  "mcpServers": {
    "sand": {
      "command": "sand"
    }
  }
}
```

### VS Code (Copilot)

Add to `.vscode/mcp.json`:

```json
{
  "servers": {
    "sand": {
      "command": "sand"
    }
  }
}
```

### Zed

Add to `~/.config/zed/settings.json` (Linux) or `~/.zed/settings.json` (macOS):

```json
{
  "context_servers": {
    "sand": {
      "command": "sand",
      "args": []
    }
  }
}
```

## Harness integration

`sand hook recall` adds memories matching the first prompt of a session to the model context so recall does not depend on the model calling `recall`. It reads the `UserPromptSubmit` hook JSON of Claude Code and Codex on stdin (`prompt`, `cwd`, `session_id`) and prints a `<recalled_memories>` block with at most 3 notes whose pre-decay similarity is at least 0.5, or nothing.

For Claude Code (`~/.claude/settings.json`) or Codex (`~/.codex/hooks.json`):

```json
{
  "hooks": {
    "UserPromptSubmit": [
      { "hooks": [{ "type": "command", "command": "sand hook recall", "timeout": 10 }] }
    ]
  }
}
```

## Tools

| Tool | Parameters | Description |
|------|------------|-------------|
| `store` | `content`, `scope?`, `replace_id?` | Save content to memory |
| `recall` | `query`, `limit?` | Hybrid semantic + BM25 search |
| `list` | `limit?`, `scope?` | List stored items (newest first) |
| `forget` | `id` | Delete an item by ID |

## CLI

```bash
sand                              # Start MCP server
sand stats                        # Show database statistics
sand list                         # List stored items (newest first)
sand list --scope global          # List global items
sand store "some content"         # Store content
sand store -                      # Store content from stdin
sand recall "search query"        # Hybrid semantic + BM25 search
sand forget <id>                  # Delete an item by ID
sand export > backup.jsonl        # Export memories, graph edges, and projects
sand import backup.jsonl          # Import (and re-embed) from JSONL
sand hook recall                  # Print memories for a UserPromptSubmit hook
```

All commands (except `export`, which always writes JSONL) support `--json` for machine-readable output. `stats`, `list`, `forget`, and `export` run instantly without loading the embedding model.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SAND_DB` | `~/.sand/sand.db` | Override SQLite database path. Useful for ephemeral or isolated storage. |
| `SAND_EMBEDDING_MODEL` | `mdbr-leaf-ir` *(new DBs)* | Override embedding model (`mdbr-leaf-ir`, `all-MiniLM-L6-v2`, `snowflake-arctic-embed-xs`, `snowflake-arctic-embed-s`, `bge-small-en-v1.5`, `bge-base-en-v1.5`, `e5-small-v2`). When unset, existing databases automatically load the model recorded in their metadata. |

Example — use a throwaway database for a task:

```bash
SAND_DB=/tmp/task-xyz.db sand store "temporary context"
SAND_DB=/tmp/task-xyz.db sand recall "context"
```

The `--db` CLI flag takes the same value and overrides `SAND_DB` if both are set.

## Data Location

- Database (vectors, FTS5, graph, consolidation queue, project IDs): `~/.sand/sand.db`
- Cached embedding models: `~/.cache/sand/models/` (also reuses `~/.cache/huggingface/hub/` if already downloaded)

Everything runs locally. Your data never leaves your machine.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for build instructions and PR guidelines.

## License

[MIT](LICENSE)
