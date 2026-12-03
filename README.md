# sand

Semantic memory for AI agents. Local-first, MCP-native.

sand is based on [Sediment](https://github.com/rendro/sediment) by [rendro](https://github.com/rendro), who designed and wrote the program described below. This repository starts from Sediment 0.5.1 and is maintained independently; it is not affiliated with or endorsed by the original author.

Combines vector search, full-text search, and a relationship graph into a unified memory intelligence layer — all running locally as a single binary backed by a single SQLite file.

## Why sand?

- **Single binary, zero config** — no Docker, no Postgres, no Qdrant. Just `sand` and `~/.sand/sand.db`.
- **Fast local recall** — ~5ms in-process recall (~84ms CLI cold start) at 1K items, no network round-trips.
- **4-tool focused API** — `store`, `recall`, `list`, `forget`. That's it.
- **Works everywhere** — macOS (Intel + ARM) and static Linux (`x86_64` + `aarch64`). All data stays on your machine.

### Comparison

*(Upstream [sediment-benchmark](https://github.com/rendro/sediment-benchmark) measured by rendro on Sediment; see [Differences from Sediment](#differences-from-sediment) and [BENCHMARKS.md](BENCHMARKS.md) for how sand differs.)*

| | Sediment | ChromaDB | Mem0 | MCP Memory Svc |
|---|---|---|---|---|
| Install | Single binary | Python + pip | Docker + Postgres + Qdrant | Python + pip |
| Tools | 4 | API | 4 | 12 |
| R@1 | **50%** | 47% | 47% | 38% |
| Recency@1 | **100%** | 14% | 14% | 10% |
| Dedup | **99%** | 0% | 0% | 0% |
| Store p50 | 50ms | 692ms | 14ms | 2ms |

## Install

Releases contain static `musl` binaries for Linux (`x86_64` and `aarch64` — runs on any distribution including Alpine and NixOS) and binaries for macOS (`aarch64` and `x86_64`, accelerated via Apple `Accelerate`). The installer checks `SHA256SUMS` and installs `sand` into `~/.local/bin` (set `SAND_INSTALL_DIR` to change that):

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

With Nix, `nix run github:fosskar/sand` runs it, and the flake's `packages.<system>.sand` installs it.

The crates.io package `sediment-mcp` and the Homebrew formula `rendro/tap/sediment` install the original Sediment, not this repository.

## Setup

Add `sand` to your MCP client configuration:

### Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "sand": {
      "command": "sand"
    }
  }
}
```

### Claude Code

Add to `~/.claude/settings.json` (or run `claude mcp add --scope user sand -- sand`):

```json
{
  "mcpServers": {
    "sand": {
      "command": "sand"
    }
  }
}
```

### Cursor

Add to `.cursor/mcp.json` in your project:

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

Add to `.vscode/mcp.json` in your project:

```json
{
  "servers": {
    "sand": {
      "command": "sand"
    }
  }
}
```

### Windsurf

Add to `~/.codeium/windsurf/mcp_config.json`:

```json
{
  "mcpServers": {
    "sand": {
      "command": "sand"
    }
  }
}
```

### JetBrains IDEs

Go to **Settings > Tools > AI Assistant > MCP Servers**, click **+**, and add:

```json
{
  "sand": {
    "command": "sand"
  }
}
```

### Zed

Add to `~/.zed/settings.json` on macOS or `~/.config/zed/settings.json` on Linux:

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

`sand hook recall` adds the memories that match the first prompt of a session to the model context, so recall does not depend on the model calling the `recall` tool. It reads the `UserPromptSubmit` hook JSON of Claude Code and Codex on stdin (`prompt`, `cwd`, `session_id`) and prints a `<recalled_memories>` block with at most 3 notes whose similarity before decay scoring is at least 0.5, or nothing.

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

Harnesses without command hooks can run the same command from their own extension mechanism: pass the JSON above on stdin and add the output to the context.

## Tools

| Tool | Parameters | Description |
|------|------------|-------------|
| `store` | `content`, `scope?`, `replace_id?` | Save content to memory |
| `recall` | `query`, `limit?` | Hybrid semantic + BM25 search |
| `list` | `limit?`, `scope?` | List stored items |
| `forget` | `id` | Delete an item by ID |

## CLI

```bash
sand                              # Start stdio MCP server
sand serve                        # Start centralized HTTP + Streamable MCP server (127.0.0.1:7263)
sand stats                        # Show database statistics
sand list                         # List stored items
sand list --scope global          # List global items
sand store "some content"         # Store content
sand store -                      # Store content from stdin
sand recall "search query"        # Hybrid semantic + BM25 search
sand forget <id>                  # Delete an item by ID
sand export > backup.jsonl        # Export memories and graph edges
sand import backup.jsonl          # Import (and re-embed) from JSONL
sand hook recall                  # Print memories for a UserPromptSubmit hook
```

All commands (except `export`, which writes JSONL) support `--json` for machine-readable output.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SAND_DB` | `~/.sand/sand.db` | Override local database path. Useful for ephemeral or isolated storage. |
| `SAND_URL` | *(unset)* | Point `sand` (CLI, stdio MCP, and `sand hook recall`) at a centralized `sand serve` instance instead of local SQLite. |
| `SAND_TOKEN` | *(unset)* | Bearer token for `sand serve` (server and client). |
| `SAND_TOKEN_FILE` | *(unset)* | Path to a file containing the bearer token (server and client). |
| `SAND_LISTEN` | `127.0.0.1:7263` | Default listen address for `sand serve`. |
| `SAND_EMBEDDING_MODEL` | `mdbr-leaf-ir` | Override embedding model (`mdbr-leaf-ir`, `all-MiniLM-L6-v2`, `snowflake-arctic-embed-xs`, `snowflake-arctic-embed-s`, `bge-small-en-v1.5`, `bge-base-en-v1.5`, `e5-small-v2`). Changing models automatically re-embeds `sand.db` in place. |

Example — use a throwaway database for a task:

```bash
SAND_DB=/tmp/task-xyz.db sand store "temporary context"
SAND_DB=/tmp/task-xyz.db sand recall "context"
```

The `--db` and `--url` CLI flags override environment variables (`--url` > `--db` > `SAND_DB` > `SAND_URL` > `~/.sand/sand.db`).

### Centralized Server Mode (`sand serve`)

Local SQLite mode is the zero-config default. To share one memory store across multiple machines and agents:

```bash
# On the server (loopback behind Caddy/Tailscale/NetBird needs no token;
# non-loopback auto-generates ~/.sand/token with 0600 permissions unless SAND_TOKEN / --token-file / --no-auth is set)
sand serve --listen 127.0.0.1:7263

# On client machines (CLI, stdio MCP, and `sand hook recall` skip loading local model weights
# while still detecting git repository root commits locally)
export SAND_URL="https://sand.example.com"
export SAND_TOKEN_FILE="/run/secrets/sand-token"
```

`sand serve` exposes:
- `GET /health` — unauthenticated health probe
- `/v1/{store,recall,list,forget,stats,export,import}` — used transparently by `sand` clients when `SAND_URL` is set
- `POST /mcp` — stateless MCP Streamable HTTP endpoint (optional `?project=<id>` query parameter) for remote or sandboxed MCP clients without a local `sand` binary

## How It Works

### Single-File SQLite Engine

All local, embedded, zero config in `~/.sand/sand.db`:

- **Vector + FTS5 storage** — Raw `f32` embeddings with an in-memory SIMD cosine scan, paired with SQLite FTS5 (`porter unicode61`) kept in sync via triggers
- **Relationship graph** — `RELATED`, `SUPERSEDES`, and `CO_ACCESSED` edges and consolidation queue in the same transactional database

### Key Features

- **Ranking**: `(vector similarity + BM25 keyword boost) × 0.875 for cross-project notes × freshness`. Nothing else enters the score.
- **Memory decay**: Results re-ranked by age since creation (score halved at 30 days). Old memories rank lower but are never auto-deleted.
- **True hybrid search**: Exact vector similarity unioned with FTS5 BM25 hits so exact identifier and error-code matches are never dropped.
- **Project scoping**: Git repositories derive their project ID from the root commit hash with zero marker files; non-git directories act in global scope; MCP `roots` switches projects dynamically when workspaces change.
- **Relationship graph**: Recall expands results with 1-hop graph neighbors and co-access suggestions.
- **Background consolidation**: Exact normalized duplicates are merged; similar notes (`≥0.85` cosine) are linked via `RELATED` edges without losing distinct facts.
- **Type-aware chunking**: Intelligent splitting with structural context for markdown, code, JSON, YAML, and plain text.
- **Conflict detection**: Existing notes with `≥0.85` similarity are flagged on `store`.
- **Local embeddings**: `mdbr-leaf-ir` (`MongoDB/mdbr-leaf-ir`, 384-dim) via Candle with SHA-256 verified, memory-mapped weights — no API keys.
- **Auto-migration**: Changing `SAND_EMBEDDING_MODEL` (or upgrading the default model) atomically re-embeds `sand.db` in place.

### Security

- **Input bounds**: Content (1MB), queries (10KB), JSON-RPC lines (10MB).
- **Rate limiting**: 600 tool calls per minute.
- **SQL injection prevention**: Parameterized SQLite queries everywhere and sanitized FTS5 token quoting.
- **Cross-project access control**: `forget` and `replace_id` enforce project isolation; cross-project results are flagged.
- **Error sanitization**: Internal errors logged to stderr; only generic messages returned to MCP clients.

## Differences from Sediment

- **`0.6` – `0.7` (drop-in fork of Sediment `0.5.1`)**: Kept Sediment's LanceDB + `access.db` layout while fixing retrieval and consolidation bugs — removed access-frequency and trust bonuses so earlier recalls no longer bias unrelated queries (`48% → 52%` R@1), measured decay from `created_at` instead of resetting age on recall (`16% → 100%` repeat temporal accuracy), merged only identical text instead of deleting distinct facts at `0.95` cosine, derived git project IDs from the root commit (no `.sediment/` directories), and added `sand hook recall`.
- **`1.0` (single-file SQLite rewrite — breaking change)**: Replaced LanceDB + `access.db` with a single WAL-mode SQLite file (`~/.sand/sand.db`). Dropping LanceDB/Arrow/DataFusion/Tantivy/Tokio cut ~410 crates (`689 → 276`), eliminated `sand compact`, made writes atomic across vectors/FTS5/graph, unioned BM25 hits with vector search, and added `sand export` / `sand import`.
- **`1.1` (modern retrieval & zero-step upgrades)**: Switched the default model from `all-MiniLM-L6-v2` to `MongoDB/mdbr-leaf-ir` (+14 MTEB retrieval points at the same 384-dim size), added automatic in-place SQLite re-embedding when switching models, added MCP `roots` workspace switching, cut CLI cold starts via `.verified` SHA-256 stamps + `mmap`, and shipped static `musl` Linux + macOS binaries.
- **`1.2` (optional centralized server & Streamable HTTP MCP)**: Added `sand serve` (`/health`, `/v1/*`, and stateless `POST /mcp` with tiered bearer-token auth), `RemoteBackend` via `SAND_URL` (zero local model load on clients, offline-safe `sand hook recall`), and unified non-git directories as global scope everywhere.

**Why `sand >= 1.0` is not compatible with Sediment (or `sand <= 0.7`)**:
Storage moved from LanceDB directories (`~/.sediment/data` / `~/.sand/data`) to `~/.sand/sand.db`, and the pre-1.0 compatibility shims (`sediment` binary alias, `SEDIMENT_*` env vars, `.sediment/config` files, and `sand compact`) were removed.

## Performance

Benchmarked against 5 alternatives with 1,000 memories and 200 queries (Sediment baseline), plus local `sand 1.1` latency (~5ms in-process recall at 1K items, ~3–6ms model-free `stats`/`list`, ~84ms full CLI `store`/`recall` cold start). See [BENCHMARKS.md](BENCHMARKS.md) for full results and methodology.

| Metric | Sediment | ChromaDB | Mem0 |
|--------|----------|----------|------|
| R@1 | **50%** | 47% | 47% |
| MRR | **62%** | 61% | 61% |
| Recency@1 | **100%** | 14% | 14% |
| Dedup | **99%** | 0% | 0% |
| Store p50 | 50ms | 692ms | 14ms |
| Recall p50 | 103ms | 694ms | 8ms |

### Data Location

- Database (vectors, FTS5, graph, consolidation queue): `~/.sand/sand.db`
- Cached embedding models: `~/.cache/sand/models/` (reuses `~/.cache/huggingface/hub/` when present)

By default everything runs locally and your data never leaves your machine unless you point `SAND_URL` at your own `sand serve` instance.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for build instructions and PR guidelines.

## License

[MIT](LICENSE)
