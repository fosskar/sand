# sand

Semantic memory for AI agents. Local-first, MCP-native.

sand started as a fork of [Sediment](https://github.com/rendro/sediment) 0.5.1 by [rendro](https://github.com/rendro) and is maintained independently; it is not affiliated with or endorsed by the original author.

Combines vector search, full-text search, and a relationship graph into a unified memory intelligence layer — running as a single binary backed by a single SQLite file, locally out of the box or shared across agents and machines via `sand serve`.

## Why sand?

- **Single binary, local or shared** — zero-config `~/.sand/sand.db` by default, or `sand serve` + `SAND_URL` to share one warm embedder and store across agents and machines.
- **Fast recall** — ~5ms in-process recall (~17ms CLI against `sand serve`, ~84ms standalone CLI cold start) at 1K items.
- **4-tool focused API** — `store`, `recall`, `list`, `forget`. That's it.
- **Works everywhere** — macOS (Intel + ARM) and static Linux (`x86_64` + `aarch64`), stdio MCP and Streamable HTTP `/mcp`.

### Comparison

Evaluated on the 1,000-memory / 200-query / 50-temporal [sediment-benchmark](https://github.com/rendro/sediment-benchmark) suite (`sand 1.2` measured on Linux x86_64 with default `mdbr-leaf-ir`; `Sediment 0.4` and external systems measured by rendro on macOS M3 Max — see [BENCHMARKS.md](BENCHMARKS.md)):

| | sand 1.2 | Sediment 0.4 *(hist.)* | ChromaDB | Mem0 | MCP Memory Svc |
|---|---|---|---|---|---|
| Install | Single binary | Single binary | Python + pip | Docker + Postgres + Qdrant | Python + pip |
| Storage | Single SQLite file | LanceDB + SQLite | SQLite + HNSW | Postgres + Qdrant | ChromaDB |
| Tools | 4 | 4 | API | 4 | 12 |
| R@1 | **55.5%** | 50.0% | 47.0% | 47.0% | 38.0% |
| R@5 | **86.5%** | 77.5% | 78.5% | 78.5% | 66.0% |
| MRR | **69.5%** | 61.9% | 60.8% | 60.8% | 49.0% |
| Recency@1 | **100%** | **100%** | 14% | 14% | 10% |
| Dedup | Exact merge + graph link* | 99% (0.95 cosine) | 0% | 0% | 0% |
| Store p50 | **11.5ms** | 50ms | 692ms | 14ms | **2ms** |
| Recall p50 | 15.2ms | 103ms | 694ms | **8ms** | 10ms |

*\*Sediment merged notes above `0.95` cosine similarity, which also deleted distinct facts sharing phrasing (e.g. different numeric limits). `sand` merges only exact normalized text duplicates and links near-duplicates via `RELATED` graph edges.*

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

### Remote MCP (Streamable HTTP, no local binary)

For remote, web, or sandboxed MCP clients that cannot spawn a local `sand` binary, connect directly to a `sand serve` instance's `/mcp` endpoint (operates in global scope unless `?project=<git-root-commit>` is set on the URL):

```json
{
  "mcpServers": {
    "sand": {
      "type": "http",
      "url": "https://sand.example.com/mcp",
      "headers": {
        "Authorization": "Bearer <token>"
      }
    }
  }
}
```

*(On workstations where `sand` is installed, keeping `"command": "sand"` with `SAND_URL` set in your environment is preferred so `sand` can still detect local git repository root commits and run `sand hook recall`.)*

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
sand serve                        # Start HTTP + Streamable MCP server (default 127.0.0.1:7263)
sand serve --listen 0.0.0.0:7263  # Listen on LAN/all interfaces (auto-generates ~/.sand/token)
sand stats                        # Show database statistics
sand list                         # List stored items (project in git repo, global elsewhere)
sand list --scope global          # List global items
sand store "some content"         # Store content
sand store -                      # Store content from stdin
sand recall "search query"        # Hybrid semantic + BM25 search
sand forget <id>                  # Delete an item by ID
sand export > backup.jsonl        # Export memories and graph edges
sand import backup.jsonl          # Import (and re-embed) from JSONL
sand hook recall                  # Print memories for a UserPromptSubmit hook
```

All commands (except `export`, which writes JSONL, and `serve`) support `--json` for machine-readable output, plus global `--db <path>` and `--url <url>` flags.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SAND_DB` | `~/.sand/sand.db` | Override local database path. Useful for ephemeral or isolated storage. |
| `SAND_URL` | *(unset)* | Point `sand` (CLI, stdio MCP, and `sand hook recall`) at a `sand serve` instance instead of local SQLite. |
| `SAND_TOKEN` | *(unset)* | Bearer token for `sand serve` (server and client). |
| `SAND_TOKEN_FILE` | *(unset)* | Path to a file containing the bearer token (server `--token-file` and client). |
| `SAND_LISTEN` | `127.0.0.1:7263` | Default listen address for `sand serve` (overridden by `--listen`). |
| `SAND_EMBEDDING_MODEL` | `mdbr-leaf-ir` | Override embedding model (`mdbr-leaf-ir`, `all-MiniLM-L6-v2`, `snowflake-arctic-embed-xs`, `snowflake-arctic-embed-s`, `bge-small-en-v1.5`, `bge-base-en-v1.5`, `e5-small-v2`). Changing models automatically re-embeds `sand.db` in place. |

Target precedence: `--url` > `--db` > `SAND_DB` > `SAND_URL` > `~/.sand/sand.db` (so an explicit `SAND_DB=/tmp/task.db` override always stays isolated even when `SAND_URL` is exported in your shell):

```bash
SAND_DB=/tmp/task-xyz.db sand store "temporary context"
SAND_DB=/tmp/task-xyz.db sand recall "context"
```

## Centralized Server Mode (`sand serve`)

Local SQLite mode needs zero configuration and is the default. Running `sand serve` lets multiple concurrent agents (on one workstation or across desktop, laptop, and remote hosts) share one memory store and a single warm embedding model in RAM (~215 MB total instead of loading weights per agent).

### 1. Single machine (loopback)

Loopback binds (`127.0.0.1` / `::1`) require no token by default:

```bash
# Start the server (or run it as a systemd / launchd service)
sand serve

# Migrate existing local memories once (if switching from ~/.sand/sand.db)
sand --db ~/.sand/sand.db export | sand --url http://127.0.0.1:7263 import -

# Point CLI, stdio MCP, and `sand hook recall` at the server
export SAND_URL="http://127.0.0.1:7263"
```

### 2. Across machines (LAN, VPN, or reverse proxy)

- **Behind a reverse proxy or mesh VPN** (Caddy, nginx, Tailscale, NetBird): keep `sand serve` on `127.0.0.1:7263` and let the proxy terminate TLS; pass `SAND_TOKEN` or `--token-file` / `SAND_TOKEN_FILE` to enforce bearer auth even on loopback.
- **Direct non-loopback bind** (`sand serve --listen 0.0.0.0:7263`): if neither a token nor `--no-auth` is set, `sand serve` generates a random 256-bit token in `~/.sand/token` (`0600`) on first start and prints the client `SAND_URL` and `SAND_TOKEN` lines once to stderr.

On client machines:

```bash
export SAND_URL="https://sand.example.com"
export SAND_TOKEN_FILE="/run/secrets/sand-token" # or export SAND_TOKEN="..."
```

When `SAND_URL` is set:
- **Zero local model weights**: CLI commands, stdio MCP shims, and `sand hook recall` skip Candle completely (~7ms `list`, ~17ms `recall`).
- **Git project scoping still works**: Local `sand` resolves the repository's root commit hash on the client filesystem and passes `project_id` per request.
- **Offline-safe hooks**: `sand hook recall` uses a short 2s timeout and exits `0` silently if the server is unreachable (e.g., on an offline laptop).

### Server Endpoints

| Endpoint | Auth | Purpose |
|----------|------|---------|
| `GET /health` | None | Health and version check for uptime monitors |
| `POST /v1/{store,recall,list,forget}` | Bearer* | Per-project JSON operations used by `RemoteBackend` |
| `GET /v1/stats`, `GET /v1/export`, `POST /v1/import` | Bearer* | Statistics and streaming JSONL backup/restore |
| `POST /mcp` (`?project=<id>` optional) | Bearer* | Stateless MCP Streamable HTTP (`2025-03-26`) |

*\*Open on loopback unless a token is configured; required on non-loopback unless `--no-auth` is passed.*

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

- **Input bounds**: Content (1MB), queries (10KB), JSON-RPC payloads (10MB), JSONL imports (256MB).
- **Rate limiting**: 600 MCP tool calls per minute.
- **Bearer authentication (`sand serve`)**: Constant-time SHA-256 token verification, `0600` auto-generated token file on non-loopback binds, unauthenticated `/health`.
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

Evaluated on [sediment-benchmark](https://github.com/rendro/sediment-benchmark) (1,000 memories, 200 queries, 50 temporal sequences) plus microbenchmarks:

- **In-process recall (`recall_bench`)**: ~5.3ms at 1K items, ~9.3ms at 10K items (query embedding + hybrid search + graph expansion + decay).
- **MCP / `sand serve` RPC p50 (1K items)**: 11.5ms `store`, 15.2ms `recall` (14.6ms over `sand serve` HTTP).
- **CLI process wall-clock**: ~3.4ms `stats`, ~6.0ms `list` (~7ms against `sand serve`), ~17ms `recall` against `sand serve`, ~84ms standalone CLI cold start (includes model `mmap`).

| Metric | sand 1.2 | Sediment 0.4 *(hist.)* | ChromaDB | Mem0 |
|--------|----------|------------------------|----------|------|
| R@1 | **55.5%** | 50.0% | 47.0% | 47.0% |
| R@5 | **86.5%** | 77.5% | 78.5% | 78.5% |
| MRR | **69.5%** | 61.9% | 60.8% | 60.8% |
| nDCG@5 | **65.8%** | 58.7% | 59.9% | 59.9% |
| Recency@1 | **100%** | **100%** | 14% | 14% |
| Store p50 | **11.5ms** | 50ms | 692ms | 14ms |
| Recall p50 | 15.2ms | 103ms | 694ms | **8ms** |

See [BENCHMARKS.md](BENCHMARKS.md) for category breakdowns, multi-model latency, hardware details, and reproduction commands.

### Data Location

- Database (vectors, FTS5, graph, consolidation queue): `~/.sand/sand.db`
- Cached embedding models: `~/.cache/sand/models/` on Linux (`~/Library/Caches/sand/models/` on macOS; reuses HuggingFace cache when present)

By default everything runs locally and your data never leaves your machine unless you point `SAND_URL` at your own `sand serve` instance.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for build instructions and PR guidelines.

## License

[MIT](LICENSE)
