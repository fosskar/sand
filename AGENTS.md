# AGENTS.md

Guidance for coding agents working in this repository.

## Principles

**Simple outside, smart inside.** Every change is measured against it.

- The model sees four MCP tools: `store`, `recall`, `list`, `forget`. A new capability works invisibly or lives in the CLI. It does not add a tool, or a parameter the model has to fill in.
- Notes have no fields for the user or the model to manage: no tags, titles, metadata or expiry dates.
- Local mode needs no configuration and is the default. A server is optional and off unless configured.
- Anything temporary names the version in which it is removed.
- sand delivers the memory and generic interfaces (MCP, CLI, `sand hook recall`). Wiring for one specific agent harness, such as config writers, extensions or home-manager modules, does not belong in this repository.

This repository is `sand` (github.com/fosskar/sand), originally forked from Sediment 0.5.1 by rendro. Starting with `1.0.0`, `sand` intentionally broke on-disk and CLI/env compatibility with Sediment (`sediment` binary, `SEDIMENT_*` variables, `.sediment/config`, and LanceDB `~/.sediment/data` / `~/.sand/data` stores) in favor of a single-file SQLite storage engine (`~/.sand/sand.db`).

## Build Commands

```bash
# Build
cargo build --release

# Run MCP server on stdio (default)
cargo run --release

# Run centralized HTTP + Streamable MCP server (default 127.0.0.1:7263)
cargo run --release -- serve

# Run with verbose logging
cargo run --release -- --verbose

# Run CLI commands
cargo run --release -- stats                    # Show database statistics
cargo run --release -- list                     # List stored items (newest first)
cargo run --release -- list --scope global      # List global items
cargo run --release -- store "some content"     # Store content
cargo run --release -- store -                  # Store from stdin
cargo run --release -- recall "search query"    # Hybrid semantic + BM25 search
cargo run --release -- forget <id>              # Delete an item
cargo run --release -- export > backup.jsonl    # Export items and edges as JSONL
cargo run --release -- import backup.jsonl      # Import & re-embed from JSONL
echo '{"prompt":"...","session_id":"s1"}' | cargo run --release -- hook recall  # UserPromptSubmit hook
cargo run --release -- --json list              # JSON output (any command)

# Run tests (offline tests run by default; ignored tests need the embedding model or git)
cargo test
SAND_DB=/tmp/sand-test.db cargo test -- --ignored
SAND_DB=/tmp/sand-test.db cargo test -- --include-ignored

# Install locally
cargo install --path .

# Nix
nix develop                          # Dev shell: cargo, rustc, clippy, rustfmt, rust-analyzer, sqlite, treefmt
nix fmt                              # Format with treefmt (rustfmt, nixfmt)
nix flake check                      # Run the CI checks locally
nix build .#                         # Build the package (runs the tests that work offline)
```

## CI

nixbot builds the flake `checks`: `package` (build plus the tests that run without network), `formatting` (treefmt) and `clippy` (`cargo clippy --all-targets -- -D warnings`). `nix/effects.nix` schedules a flake input update every day at 02:30. Pull requests are checked only by nixbot; the one GitHub workflow, `.github/workflows/release.yml`, builds releases.

## Releases

To release, bump `version` in `Cargo.toml` and `Cargo.lock` on `main`. After the checks pass on that push, the `release-tag` effect in `nix/effects.nix` creates the tag `v<version>` at the pushed commit through the GitHub API, unless the tag exists. The tag push starts `.github/workflows/release.yml`: it verifies the tag matches `Cargo.toml`, builds static `musl` Linux (`x86_64`, `aarch64`) and macOS (`aarch64`, `x86_64`) binaries, and publishes the GitHub release with generated notes, tarballs, and `SHA256SUMS`.

## Architecture

sand is a local semantic memory system for AI agents, running as an MCP (Model Context Protocol) server over stdio. It combines exact vector search, FTS5 BM25 keyword search, and a relationship graph inside a single SQLite file.

### Single-Database Storage (`~/.sand/sand.db`, rusqlite 0.43 bundled)

All tables live in one WAL-mode SQLite file:
- **`meta`** — Schema version, recorded `embedding_model` and `embedding_dim` (prevents mixing incompatible vector spaces)
- **`items`**, **`chunks`** — Content, project scope, creation timestamp, and packed little-endian `f32` `BLOB` embeddings (`ON DELETE CASCADE` cleans up chunks)
- **`items_fts`**, **`chunks_fts`** — SQLite FTS5 virtual tables (`porter unicode61`), kept atomically in sync via SQLite triggers
- **`graph_nodes`**, **`graph_edges`** — Property graph (`RELATED`, `SUPERSEDES`, `CO_ACCESSED` edges)
- **`consolidation_queue`** — Near-duplicate consolidation queue

### Core Components

- **`src/main.rs`** — `sand` executable entry point calling `sand::cli::run`
- **`src/cli.rs`** — CLI with subcommands (`serve`, `stats`, `list`, `store`, `recall`, `forget`, `export`, `import`, `hook recall`) and stdio MCP server startup
- **`src/server.rs`** — Synchronous `tiny_http` server (`sand serve`) exposing `/health`, `/v1/*` JSON/JSONL endpoints, and stateless MCP Streamable HTTP (`POST /mcp`, optional `?project=<id>`) with bearer token auth
- **`src/backend/`** — Synchronous `Backend` trait, `LocalBackend` (persistent `Database` with warm in-memory vector cache + optional `std::thread` background worker), and `RemoteBackend` (`ureq` HTTP client activated via `SAND_URL` / `--url`, loading zero model weights locally)
- **`src/lib.rs`** — Library root exposing public API, git project detection (`resolve_project`), and scope types
- **`src/db.rs`** — SQLite storage, in-memory SIMD dot-product vector cache (invalidated via `PRAGMA data_version`), FTS5 BM25 union hybrid search, and CRUD operations
- **`src/embedder.rs`** — Local embeddings via Candle 0.11 + `ureq` HTTPS model fetcher (SHA-256 verified with `.verified` mtime/size stamps + zero-copy `mmap` loading; reuses existing HuggingFace cache if present; Apple `Accelerate` enabled on macOS). Default model: `mdbr-leaf-ir` (384-dim); changing `SAND_EMBEDDING_MODEL` (or upgrading the default) atomically re-embeds `sand.db` in place
- **`src/chunker.rs`** — Type-aware content chunking (markdown, code, JSON, YAML, text) with contextual header/signature prefixes
- **`src/item.rs`** — Unified `Item`, `Chunk`, `SearchResult`, `StoreResult`, and `ConflictInfo` types
- **`src/graph.rs`** — SQLite graph store (`RELATED`, `SUPERSEDES`, `CO_ACCESSED` edges)
- **`src/consolidation.rs`** — Duplicate merging (exact normalized text) and similarity linking
- **`src/mcp/`** — Synchronous JSON-RPC 2.0 MCP server (`server.rs`, including dynamic workspace switching via `roots/list` and `notifications/roots/list_changed`), 4 tools (`tools.rs`), protocol types (`protocol.rs`)
- **`src/error.rs`** — `SandError` enum

### Data Flow

1. **Store**: Content → Embedder → SQLite transaction (`items` + `chunks` + FTS5 triggers) → Graph node → Conflict detection (exact cosine >= 0.85) → Consolidation queue → Consolidation (MCP server: background thread; CLI: synchronous batch when candidates were queued)
2. **Chunking**: Long content (>1000 chars) → Type-aware splitting → Chunks embedded with prepended structural context (markdown header path, function signature, JSON/YAML key path)
3. **Recall**: Query → Embedder → Exact cosine scan + FTS5 BM25 union (both items and chunks) → Cross-project penalty (0.875×) → Hyperbolic age decay (0.5 at 30 days) → Lazy graph backfill → 1-hop live graph expansion → Co-access suggestions → Background consolidation + co-access recording
4. **Consolidation**: Queue candidates → exact same normalized text in same project: merge (transfer edges, `SUPERSEDES` edge, delete duplicate) → otherwise: link (`RELATED` edge)

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SAND_DB` | `~/.sand/sand.db` | Override local SQLite database path. Also available as `--db` CLI flag. Useful for isolated storage: `SAND_DB=/tmp/task.db sand store "..."` |
| `SAND_URL` | *(unset)* | Connect CLI, stdio MCP, and `hook recall` to a remote `sand serve` URL instead of local SQLite. Also available as `--url` CLI flag. |
| `SAND_TOKEN` | *(unset)* | Bearer token for `sand serve` (server and client). |
| `SAND_TOKEN_FILE` | *(unset)* | Path to file containing the bearer token (server `--token-file` and client). |
| `SAND_LISTEN` | `127.0.0.1:7263` | Default listen address for `sand serve` (overridden by `--listen`). |
| `SAND_EMBEDDING_MODEL` | `mdbr-leaf-ir` | Override embedding model (changing models atomically re-embeds `sand.db` in place). Options: `mdbr-leaf-ir`, `all-MiniLM-L6-v2`, `snowflake-arctic-embed-xs`, `snowflake-arctic-embed-s`, `bge-small-en-v1.5`, `bge-base-en-v1.5` (768-dim), `e5-small-v2` |
| `SAND_FTS_BOOST_MAX`, `SAND_FTS_GAMMA` | `0.12`, `2.0` | Override the BM25 boost parameters (read only in builds with the `bench` feature) |

Target priority: `--url` > `--db` > `SAND_DB` > `SAND_URL` > default `~/.sand/sand.db`.

### Key Design Decisions

- **Single SQLite file (`~/.sand/sand.db`)**: Items, chunks, raw `f32` embeddings, FTS5 indexes, graph, and consolidation queue all live in one WAL-mode database with native parameterized queries and zero compaction overhead.
- **Optional centralized server (`sand serve` + `RemoteBackend`)**: Loopback binds (`127.0.0.1:7263`) work with zero auth out of the box; non-loopback binds auto-generate `<db_dir>/token` (`0600`) on first start unless `SAND_TOKEN`, `SAND_TOKEN_FILE`, or `--no-auth` is set. Clients with `SAND_URL` skip loading Candle locally, resolve git project IDs locally, and degrade gracefully with a 2s timeout in `sand hook recall`. Headless remote agents without the `sand` binary can also connect directly to `POST /mcp`.
- **Exact SIMD vector search + FTS5 union**: Cosine similarity is computed via unrolled dot products over an in-memory flat `Vec<f32>` cache (checked via `PRAGMA data_version` to detect external CLI writes). Top vector hits and top FTS5 BM25 hits are unioned so exact keyword/symbol matches are never dropped.
- **Lazy model loading**: `Database::open` loads no neural network; `stats`, `list`, `forget`, and `export` run in <1ms without touching Candle.
- **Automatic model migration**: `meta` records `embedding_model` and `embedding_dim`, and `Database::ensure_model` atomically re-embeds all items and chunks in place inside a single SQLite transaction whenever the active model changes (including across 384-dim and 768-dim models).
- **Correct pooling per model**: Mean pooling for `all-MiniLM-L6-v2`, `mdbr-leaf-ir` (plus Dense 384→768 + Matryoshka truncation to 384), and `e5-small-v2`; CLS pooling for `bge-small-en-v1.5` and `bge-base-en-v1.5`.
- **Project scoping** (`resolve_project` in `src/lib.rs`): Non-shallow git repositories derive their project ID from the root commit hash on every start (nothing written). Non-git directories operate in global scope (`None`).
- **Ranking**: `(cosine similarity + BM25 boost) × 0.875 for cross-project items × freshness` (hyperbolic decay from `created_at`, halved at 30 days).

## MCP Tools Reference

The 4-tool API is defined in `src/mcp/tools.rs`:

| Tool | Purpose |
|------|---------|
| `store` | Store content with optional scope (`project`/`global`) and `replace_id` |
| `recall` | Hybrid semantic + BM25 search with decay scoring and graph expansion |
| `list` | List items newest-first by scope (`project`/`global`/`all`) |
| `forget` | Delete item by ID (enforces project isolation) |

## Testing Notes

- Offline unit and integration tests run with `cargo test` (no network or model required).
- Ignored tests (`#[ignore]`) require either downloading the embedding model or running `git`. Always pass a temporary `SAND_DB=/tmp/sand-test.db` when running `--ignored` or `--include-ignored` by hand.
- Use `tempfile` for database tests so real `~/.sand/sand.db` data is never touched.
