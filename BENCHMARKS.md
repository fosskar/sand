# Benchmarks

This file has two parts:

- [sand 1.2 benchmarks](#sand-12-benchmarks): retrieval quality, temporal ranking, and latency measured on this repository's code, with the commands to repeat them.
- [Sediment comparison (historical)](#sediment-comparison-historical): retrieval quality and latency that rendro measured on Sediment 0.4.3 against five MCP memory systems in February 2026, kept for historical comparison.

## sand 1.2 benchmarks

Measured on AMD Ryzen 9 9955HX (16 cores, 32 threads), 91 GB RAM, NixOS x86_64. Release build (`cargo build --release`), default model `mdbr-leaf-ir`, model files cached with `.verified` stamps present.

### Retrieval quality & MCP latency (`sediment-benchmark`)

Evaluated on 2026-12-03 against the upstream [sediment-benchmark](https://github.com/rendro/sediment-benchmark) dataset (1,000 developer memories across 6 categories, 200 ground-truth queries, and 50 temporal update sequences, built with `--features bench` so backdated `created_at` timestamps are honored in the temporal phase):

| Metric | sand 1.2 (`mdbr-leaf-ir`) | Sediment 0.4.3 *(historical, M3 Max)* |
|--------|---------------------------|---------------------------------------|
| Recall@1 | **55.5%** | 50.0% |
| Recall@5 | **86.5%** | 77.5% |
| MRR | **69.5%** | 61.9% |
| nDCG@5 | **65.8%** | 58.7% |
| Recency@1 | **100.0%** | **100.0%** |
| Recency@3 | **100.0%** | **100.0%** |
| Temporal MRR | **100.0%** (mean rank 1.00) | **100.0%** (mean rank 1.00) |
| Stdio MCP `store` (p50 / p95 / p99) | **11.5 ms** / 16.1 ms / 26.8 ms | 50 ms / 63 ms / 65 ms |
| Stdio MCP `recall` (p50 / p95 / p99) | **15.2 ms** / 19.3 ms / 22.0 ms | 103 ms / 110 ms / 124 ms |
| `sand serve` HTTP `store` (p50 / p95) | **14.5 ms** / 66.3 ms | — |
| `sand serve` HTTP `recall` (p50 / p95) | **14.6 ms** / 19.7 ms | — |

*(Of the 1,000 benchmark memories, 2 are exact normalized duplicates merged automatically by `sand`, leaving 998 distinct items stored; unlike Sediment, `sand` links near-duplicates via `RELATED` graph edges rather than deleting notes above `0.95` cosine similarity.)*

#### Category breakdown (`sand 1.2` vs historical baselines)

| Category | sand 1.2 R@5 | Sediment R@5 | Chroma/Mem0 R@5 | sand 1.2 MRR | Sediment MRR | Chroma/Mem0 MRR |
|----------|--------------|--------------|-----------------|--------------|--------------|-----------------|
| `architecture` | **85.7%** | 82.9% | 71.4% | **72.0%** | 66.8% | 55.8% |
| `code_patterns` | **94.3%** | 88.6% | 88.6% | **78.2%** | 70.4% | 71.1% |
| `cross_project` | **81.2%** | 65.6% | 68.8% | **66.0%** | 50.7% | 47.1% |
| `project_facts` | **81.8%** | 60.6% | 75.8% | **63.4%** | 51.6% | 59.2% |
| `troubleshooting` | **90.6%** | 78.1% | 81.2% | **72.0%** | 63.2% | 62.8% |
| `user_preferences` | 84.8% | **87.9%** | 84.9% | 64.3% | 67.6% | **67.9%** |

### CLI process time

The store held 1,000 synthetic one-sentence developer notes (10 services × 10 fact templates with varying numbers, such as "The auth-service uses a rate limit of 3 requests per minute"), written as JSONL and loaded with `sand import`. Each command ran 2 times to warm up, then 30 times (`stats`, `list`) or 20 times (others); times are wall clock for the whole process.

| Command | Loads model | Median | p95 |
|---------|-------------|--------|-----|
| `sand stats` | no | 3.4 ms | 4.0 ms |
| `sand list --scope all` (20 items) | no | 6.0 ms | 6.6 ms |
| `sand --json list --scope all` | no | 5.8 ms | 7.0 ms |
| `sand recall "what rate limit does the auth service use"` | yes | 84.2 ms | 95.8 ms |
| `sand store "<note>"` (same note every run, so each run after the first also merges one duplicate) | yes | 84.3 ms | 86.5 ms |
| `sand hook recall` (new `session_id` per run) | yes | 85.8 ms | 102.6 ms |
| `sand import` of 1,000 notes (single run) | yes | 7.1 s | |

### In-process recall

`benches/recall_bench.rs` seeds 100, 1,000, and 10,000 items (short notes, markdown, and code) with random `RELATED` edges, then runs `recall_pipeline` with the model already loaded; the query embedding is included. Criterion mean estimate over 20 samples:

| Items | Graph off | Graph on |
|-------|-----------|----------|
| 100 | 5.0 ms | 5.1 ms |
| 1,000 | 5.1 ms | 5.3 ms |
| 10,000 | 9.2 ms | 9.3 ms |

"Graph on" adds graph backfill, 1-hop expansion, co-access suggestions, and decay scoring. The table was measured with `RAYON_NUM_THREADS=4`, the value the `sand` binary sets on hosts with more than 4 CPUs; the bench binary does not set it. With Rayon's default pool (32 threads here), the 100-item case took 20.6 ms (graph off) and 23.1 ms (graph on).

### Embedding models

Each model got its own copy of the 1,000-note store, originally embedded with `mdbr-leaf-ir`. The first `recall` with `SAND_EMBEDDING_MODEL` set re-embeds all notes in place and then answers the query (single run); the warm median is over 15 runs after that.

| Model | Dim | First recall (re-embeds 1,000 notes) | Warm `recall` median | p95 |
|-------|-----|--------------------------------------|----------------------|-----|
| `mdbr-leaf-ir` | 384 | no re-embed needed | 82.8 ms | 90.4 ms |
| `all-MiniLM-L6-v2` | 384 | 2.4 s | 75.6 ms | 80.7 ms |
| `snowflake-arctic-embed-xs` | 384 | 2.6 s | 78.9 ms | 82.6 ms |
| `snowflake-arctic-embed-s` | 384 | 5.2 s | 110.4 ms | 112.2 ms |
| `bge-small-en-v1.5` | 384 | 5.1 s | 110.8 ms | 115.2 ms |
| `bge-base-en-v1.5` | 768 | 16.6 s | 272.5 ms | 276.6 ms |
| `e5-small-v2` | 384 | 5.5 s | 107.6 ms | 109.9 ms |

After the switch, `meta` in each copy named the new model and dimension, and all 1,000 vectors had the new size (3,072 bytes for `bge-base-en-v1.5`, 1,536 bytes for `all-MiniLM-L6-v2`).

### Repeating the measurements

```bash
nix develop
cargo build --release
export SAND_DB=/tmp/sand-bench/bench.db   # never your real ~/.sand/sand.db
sand import notes.jsonl                    # lines like {"type":"item","id":"<uuid>","content":"...","created_at":<unix>}
sand stats; sand list --scope all; sand recall "..."
SAND_EMBEDDING_MODEL=bge-base-en-v1.5 sand recall "..."   # re-embeds in place
RAYON_NUM_THREADS=4 cargo bench --bench recall_bench
```

## Sediment comparison (historical)

rendro measured everything below on Sediment with [sediment-benchmark](https://github.com/rendro/sediment-benchmark) in February 2026 (Sediment 0.4.3, and the multi-model build after it for the model comparison): 1,000 developer memories and 200 search queries. Sediment stored vectors in LanceDB, used `all-MiniLM-L6-v2` by default, and ranked with an access-frequency factor and a trust bonus.

The numbers below were measured on Sediment 0.4.3, before sand's storage, ranking, and model changes:

- sand ranks without the access-frequency factor and the trust bonus. On the same benchmark during sand 0.7.0 development (still LanceDB and `all-MiniLM-L6-v2`), removing the access-frequency factor raised R@1 from 48.0% to 51.0%, and removing the trust bonus raised it to 52.0%.
- sand merges only notes with the same normalized text and links similar ones, so the consolidation numbers do not apply to it.
- sand 1.0.0 replaced LanceDB with SQLite, and BM25 hits are now unioned with the vector candidates instead of only re-ranking them; sand 1.1.0 changed the default model to `mdbr-leaf-ir`.

### Results

Measured on Apple M3 Max, 36GB RAM.

| Metric | Sediment | ChromaDB | Mem0 | MCP Memory Service | MCP Server Memory | Basic Memory |
|--------|----------|----------|------|--------------------|--------------------|-------------|
| Recall@1 | **50.0%** | 47.0% | 47.0% | 38.0% | 1.0% | 9.0% |
| Recall@5 | 77.5% | **78.5%** | **78.5%** | 66.0% | 2.0% | 11.5% |
| MRR | **61.9%** | 60.8% | 60.8% | 49.0% | 1.5% | 10.2% |
| nDCG@5 | 58.7% | **59.9%** | **59.9%** | 47.8% | 1.6% | 10.4% |
| Recency@1 | **100%** | 14% | 14% | 10% | 0% | 0% |
| Consolidation | **99%** | 0% | 0% | 0% | 0% | 0% |
| Store p50 | 50ms | 692ms | 14ms | **2ms** | **2ms** | 49ms |
| Recall p50 | 103ms | 694ms | **8ms** | 10ms | **2ms** | 28ms |

MCP Server Memory and Basic Memory use keyword/entity matching rather than vector search, which explains their low retrieval scores on semantic queries.

### Key takeaways

- **Retrieval quality**: Best R@1 (50.0%) and MRR (61.9%) among all systems — top result is correct more often than alternatives
- **Temporal correctness**: 100% Recency@1 — updated memories always rank first. Best competitor: 14%
- **Deduplication**: 99% consolidation rate — near-duplicates auto-merged. All others: 0%
- **Latency**: 14x faster store than ChromaDB (50ms vs 692ms). All operations local, no network

### Embedding model comparison

Sediment supported multiple embedding models via the `SEDIMENT_EMBEDDING_MODEL` environment variable (`SAND_EMBEDDING_MODEL` in sand). All models achieve 100% temporal correctness and 99% dedup consolidation.

| Metric | all-MiniLM-L6-v2 (default) | bge-base-en-v1.5 | bge-small-en-v1.5 | e5-small-v2 |
|--------|---------------------------|-------------------|-------------------|-------------|
| Dimensions | 384 | 768 | 384 | 384 |
| Recall@1 | 50.0% | **50.5%** | 46.5% | 42.0% |
| Recall@5 | **77.5%** | 76.0% | 75.0% | 68.0% |
| MRR | 61.9% | **62.0%** | 58.4% | 53.5% |
| nDCG@5 | **58.7%** | 57.6% | 55.5% | 51.1% |
| Store p50 | **50ms** | 92ms | 64ms | 63ms |
| Recall p50 | **103ms** | 149ms | 120ms | 118ms |

all-MiniLM-L6-v2 was Sediment's default: essentially tied with bge-base-en-v1.5 on quality but ~2x faster due to smaller dimensions (384 vs 768).

### Category breakdown

#### Recall@5 by category

| Category | Sediment | ChromaDB | Mem0 |
|----------|----------|----------|------|
| `architecture` | **82.9%** | 71.4% | 71.4% |
| `code_patterns` | **88.6%** | **88.6%** | **88.6%** |
| `cross_project` | 65.6% | **68.8%** | **68.8%** |
| `project_facts` | 60.6% | **75.8%** | **75.8%** |
| `troubleshooting` | 78.1% | **81.2%** | **81.2%** |
| `user_preferences` | **87.9%** | 84.9% | 84.9% |

#### MRR by category

| Category | Sediment | ChromaDB | Mem0 |
|----------|----------|----------|------|
| `architecture` | **66.8%** | 55.8% | 55.8% |
| `code_patterns` | 70.4% | **71.1%** | **71.1%** |
| `cross_project` | **50.7%** | 47.1% | 47.1% |
| `project_facts` | 51.6% | **59.2%** | **59.2%** |
| `troubleshooting` | **63.2%** | 62.8% | 62.8% |
| `user_preferences` | 67.6% | **67.9%** | **67.9%** |

### Temporal correctness

| Metric | Sediment | ChromaDB | Mem0 |
|--------|----------|----------|------|
| Recency@1 | **100%** | 14% | 14% |
| Recency@3 | **100%** | 94% | 94% |
| MRR | **100%** | 48.8% | 48.8% |
| Mean Rank | **1.00** | 2.38 | 2.38 |

### Latency

#### Store latency

| Metric | Sediment | ChromaDB | Mem0 |
|--------|----------|----------|------|
| p50 | 50ms | 692ms | **14ms** |
| p95 | 63ms | 726ms | **19ms** |
| p99 | 65ms | 729ms | **20ms** |

#### Recall latency

| Metric | Sediment | ChromaDB | Mem0 |
|--------|----------|----------|------|
| p50 | 103ms | 694ms | **8ms** |
| p95 | 110ms | 728ms | **12ms** |
| p99 | 124ms | 746ms | **12ms** |

### Methodology

- **Dataset**: 1,000 memories across 6 categories (architecture, code patterns, project facts, troubleshooting, user preferences, cross-project)
- **Queries**: 200 queries with known ground-truth expected results
- **Temporal**: 50 sequences testing whether updated information ranks above stale versions
- **Dedup**: 50 pairs of near-duplicate content testing consolidation
- **Systems tested**: Sediment (hybrid vector + BM25, local Candle embeddings), ChromaDB (default ONNX embeddings), Mem0 (local Qdrant + HuggingFace), MCP Memory Service (ChromaDB-based), MCP Server Memory (entity graph), Basic Memory (markdown file-based)
