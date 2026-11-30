//! Database module backed by a single-file SQLite database (`sand.db`).
//!
//! Stores items, chunks, raw `f32` vector embeddings, and FTS5 full-text indexes
//! in one ACID SQLite file alongside the graph, consolidation queue, and project table.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use chrono::{TimeZone, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use tracing::{debug, info};

use crate::boost_similarity;
use crate::chunker::{ChunkingConfig, ContentType, chunk_content};
use crate::embedder::Embedder;
use crate::error::{Result, SandError};
use crate::item::{Chunk, ConflictInfo, Item, SearchResult, StoreResult};

/// Threshold for auto-chunking (in characters).
const CHUNK_THRESHOLD: usize = 1000;

/// Cosine similarity threshold for conflict detection.
const CONFLICT_SIMILARITY_THRESHOLD: f32 = 0.85;

/// Maximum number of conflicts to return on store.
const CONFLICT_SEARCH_LIMIT: usize = 5;

/// Maximum number of chunks per item to bound embedding time.
const MAX_CHUNKS_PER_ITEM: usize = 200;

/// Maximum number of chunks to embed in a single forward pass.
const EMBEDDING_BATCH_SIZE: usize = 32;

/// Minimum cosine similarity for pure vector search candidates.
/// Asymmetric retrieval models (e.g. `mdbr-leaf-ir`, `snowflake-arctic`, `bge`) produce
/// lower absolute cosines (~0.15-0.45) on true matches while keeping strong rank separation
/// above unrelated items (~0.0), so only near-zero / negative noise is filtered out here.
const DEFAULT_MIN_COSINE: f32 = 0.05;

/// Maximum additive FTS5 BM25 boost applied to cosine similarity scores.
const FTS_BOOST_MAX: f32 = 0.12;

/// Power-law exponent for BM25 score normalization.
const FTS_GAMMA: f32 = 2.0;

/// Current SQLite schema version.
const SCHEMA_VERSION: &str = "3";

/// Validate that a string looks like a valid item/project ID (hex + hyphens, <= 64 chars).
pub fn is_valid_id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
}

/// Database statistics.
#[derive(Debug, Default, Clone)]
pub struct DatabaseStats {
    pub item_count: usize,
    pub chunk_count: usize,
}

/// Flat packed in-memory vector cache for fast exact cosine search.
struct VectorCache {
    data_version: i64,
    dim: usize,
    item_ids: Vec<String>,
    item_vectors: Vec<f32>,
    chunk_ids: Vec<String>,
    chunk_item_ids: Vec<String>,
    chunk_vectors: Vec<f32>,
}

/// Single-file SQLite database for items, chunks, vectors, and FTS5.
pub struct Database {
    conn: Connection,
    path: PathBuf,
    project_id: Option<String>,
    fts_boost_max: f32,
    fts_gamma: f32,
    cache: Option<VectorCache>,
    cache_dirty: bool,
}

impl Database {
    /// Open or create the SQLite database at `path` (no embedder loaded).
    ///
    /// If `path` is an existing LanceDB directory from pre-SQLite versions, returns a
    /// helpful migration error instead of corrupting it.
    pub fn open(path: impl Into<PathBuf>, project_id: Option<String>) -> Result<Self> {
        let mut path = path.into();

        if path.is_dir() {
            if path.join("items.lance").exists() {
                return Err(SandError::Database(format!(
                    "{} is a legacy LanceDB store; sand now uses single-file SQLite. \
                     Export with an older sand version (`sand export`) and import into a new SQLite file with `sand import`.",
                    path.display()
                )));
            }
            path = path.join("sand.db");
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                SandError::Database(format!("Failed to create database directory: {}", e))
            })?;
        }

        let conn = Connection::open(&path)
            .map_err(|e| SandError::Database(format!("Failed to open database: {}", e)))?;

        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )
        .map_err(|e| SandError::Database(format!("Failed to configure SQLite: {}", e)))?;

        init_schema(&conn)?;

        #[cfg(feature = "bench")]
        let (fts_boost_max, fts_gamma) = {
            let boost = std::env::var("SAND_FTS_BOOST_MAX")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(FTS_BOOST_MAX);
            let gamma = std::env::var("SAND_FTS_GAMMA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(FTS_GAMMA);
            (boost, gamma)
        };
        #[cfg(not(feature = "bench"))]
        let (fts_boost_max, fts_gamma) = (FTS_BOOST_MAX, FTS_GAMMA);

        Ok(Self {
            conn,
            path,
            project_id,
            fts_boost_max,
            fts_gamma,
            cache: None,
            cache_dirty: true,
        })
    }

    /// Borrow the underlying SQLite connection.
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Path to the SQLite database file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Current project ID context.
    pub fn project_id(&self) -> Option<&str> {
        self.project_id.as_deref()
    }

    /// Update the active project ID context (used by MCP `roots` workspace switching).
    pub fn set_project_id(&mut self, project_id: Option<String>) {
        self.project_id = project_id;
    }

    /// Read the embedding model name recorded in the `meta` table, if any.
    pub fn recorded_model(&self) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'embedding_model'",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| SandError::Database(format!("Failed to read model metadata: {}", e)))
    }

    /// Ensure the database's vectors match `embedder.model()`.
    ///
    /// - If `meta.embedding_model` already matches `embedder.model()`, returns immediately.
    /// - If the database has no items yet, records `embedding_model` and `embedding_dim`.
    /// - Otherwise, atomically re-embeds all items and chunks in place inside a single
    ///   SQLite transaction so upgrading the default model or changing `SAND_EMBEDDING_MODEL`
    ///   works automatically with zero manual steps.
    pub fn ensure_model(&mut self, embedder: &Embedder) -> Result<()> {
        let active = embedder.model().name();
        let active_dim = embedder.dimension().to_string();
        let recorded = self.recorded_model()?;

        if recorded.as_deref() == Some(active) {
            return Ok(());
        }

        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM items", [], |row| row.get(0))
            .map_err(|e| SandError::Database(format!("Count failed: {}", e)))?;

        if count == 0 {
            self.conn
                .execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_model', ?1)",
                    [active],
                )
                .map_err(|e| {
                    SandError::Database(format!("Failed to write model metadata: {}", e))
                })?;
            self.conn
                .execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_dim', ?1)",
                    [&active_dim],
                )
                .map_err(|e| SandError::Database(format!("Failed to write dim metadata: {}", e)))?;
            return Ok(());
        }

        self.reembed_all_in_place(embedder, recorded.as_deref())
    }

    /// Re-embed every item and chunk in place inside a single `IMMEDIATE` transaction.
    /// If interrupted or an error occurs, SQLite rolls back cleanly with no mixed vectors.
    fn reembed_all_in_place(
        &mut self,
        embedder: &Embedder,
        previous_model: Option<&str>,
    ) -> Result<()> {
        let active = embedder.model().name();
        let active_dim = embedder.dimension().to_string();

        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|e| {
                SandError::Database(format!("Failed to start re-embed transaction: {}", e))
            })?;

        let raw_items: Vec<(String, String)> =
            {
                let mut stmt = tx
                    .prepare("SELECT id, content FROM items ORDER BY rowid ASC")
                    .map_err(|e| {
                        SandError::Database(format!("Failed to read items for re-embed: {}", e))
                    })?;
                let rows = stmt
                    .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
                    .map_err(|e| {
                        SandError::Database(format!("Failed to read items for re-embed: {}", e))
                    })?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row.map_err(|e| {
                        SandError::Database(format!("Failed to read item row: {}", e))
                    })?);
                }
                out
            };

        info!(
            "Re-embedding {} items from '{}' to '{}'...",
            raw_items.len(),
            previous_model.unwrap_or("unrecorded"),
            active
        );

        let flags_and_texts: Vec<(bool, String)> = raw_items
            .iter()
            .map(|(_, content)| {
                let is_chunked = content.chars().count() > CHUNK_THRESHOLD;
                let text = if is_chunked {
                    content.chars().take(500).collect()
                } else {
                    content.clone()
                };
                (is_chunked, text)
            })
            .collect();

        let text_refs: Vec<&str> = flags_and_texts.iter().map(|(_, t)| t.as_str()).collect();
        let mut item_embeddings = Vec::with_capacity(raw_items.len());
        for batch in text_refs.chunks(EMBEDDING_BATCH_SIZE) {
            item_embeddings.extend(embedder.embed_document_batch(batch)?);
        }

        let mut all_chunks = Vec::new();
        for ((id, content), (is_chunked, _)) in raw_items.iter().zip(flags_and_texts.iter()) {
            if *is_chunked {
                all_chunks.extend(build_chunks_for_item(id, content, embedder)?);
            }
        }

        tx.execute("DELETE FROM chunks", [])
            .map_err(|e| SandError::Database(format!("Failed to clear old chunks: {}", e)))?;

        {
            let mut update_stmt = tx
                .prepare("UPDATE items SET is_chunked = ?1, embedding = ?2 WHERE id = ?3")
                .map_err(|e| {
                    SandError::Database(format!("Failed to prepare item update: {}", e))
                })?;
            for (((id, _), (is_chunked, _)), emb) in raw_items
                .iter()
                .zip(flags_and_texts.iter())
                .zip(item_embeddings.iter())
            {
                let emb_bytes = embedding_to_bytes(emb);
                update_stmt
                    .execute(params![*is_chunked as i32, emb_bytes, id])
                    .map_err(|e| {
                        SandError::Database(format!("Failed to update item embedding: {}", e))
                    })?;
            }
        }

        if !all_chunks.is_empty() {
            let mut chunk_stmt = tx
                .prepare(
                    "INSERT INTO chunks (id, item_id, chunk_index, content, context, embedding)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )
                .map_err(|e| {
                    SandError::Database(format!("Failed to prepare chunk insert: {}", e))
                })?;
            for chunk in &all_chunks {
                let c_bytes = embedding_to_bytes(&chunk.embedding);
                chunk_stmt
                    .execute(params![
                        chunk.id,
                        chunk.item_id,
                        chunk.chunk_index as i64,
                        chunk.content,
                        chunk.context,
                        c_bytes,
                    ])
                    .map_err(|e| SandError::Database(format!("Failed to store chunk: {}", e)))?;
            }
        }

        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_model', ?1)",
            [active],
        )
        .map_err(|e| SandError::Database(format!("Failed to write model metadata: {}", e)))?;
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_dim', ?1)",
            [&active_dim],
        )
        .map_err(|e| SandError::Database(format!("Failed to write dim metadata: {}", e)))?;

        tx.commit()
            .map_err(|e| SandError::Database(format!("Failed to commit re-embedding: {}", e)))?;

        self.cache = None;
        self.cache_dirty = true;
        info!(
            "Re-embedding complete: {} items ({} chunks) now indexed with '{}'",
            raw_items.len(),
            all_chunks.len(),
            active
        );
        Ok(())
    }

    // ==================== Item Operations ====================

    /// Store an item with automatic chunking for long content.
    ///
    /// An item with `project_id: None` is stored as global.
    /// Returns a `StoreResult` with the new item ID and any potential conflicts
    /// (items with cosine similarity >= 0.85).
    pub fn store_item(&mut self, mut item: Item, embedder: &Embedder) -> Result<StoreResult> {
        self.ensure_model(embedder)?;

        let should_chunk = item.content.chars().count() > CHUNK_THRESHOLD;
        item.is_chunked = should_chunk;

        let embedding_text = item.embedding_text();
        item.embedding = embedder.embed_document(&embedding_text)?;

        let chunks = if should_chunk {
            build_chunks_for_item(&item.id, &item.content, embedder)?
        } else {
            Vec::new()
        };

        self.insert_item_and_chunks(&item, &chunks)?;

        debug!(
            "Stored item: {} ({} chunks)",
            item.id,
            if should_chunk { chunks.len() } else { 0 }
        );

        let potential_conflicts = self
            .find_similar_items_by_vector(
                &item.embedding,
                Some(&item.id),
                CONFLICT_SIMILARITY_THRESHOLD,
                CONFLICT_SEARCH_LIMIT,
            )
            .unwrap_or_default();

        Ok(StoreResult {
            id: item.id,
            potential_conflicts,
        })
    }

    /// Insert a pre-embedded item and its chunks atomically in a single transaction.
    pub fn insert_item_and_chunks(&mut self, item: &Item, chunks: &[Chunk]) -> Result<()> {
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| SandError::Database(format!("Failed to start transaction: {}", e)))?;

        let emb_bytes = embedding_to_bytes(&item.embedding);
        tx.execute(
            "INSERT INTO items (id, content, project_id, is_chunked, created_at, embedding)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                item.id,
                item.content,
                item.project_id,
                item.is_chunked as i32,
                item.created_at.timestamp(),
                emb_bytes,
            ],
        )
        .map_err(|e| SandError::Database(format!("Failed to store item: {}", e)))?;

        if !chunks.is_empty() {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO chunks (id, item_id, chunk_index, content, context, embedding)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )
                .map_err(|e| {
                    SandError::Database(format!("Failed to prepare chunk insert: {}", e))
                })?;

            for chunk in chunks {
                let c_bytes = embedding_to_bytes(&chunk.embedding);
                stmt.execute(params![
                    chunk.id,
                    chunk.item_id,
                    chunk.chunk_index as i64,
                    chunk.content,
                    chunk.context,
                    c_bytes,
                ])
                .map_err(|e| SandError::Database(format!("Failed to store chunk: {}", e)))?;
            }
        }

        tx.commit()
            .map_err(|e| SandError::Database(format!("Failed to commit store: {}", e)))?;

        self.cache_dirty = true;
        Ok(())
    }

    /// Hybrid semantic + FTS5 BM25 search across items and chunks.
    pub fn search_items(
        &mut self,
        query: &str,
        limit: usize,
        embedder: &Embedder,
    ) -> Result<Vec<SearchResult>> {
        self.ensure_model(embedder)?;
        let query_embedding = embedder.embed_query(query)?;
        self.search_items_with_embedding(query, &query_embedding, limit)
    }

    /// Core hybrid search using a pre-computed query embedding.
    ///
    /// Takes the union of top vector hits and top FTS5 BM25 keyword hits (for both
    /// items and chunks) so exact identifier/keyword matches are never dropped.
    pub fn search_items_with_embedding(
        &mut self,
        query: &str,
        query_embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        let limit = limit.min(1000);
        if limit == 0 {
            return Ok(Vec::new());
        }

        self.refresh_cache(query_embedding.len())?;

        // 1. Exact cosine scan over items
        let vec_limit = (limit * 4).max(20);
        let mut item_scores: HashMap<String, f32> = HashMap::new();
        let mut item_vec_lookup: HashMap<String, usize> = HashMap::new();

        if let Some(cache) = &self.cache
            && cache.dim == query_embedding.len()
            && !cache.item_ids.is_empty()
        {
            let dim = cache.dim;
            let mut scored: Vec<(usize, f32)> = Vec::with_capacity(cache.item_ids.len());
            for (idx, chunk) in cache.item_vectors.chunks_exact(dim).enumerate() {
                let sim = dot_product(query_embedding, chunk);
                if sim >= DEFAULT_MIN_COSINE {
                    scored.push((idx, sim));
                }
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            scored.truncate(vec_limit);
            for (idx, sim) in scored {
                item_scores.insert(cache.item_ids[idx].clone(), sim);
            }
            // Build lookup lazily only if needed for FTS-only union below
            for (idx, id) in cache.item_ids.iter().enumerate() {
                item_vec_lookup.insert(id.clone(), idx);
            }
        }

        // 2. FTS5 BM25 search on items — union FTS-only hits into candidate set.
        // Floor normalization denominator at 3.0 so weak single-term overlaps only get a
        // small nudge instead of the full boost, while strong multi-term/rare-token matches
        // get the full fts_boost_max.
        let fts_scores = self.fts_rank_items(query, (limit * 2).max(10));
        let max_item_bm25 = fts_scores
            .values()
            .copied()
            .reduce(f32::max)
            .unwrap_or(3.0)
            .max(3.0);

        if let Some(cache) = &self.cache
            && cache.dim == query_embedding.len()
        {
            let dim = cache.dim;
            for id in fts_scores.keys() {
                item_scores.entry(id.clone()).or_insert_with(|| {
                    item_vec_lookup
                        .get(id)
                        .map(|&idx| {
                            let start = idx * dim;
                            dot_product(query_embedding, &cache.item_vectors[start..start + dim])
                                .max(0.0)
                        })
                        .unwrap_or(0.0)
                });
            }
        }

        // 3. Batch-fetch candidate items and score with FTS boost + project scoping
        let item_ids: Vec<&str> = item_scores.keys().map(String::as_str).collect();
        let fetched_items = self.get_items_batch(&item_ids)?;

        let mut results_map: HashMap<String, (SearchResult, f32)> = HashMap::new();
        for item in fetched_items {
            let sim = item_scores.get(&item.id).copied().unwrap_or(0.0);
            let fts_boost = fts_scores.get(&item.id).map_or(0.0, |&bm25| {
                self.fts_boost_max * (bm25 / max_item_bm25).powf(self.fts_gamma)
            });
            let boosted = boost_similarity(
                sim + fts_boost,
                item.project_id.as_deref(),
                self.project_id.as_deref(),
            );
            let sr = SearchResult::from_item(&item, boosted);
            results_map.insert(item.id, (sr, boosted));
        }

        // 4. Chunk search (exact cosine + FTS5 union on chunks)
        let mut chunk_candidates: HashMap<String, (String, f32)> = HashMap::new(); // chunk_id -> (item_id, cosine)
        let mut chunk_vec_lookup: HashMap<String, (String, usize)> = HashMap::new();

        if let Some(cache) = &self.cache
            && cache.dim == query_embedding.len()
            && !cache.chunk_ids.is_empty()
        {
            let dim = cache.dim;
            let chunk_vec_limit = (limit * 6).max(30);
            let mut scored: Vec<(usize, f32)> = Vec::new();
            for (idx, vec_slice) in cache.chunk_vectors.chunks_exact(dim).enumerate() {
                let sim = dot_product(query_embedding, vec_slice);
                if sim >= DEFAULT_MIN_COSINE {
                    scored.push((idx, sim));
                }
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            scored.truncate(chunk_vec_limit);
            for (idx, sim) in scored {
                chunk_candidates.insert(
                    cache.chunk_ids[idx].clone(),
                    (cache.chunk_item_ids[idx].clone(), sim),
                );
            }
            for (idx, cid) in cache.chunk_ids.iter().enumerate() {
                chunk_vec_lookup.insert(cid.clone(), (cache.chunk_item_ids[idx].clone(), idx));
            }
        }

        let chunk_fts = self.fts_rank_chunks(query, (limit * 3).max(15));
        let max_chunk_bm25 = chunk_fts
            .values()
            .copied()
            .reduce(f32::max)
            .unwrap_or(3.0)
            .max(3.0);

        if let Some(cache) = &self.cache
            && cache.dim == query_embedding.len()
        {
            let dim = cache.dim;
            for cid in chunk_fts.keys() {
                chunk_candidates.entry(cid.clone()).or_insert_with(|| {
                    if let Some((item_id, idx)) = chunk_vec_lookup.get(cid) {
                        let start = idx * dim;
                        let sim =
                            dot_product(query_embedding, &cache.chunk_vectors[start..start + dim])
                                .max(0.0);
                        (item_id.clone(), sim)
                    } else {
                        (String::new(), 0.0)
                    }
                });
            }
        }

        // Keep best chunk per parent item_id
        let mut best_chunk_per_item: HashMap<String, (String, f32)> = HashMap::new(); // item_id -> (chunk_id, score)
        for (cid, (item_id, sim)) in chunk_candidates {
            if item_id.is_empty() {
                continue;
            }
            let fts_boost = chunk_fts.get(&cid).map_or(0.0, |&bm25| {
                self.fts_boost_max * (bm25 / max_chunk_bm25).powf(self.fts_gamma)
            });
            let score = sim + fts_boost;
            best_chunk_per_item
                .entry(item_id)
                .and_modify(|(best_cid, best_score)| {
                    if score > *best_score {
                        *best_cid = cid.clone();
                        *best_score = score;
                    }
                })
                .or_insert((cid, score));
        }

        if !best_chunk_per_item.is_empty() {
            let parent_ids: Vec<&str> = best_chunk_per_item.keys().map(String::as_str).collect();
            let parent_items = self.get_items_batch(&parent_ids)?;
            let parent_map: HashMap<&str, &Item> =
                parent_items.iter().map(|i| (i.id.as_str(), i)).collect();

            let win_chunk_ids: Vec<&str> = best_chunk_per_item
                .values()
                .map(|(cid, _)| cid.as_str())
                .collect();
            let chunk_contents = self.get_chunk_contents_batch(&win_chunk_ids)?;

            for (item_id, (cid, raw_score)) in best_chunk_per_item {
                if let (Some(item), Some(excerpt)) =
                    (parent_map.get(item_id.as_str()), chunk_contents.get(&cid))
                {
                    let boosted = boost_similarity(
                        raw_score,
                        item.project_id.as_deref(),
                        self.project_id.as_deref(),
                    );
                    let sr = SearchResult::from_item_with_excerpt(item, boosted, excerpt.clone());
                    results_map
                        .entry(item_id)
                        .and_modify(|(existing, existing_sim)| {
                            if boosted > *existing_sim {
                                *existing = sr.clone();
                                *existing_sim = boosted;
                            }
                        })
                        .or_insert((sr, boosted));
                }
            }
        }

        let mut search_results: Vec<SearchResult> =
            results_map.into_values().map(|(sr, _)| sr).collect();
        search_results.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
        search_results.truncate(limit);

        Ok(search_results)
    }

    /// Find items similar to a pre-computed L2-normalized embedding vector.
    ///
    /// Excludes `exclude_id` before applying `limit`.
    pub fn find_similar_items_by_vector(
        &mut self,
        embedding: &[f32],
        exclude_id: Option<&str>,
        min_similarity: f32,
        limit: usize,
    ) -> Result<Vec<ConflictInfo>> {
        if limit == 0 || embedding.is_empty() {
            return Ok(Vec::new());
        }

        self.refresh_cache(embedding.len())?;

        let mut scored: Vec<(String, f32)> = Vec::new();
        if let Some(cache) = &self.cache
            && cache.dim == embedding.len()
        {
            let dim = cache.dim;
            for (idx, vec_slice) in cache.item_vectors.chunks_exact(dim).enumerate() {
                let id = &cache.item_ids[idx];
                if exclude_id.is_some_and(|eid| eid == id) {
                    continue;
                }
                let sim = dot_product(embedding, vec_slice);
                if sim >= min_similarity {
                    scored.push((id.clone(), sim));
                }
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(limit);

        let ids: Vec<&str> = scored.iter().map(|(id, _)| id.as_str()).collect();
        let items = self.get_items_batch(&ids)?;
        let content_map: HashMap<&str, &str> = items
            .iter()
            .map(|i| (i.id.as_str(), i.content.as_str()))
            .collect();

        let conflicts = scored
            .into_iter()
            .filter_map(|(id, similarity)| {
                content_map.get(id.as_str()).map(|&content| ConflictInfo {
                    id,
                    content: content.to_string(),
                    similarity,
                })
            })
            .collect();

        Ok(conflicts)
    }

    /// List items filtered by scope, newest first (`created_at DESC`).
    pub fn list_items(&self, limit: Option<usize>, scope: crate::ListScope) -> Result<Vec<Item>> {
        let lim = limit.map(|l| l as i64).unwrap_or(-1);

        let mut items = Vec::new();
        match scope {
            crate::ListScope::Project => {
                let Some(ref pid) = self.project_id else {
                    return Ok(Vec::new());
                };
                let mut stmt = self
                    .conn
                    .prepare(
                        "SELECT id, content, project_id, is_chunked, created_at
                         FROM items
                         WHERE project_id = ?1
                         ORDER BY created_at DESC, rowid DESC
                         LIMIT ?2",
                    )
                    .map_err(|e| SandError::Database(format!("List query failed: {}", e)))?;
                let rows = stmt
                    .query_map(params![pid, lim], row_to_item_without_embedding)
                    .map_err(|e| SandError::Database(format!("List query failed: {}", e)))?;
                for row in rows {
                    items.push(
                        row.map_err(|e| {
                            SandError::Database(format!("Failed to read item: {}", e))
                        })?,
                    );
                }
            }
            crate::ListScope::Global => {
                let mut stmt = self
                    .conn
                    .prepare(
                        "SELECT id, content, project_id, is_chunked, created_at
                         FROM items
                         WHERE project_id IS NULL
                         ORDER BY created_at DESC, rowid DESC
                         LIMIT ?1",
                    )
                    .map_err(|e| SandError::Database(format!("List query failed: {}", e)))?;
                let rows = stmt
                    .query_map(params![lim], row_to_item_without_embedding)
                    .map_err(|e| SandError::Database(format!("List query failed: {}", e)))?;
                for row in rows {
                    items.push(
                        row.map_err(|e| {
                            SandError::Database(format!("Failed to read item: {}", e))
                        })?,
                    );
                }
            }
            crate::ListScope::All => {
                let mut stmt = self
                    .conn
                    .prepare(
                        "SELECT id, content, project_id, is_chunked, created_at
                         FROM items
                         ORDER BY created_at DESC, rowid DESC
                         LIMIT ?1",
                    )
                    .map_err(|e| SandError::Database(format!("List query failed: {}", e)))?;
                let rows = stmt
                    .query_map(params![lim], row_to_item_without_embedding)
                    .map_err(|e| SandError::Database(format!("List query failed: {}", e)))?;
                for row in rows {
                    items.push(
                        row.map_err(|e| {
                            SandError::Database(format!("Failed to read item: {}", e))
                        })?,
                    );
                }
            }
        }

        Ok(items)
    }

    /// Fetch a single item by ID (including its embedding).
    pub fn get_item(&self, id: &str) -> Result<Option<Item>> {
        if !is_valid_id(id) {
            return Ok(None);
        }
        self.conn
            .query_row(
                "SELECT id, content, project_id, is_chunked, created_at, embedding
                 FROM items WHERE id = ?1",
                [id],
                row_to_item_with_embedding,
            )
            .optional()
            .map_err(|e| SandError::Database(format!("Failed to get item: {}", e)))
    }

    /// Fetch multiple items by ID in a single parameterized query (without embeddings).
    pub fn get_items_batch(&self, ids: &[&str]) -> Result<Vec<Item>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut items = Vec::with_capacity(ids.len());
        // Chunk at 500 IDs to stay well below SQLite's bind parameter limit.
        for chunk in ids.chunks(500) {
            let placeholders: Vec<String> = (1..=chunk.len()).map(|i| format!("?{i}")).collect();
            let sql = format!(
                "SELECT id, content, project_id, is_chunked, created_at
                 FROM items WHERE id IN ({})",
                placeholders.join(",")
            );
            let mut stmt = self
                .conn
                .prepare(&sql)
                .map_err(|e| SandError::Database(format!("Batch query failed: {}", e)))?;
            let params_ref: Vec<&dyn rusqlite::types::ToSql> = chunk
                .iter()
                .map(|id| id as &dyn rusqlite::types::ToSql)
                .collect();
            let rows = stmt
                .query_map(params_ref.as_slice(), row_to_item_without_embedding)
                .map_err(|e| SandError::Database(format!("Batch query failed: {}", e)))?;
            for row in rows {
                items.push(
                    row.map_err(|e| SandError::Database(format!("Failed to read item: {}", e)))?,
                );
            }
        }

        Ok(items)
    }

    fn get_chunk_contents_batch(&self, ids: &[&str]) -> Result<HashMap<String, String>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let mut map = HashMap::with_capacity(ids.len());
        for chunk in ids.chunks(500) {
            let placeholders: Vec<String> = (1..=chunk.len()).map(|i| format!("?{i}")).collect();
            let sql = format!(
                "SELECT id, content FROM chunks WHERE id IN ({})",
                placeholders.join(",")
            );
            let mut stmt = self
                .conn
                .prepare(&sql)
                .map_err(|e| SandError::Database(format!("Chunk batch query failed: {}", e)))?;
            let params_ref: Vec<&dyn rusqlite::types::ToSql> = chunk
                .iter()
                .map(|id| id as &dyn rusqlite::types::ToSql)
                .collect();
            let rows = stmt
                .query_map(params_ref.as_slice(), |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })
                .map_err(|e| SandError::Database(format!("Chunk batch query failed: {}", e)))?;
            for row in rows {
                let (id, content) =
                    row.map_err(|e| SandError::Database(format!("Failed to read chunk: {}", e)))?;
                map.insert(id, content);
            }
        }
        Ok(map)
    }

    /// Delete an item by ID. Chunks are deleted automatically via `ON DELETE CASCADE`,
    /// and FTS5 indexes are updated via SQLite triggers.
    /// Returns `true` if the item existed.
    pub fn delete_item(&mut self, id: &str) -> Result<bool> {
        if !is_valid_id(id) {
            return Ok(false);
        }
        let deleted = self
            .conn
            .execute("DELETE FROM items WHERE id = ?1", [id])
            .map_err(|e| SandError::Database(format!("Delete failed: {}", e)))?;
        if deleted > 0 {
            self.cache_dirty = true;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Get database statistics (item count and chunk count).
    pub fn stats(&self) -> Result<DatabaseStats> {
        let item_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM items", [], |row| row.get(0))
            .map_err(|e| SandError::Database(format!("Count failed: {}", e)))?;
        let chunk_count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))
            .map_err(|e| SandError::Database(format!("Count failed: {}", e)))?;
        Ok(DatabaseStats {
            item_count: item_count.max(0) as usize,
            chunk_count: chunk_count.max(0) as usize,
        })
    }

    /// Migrate all items from `old_id` to `new_id`.
    pub fn migrate_project_id(&self, old_id: &str, new_id: &str) -> Result<usize> {
        let updated = self
            .conn
            .execute(
                "UPDATE items SET project_id = ?1 WHERE project_id = ?2",
                params![new_id, old_id],
            )
            .map_err(|e| SandError::Database(format!("Failed to migrate items: {}", e)))?;
        if updated > 0 {
            info!(
                "Migrated {} items from project {} to {}",
                updated, old_id, new_id
            );
        }
        Ok(updated)
    }

    // ==================== Internal Helpers ====================

    /// Refresh the flat in-memory vector cache if SQLite's `PRAGMA data_version`
    /// changed (external writer) or a local write occurred.
    fn refresh_cache(&mut self, expected_dim: usize) -> Result<()> {
        let data_version: i64 = self
            .conn
            .query_row("PRAGMA data_version", [], |row| row.get(0))
            .map_err(|e| SandError::Database(format!("PRAGMA data_version failed: {}", e)))?;

        let needs_reload = self.cache_dirty
            || match &self.cache {
                Some(c) => c.data_version != data_version || c.dim != expected_dim,
                None => true,
            };
        if !needs_reload {
            return Ok(());
        }

        let expected_bytes = expected_dim * std::mem::size_of::<f32>();

        let mut item_ids = Vec::new();
        let mut item_vectors = Vec::new();
        {
            let mut stmt = self
                .conn
                .prepare("SELECT id, embedding FROM items")
                .map_err(|e| SandError::Database(format!("Failed to load item vectors: {}", e)))?;
            let mut rows = stmt
                .query([])
                .map_err(|e| SandError::Database(format!("Failed to scan item vectors: {}", e)))?;
            while let Some(row) = rows
                .next()
                .map_err(|e| SandError::Database(format!("Failed to read vector row: {}", e)))?
            {
                let blob = row
                    .get_ref(1)
                    .map_err(|e| SandError::Database(format!("Invalid vector column: {}", e)))?
                    .as_blob()
                    .map_err(|e| SandError::Database(format!("Vector is not BLOB: {}", e)))?;
                if blob.len() != expected_bytes {
                    continue;
                }
                let id: String = row
                    .get(0)
                    .map_err(|e| SandError::Database(format!("Invalid id column: {}", e)))?;
                item_ids.push(id);
                extend_f32_from_le_bytes(&mut item_vectors, blob);
            }
        }

        let mut chunk_ids = Vec::new();
        let mut chunk_item_ids = Vec::new();
        let mut chunk_vectors = Vec::new();
        {
            let mut stmt = self
                .conn
                .prepare("SELECT id, item_id, embedding FROM chunks")
                .map_err(|e| SandError::Database(format!("Failed to load chunk vectors: {}", e)))?;
            let mut rows = stmt
                .query([])
                .map_err(|e| SandError::Database(format!("Failed to scan chunk vectors: {}", e)))?;
            while let Some(row) = rows
                .next()
                .map_err(|e| SandError::Database(format!("Failed to read chunk vector: {}", e)))?
            {
                let blob = row
                    .get_ref(2)
                    .map_err(|e| SandError::Database(format!("Invalid vector column: {}", e)))?
                    .as_blob()
                    .map_err(|e| SandError::Database(format!("Vector is not BLOB: {}", e)))?;
                if blob.len() != expected_bytes {
                    continue;
                }
                let cid: String = row
                    .get(0)
                    .map_err(|e| SandError::Database(format!("Invalid chunk id: {}", e)))?;
                let iid: String = row
                    .get(1)
                    .map_err(|e| SandError::Database(format!("Invalid item id: {}", e)))?;
                chunk_ids.push(cid);
                chunk_item_ids.push(iid);
                extend_f32_from_le_bytes(&mut chunk_vectors, blob);
            }
        }

        self.cache = Some(VectorCache {
            data_version,
            dim: expected_dim,
            item_ids,
            item_vectors,
            chunk_ids,
            chunk_item_ids,
            chunk_vectors,
        });
        self.cache_dirty = false;
        Ok(())
    }

    fn fts_rank_items(&self, query: &str, limit: usize) -> HashMap<String, f32> {
        let Some(fts_query) = build_fts5_query(query) else {
            return HashMap::new();
        };
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT i.id, -bm25(items_fts) AS score
             FROM items_fts
             JOIN items i ON i.rowid = items_fts.rowid
             WHERE items_fts MATCH ?1
             ORDER BY bm25(items_fts)
             LIMIT ?2",
        ) else {
            return HashMap::new();
        };
        let Ok(rows) = stmt.query_map(params![fts_query, limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)? as f32))
        }) else {
            return HashMap::new();
        };
        let mut scores = HashMap::new();
        for (id, score) in rows.flatten() {
            if score > 0.0 && score.is_finite() {
                scores.insert(id, score);
            }
        }
        scores
    }

    fn fts_rank_chunks(&self, query: &str, limit: usize) -> HashMap<String, f32> {
        let Some(fts_query) = build_fts5_query(query) else {
            return HashMap::new();
        };
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT c.id, -bm25(chunks_fts) AS score
             FROM chunks_fts
             JOIN chunks c ON c.rowid = chunks_fts.rowid
             WHERE chunks_fts MATCH ?1
             ORDER BY bm25(chunks_fts)
             LIMIT ?2",
        ) else {
            return HashMap::new();
        };
        let Ok(rows) = stmt.query_map(params![fts_query, limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)? as f32))
        }) else {
            return HashMap::new();
        };
        let mut scores = HashMap::new();
        for (id, score) in rows.flatten() {
            if score > 0.0 && score.is_finite() {
                scores.insert(id, score);
            }
        }
        scores
    }
}

fn build_chunks_for_item(item_id: &str, content: &str, embedder: &Embedder) -> Result<Vec<Chunk>> {
    let content_type = detect_content_type(content);
    let config = ChunkingConfig::default();
    let mut chunk_results = chunk_content(content, content_type, &config);

    if chunk_results.len() > MAX_CHUNKS_PER_ITEM {
        tracing::warn!(
            "Chunk count {} exceeds limit {}, truncating",
            chunk_results.len(),
            MAX_CHUNKS_PER_ITEM
        );
        chunk_results.truncate(MAX_CHUNKS_PER_ITEM);
    }

    // Prepend chunk context (header path / code signature) when embedding so structure helps recall.
    let embed_texts: Vec<String> = chunk_results
        .iter()
        .map(|cr| match &cr.context {
            Some(ctx) if !ctx.is_empty() => format!("{ctx}\n{}", cr.content),
            _ => cr.content.clone(),
        })
        .collect();
    let refs: Vec<&str> = embed_texts.iter().map(String::as_str).collect();

    let mut all_embeddings = Vec::with_capacity(refs.len());
    for batch in refs.chunks(EMBEDDING_BATCH_SIZE) {
        all_embeddings.extend(embedder.embed_document_batch(batch)?);
    }

    let mut built = Vec::with_capacity(chunk_results.len());
    for (i, (cr, emb)) in chunk_results.into_iter().zip(all_embeddings).enumerate() {
        let mut chunk = Chunk::new(item_id, i, cr.content);
        if let Some(ctx) = cr.context {
            chunk = chunk.with_context(ctx);
        }
        chunk.embedding = emb;
        built.push(chunk);
    }
    Ok(built)
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS items (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            project_id TEXT,
            is_chunked INTEGER NOT NULL DEFAULT 0,
            created_at INTEGER NOT NULL,
            embedding BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_items_project_created ON items(project_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_items_created ON items(created_at DESC);

        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            item_id TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            context TEXT,
            embedding BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_item ON chunks(item_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
            content,
            content='items',
            content_rowid='rowid',
            tokenize='porter unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON items BEGIN
            INSERT INTO items_fts(rowid, content) VALUES (new.rowid, new.content);
        END;
        CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON items BEGIN
            INSERT INTO items_fts(items_fts, rowid, content) VALUES('delete', old.rowid, old.content);
        END;
        CREATE TRIGGER IF NOT EXISTS items_au AFTER UPDATE OF content ON items BEGIN
            INSERT INTO items_fts(items_fts, rowid, content) VALUES('delete', old.rowid, old.content);
            INSERT INTO items_fts(rowid, content) VALUES (new.rowid, new.content);
        END;

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content,
            content='chunks',
            content_rowid='rowid',
            tokenize='porter unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, content) VALUES (new.rowid, new.content);
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.rowid, old.content);
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF content ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.rowid, old.content);
            INSERT INTO chunks_fts(rowid, content) VALUES (new.rowid, new.content);
        END;",
    )
    .map_err(|e| SandError::Database(format!("Failed to initialize SQLite schema: {}", e)))?;

    conn.execute(
        "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?1)",
        [SCHEMA_VERSION],
    )
    .map_err(|e| SandError::Database(format!("Failed to set schema version: {}", e)))?;

    Ok(())
}

fn row_to_item_without_embedding(row: &rusqlite::Row<'_>) -> rusqlite::Result<Item> {
    let ts: i64 = row.get(4)?;
    Ok(Item {
        id: row.get(0)?,
        content: row.get(1)?,
        embedding: Vec::new(),
        project_id: row.get(2)?,
        is_chunked: row.get::<_, i32>(3)? != 0,
        created_at: Utc.timestamp_opt(ts, 0).single().unwrap_or_else(Utc::now),
    })
}

fn row_to_item_with_embedding(row: &rusqlite::Row<'_>) -> rusqlite::Result<Item> {
    let ts: i64 = row.get(4)?;
    let blob: Vec<u8> = row.get(5)?;
    let mut embedding = Vec::with_capacity(blob.len() / 4);
    extend_f32_from_le_bytes(&mut embedding, &blob);
    Ok(Item {
        id: row.get(0)?,
        content: row.get(1)?,
        embedding,
        project_id: row.get(2)?,
        is_chunked: row.get::<_, i32>(3)? != 0,
        created_at: Utc.timestamp_opt(ts, 0).single().unwrap_or_else(Utc::now),
    })
}

/// Convert a slice of `f32` values into packed little-endian bytes.
pub(crate) fn embedding_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(v));
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn extend_f32_from_le_bytes(out: &mut Vec<f32>, bytes: &[u8]) {
    let (chunks, _) = bytes.as_chunks::<4>();
    out.reserve(chunks.len());
    for &chunk in chunks {
        out.push(f32::from_le_bytes(chunk));
    }
}

/// Exact dot product (cosine similarity for L2-normalized vectors), 4-way unrolled
/// for LLVM auto-vectorization.
#[inline]
pub(crate) fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Common English stopwords excluded from FTS5 `OR` queries so natural-language
/// questions don't boost unrelated notes that happen to share words like "in" or "with".
const FTS_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "had",
    "has", "have", "how", "if", "in", "into", "is", "it", "its", "not", "of", "on", "or", "our",
    "should", "so", "that", "the", "their", "then", "there", "these", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
];

fn is_fts_stopword(token: &str) -> bool {
    FTS_STOPWORDS.binary_search(&token).is_ok()
}

/// Convert an arbitrary user query string into a safe FTS5 `OR` query.
///
/// Extracts alphanumeric/underscore tokens (keeping identifiers like `foo_bar`),
/// strips common English stopwords (unless every token in the query is a stopword),
/// quotes each token so FTS5 operators (`AND`, `OR`, `NOT`, `NEAR`) and punctuation
/// never cause syntax errors, and caps at 32 unique tokens.
fn build_fts5_query(query: &str) -> Option<String> {
    let mut all_terms: Vec<String> = Vec::new();
    let mut current = String::new();

    for ch in query.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            if !all_terms.contains(&current) {
                all_terms.push(std::mem::take(&mut current));
                if all_terms.len() >= 48 {
                    break;
                }
            } else {
                current.clear();
            }
        }
    }
    if !current.is_empty() && all_terms.len() < 48 && !all_terms.contains(&current) {
        all_terms.push(current);
    }

    if all_terms.is_empty() {
        return None;
    }

    let filtered: Vec<String> = all_terms
        .iter()
        .filter(|t| {
            let lower = t.to_ascii_lowercase();
            !is_fts_stopword(&lower)
        })
        .take(32)
        .cloned()
        .collect();

    let chosen = if filtered.is_empty() {
        all_terms.into_iter().take(32).collect()
    } else {
        filtered
    };

    let quoted: Vec<String> = chosen.into_iter().map(|t| format!("\"{t}\"")).collect();
    Some(quoted.join(" OR "))
}

// ==================== Decay Scoring ====================

/// Compute a decay-adjusted score for a search result.
///
/// Formula: `similarity * freshness`
/// - `freshness = 1.0 / (1.0 + age_days / 30.0)` (hyperbolic decay, 0.5 at 30 days)
///
/// `now` and `created_at` are Unix timestamps; age counts from creation so recalling
/// an older version cannot make it appear new.
pub fn score_with_decay(similarity: f32, now: i64, created_at: i64) -> f32 {
    if !similarity.is_finite() {
        return 0.0;
    }

    let age_secs = (now - created_at).max(0) as f64;
    let age_days = age_secs / 86400.0;
    let freshness = 1.0 / (1.0 + age_days / 30.0);

    let result = similarity * freshness as f32;
    if result.is_finite() { result } else { 0.0 }
}

// ==================== Content Type Detection ====================

/// Detect content type for smart chunking.
fn detect_content_type(content: &str) -> ContentType {
    let trimmed = content.trim();

    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && serde_json::from_str::<serde_json::Value>(trimmed).is_ok()
    {
        return ContentType::Json;
    }

    if trimmed.contains(":\n") || trimmed.contains(": ") || trimmed.starts_with("---") {
        let lines: Vec<&str> = trimmed.lines().take(10).collect();
        let yaml_key_count = lines
            .iter()
            .filter(|line| {
                let l = line.trim();
                !l.is_empty()
                    && !l.starts_with('#')
                    && !l.contains("://")
                    && l.contains(": ")
                    && l.split(": ").next().is_some_and(|key| {
                        let k = key.trim_start_matches("- ");
                        !k.is_empty()
                            && k.chars()
                                .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
                    })
            })
            .count();
        if yaml_key_count >= 2 || (trimmed.starts_with("---") && yaml_key_count >= 1) {
            return ContentType::Yaml;
        }
    }

    if trimmed.contains("\n# ") || trimmed.starts_with("# ") || trimmed.contains("\n## ") {
        return ContentType::Markdown;
    }

    let code_patterns = [
        "fn ",
        "pub fn ",
        "def ",
        "class ",
        "function ",
        "const ",
        "let ",
        "var ",
        "import ",
        "export ",
        "struct ",
        "impl ",
        "trait ",
    ];
    let has_code_pattern = trimmed.lines().any(|line| {
        let l = line.trim();
        code_patterns.iter().any(|p| l.starts_with(p))
    });
    if has_code_pattern {
        return ContentType::Code;
    }

    ContentType::Text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(dim: usize, hot_idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[hot_idx] = 1.0;
        v
    }

    #[test]
    fn test_score_with_decay() {
        let now = 1700000000i64;
        for (days, expected) in [(0, 0.8), (30, 0.4), (90, 0.2)] {
            let score = score_with_decay(0.8, now, now - days * 86400);
            assert!((score - expected).abs() < 0.001, "{days} days: {score}");
        }
    }

    #[test]
    fn test_is_valid_id() {
        assert!(is_valid_id("550e8400-e29b-41d4-a716-446655440000"));
        assert!(is_valid_id("abcdef0123456789"));
        assert!(!is_valid_id(""));
        assert!(!is_valid_id("'; DROP TABLE items;--"));
        assert!(!is_valid_id("hello world"));
        assert!(!is_valid_id("abc\0def"));
        assert!(!is_valid_id(&"a".repeat(65)));
    }

    #[test]
    fn test_build_fts5_query_sanitizes_operators_and_strips_stopwords() {
        assert_eq!(
            build_fts5_query("error: ECONNRESET in /api/v2/auth (NOT retry)"),
            Some(
                "\"error\" OR \"ECONNRESET\" OR \"api\" OR \"v2\" OR \"auth\" OR \"retry\""
                    .to_string()
            )
        );
        // Query consisting solely of stopwords keeps them rather than returning empty
        assert_eq!(
            build_fts5_query("to be or not"),
            Some("\"to\" OR \"be\" OR \"or\" OR \"not\"".to_string())
        );
        assert_eq!(build_fts5_query("!!! --- ???"), None);
    }

    #[test]
    fn test_detect_content_type_yaml_not_prose() {
        let prose = "Dear John:\nI wanted to write you about something.\nSubject: important matter";
        assert_ne!(detect_content_type(prose), ContentType::Yaml);

        let yaml = "server: localhost\nport: 8080\ndatabase: mydb";
        assert_eq!(detect_content_type(yaml), ContentType::Yaml);

        let yaml_sep = "---\nname: test\nversion: 1.0";
        assert_eq!(detect_content_type(yaml_sep), ContentType::Yaml);
    }

    #[test]
    fn test_crud_ordering_and_cascade_delete() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("sand.db");
        let mut db = Database::open(&db_path, Some("proj-a".to_string())).unwrap();

        let mut old = Item::new("older project note").with_project_id("proj-a");
        old.created_at = Utc.timestamp_opt(1_700_000_000, 0).unwrap();
        old.embedding = unit_vec(4, 0);

        let mut newer = Item::new("newer project note").with_project_id("proj-a");
        newer.created_at = Utc.timestamp_opt(1_700_000_500, 0).unwrap();
        newer.is_chunked = true;
        newer.embedding = unit_vec(4, 1);

        let mut global = Item::new("global preference");
        global.embedding = unit_vec(4, 2);

        let mut chunk = Chunk::new(&newer.id, 0, "chunk body");
        chunk.embedding = unit_vec(4, 1);

        db.insert_item_and_chunks(&old, &[]).unwrap();
        db.insert_item_and_chunks(&newer, &[chunk]).unwrap();
        db.insert_item_and_chunks(&global, &[]).unwrap();

        let stats = db.stats().unwrap();
        assert_eq!(stats.item_count, 3);
        assert_eq!(stats.chunk_count, 1);

        // Newest first
        let proj = db.list_items(Some(10), crate::ListScope::Project).unwrap();
        assert_eq!(proj.len(), 2);
        assert_eq!(proj[0].id, newer.id);
        assert_eq!(proj[1].id, old.id);

        let globals = db.list_items(Some(10), crate::ListScope::Global).unwrap();
        assert_eq!(globals.len(), 1);
        assert_eq!(globals[0].id, global.id);

        // Deleting parent item cascades to chunks
        assert!(db.delete_item(&newer.id).unwrap());
        assert!(!db.delete_item(&newer.id).unwrap());
        let stats = db.stats().unwrap();
        assert_eq!(stats.item_count, 2);
        assert_eq!(stats.chunk_count, 0);
    }

    #[test]
    fn test_hybrid_search_unions_fts_only_keyword_hits() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut db = Database::open(tmp.path().join("sand.db"), None).unwrap();

        // Item with orthogonal vector (0.0 cosine to query) but exact keyword match
        let mut kw_item = Item::new("Fix ECONNRESET error in proxy pool");
        kw_item.embedding = unit_vec(4, 1);
        db.insert_item_and_chunks(&kw_item, &[]).unwrap();

        // Item with high vector similarity but no keyword match
        let mut vec_item = Item::new("Frontend theme uses dark mode");
        vec_item.embedding = unit_vec(4, 0);
        db.insert_item_and_chunks(&vec_item, &[]).unwrap();

        let results = db
            .search_items_with_embedding("ECONNRESET", &unit_vec(4, 0), 5)
            .unwrap();
        let ids: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
        assert!(
            ids.contains(&kw_item.id.as_str()),
            "FTS5-only keyword hit must not be dropped: {ids:?}"
        );
        assert!(ids.contains(&vec_item.id.as_str()));
    }

    #[test]
    fn test_find_similar_excludes_self_before_limit() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut db = Database::open(tmp.path().join("sand.db"), None).unwrap();

        let mut a = Item::new("first");
        a.embedding = unit_vec(4, 0);
        let mut b = Item::new("second");
        b.embedding = unit_vec(4, 0);
        db.insert_item_and_chunks(&a, &[]).unwrap();
        db.insert_item_and_chunks(&b, &[]).unwrap();

        let conflicts = db
            .find_similar_items_by_vector(&a.embedding, Some(&a.id), 0.85, 1)
            .unwrap();
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].id, b.id);
    }

    #[test]
    #[ignore] // requires model download
    fn test_automatic_in_place_reembedding_across_models_and_dimensions() {
        use crate::embedder::EmbeddingModel;

        let tmp = tempfile::TempDir::new().unwrap();
        let mut db = Database::open(tmp.path().join("sand.db"), None).unwrap();

        let minilm = Embedder::with_embedding_model(EmbeddingModel::AllMiniLmL6V2).unwrap();
        let short_id = db
            .store_item(
                Item::new("PostgreSQL pooler PgBouncer runs on port 6432"),
                &minilm,
            )
            .unwrap()
            .id;
        let long_markdown = format!(
            "# Architecture\n\n{}\n\n## Rate Limiting\n\nToken bucket bursts up to 250 requests per tenant.",
            "Background worker details. ".repeat(60)
        );
        let chunked_id = db.store_item(Item::new(long_markdown), &minilm).unwrap().id;
        assert_eq!(
            db.recorded_model().unwrap().as_deref(),
            Some("all-MiniLM-L6-v2")
        );
        assert_eq!(
            db.get_item(&short_id).unwrap().unwrap().embedding.len(),
            384
        );

        // 1. Querying with default mdbr-leaf-ir (384-dim) automatically re-embeds items & chunks in place!
        let mdbr = Embedder::with_embedding_model(EmbeddingModel::MdbrLeafIr).unwrap();
        let hits = db
            .search_items("which port does PgBouncer use", 5, &mdbr)
            .unwrap();
        assert_eq!(hits[0].id, short_id);
        assert_eq!(
            db.recorded_model().unwrap().as_deref(),
            Some("mdbr-leaf-ir")
        );

        let chunk_hits = db
            .search_items("burst allowance per tenant", 5, &mdbr)
            .unwrap();
        assert_eq!(chunk_hits[0].id, chunked_id);
        assert!(chunk_hits[0].relevant_excerpt.is_some());

        // 2. Switching to 768-dim bge-base-en-v1.5 re-embeds in place across dimensions!
        let bge_base = Embedder::with_embedding_model(EmbeddingModel::BgeBaseEnV15).unwrap();
        let hits_768 = db
            .search_items("which port does PgBouncer use", 5, &bge_base)
            .unwrap();
        assert_eq!(hits_768[0].id, short_id);
        assert_eq!(
            db.recorded_model().unwrap().as_deref(),
            Some("bge-base-en-v1.5")
        );
        assert_eq!(
            db.get_item(&short_id).unwrap().unwrap().embedding.len(),
            768
        );
    }

    #[test]
    fn test_legacy_lancedb_dir_gives_clear_error() {
        let tmp = tempfile::TempDir::new().unwrap();
        let legacy = tmp.path().join("data");
        std::fs::create_dir_all(legacy.join("items.lance")).unwrap();

        let err = Database::open(&legacy, None).err().unwrap();
        assert!(err.to_string().contains("legacy LanceDB"));
    }

    #[test]
    #[ignore] // requires model download
    fn test_store_and_fts_roundtrip_with_embedder() {
        let tmp = tempfile::TempDir::new().unwrap();
        let embedder = Embedder::new().unwrap();
        let mut db = Database::open(tmp.path().join("sand.db"), None).unwrap();

        let old = db
            .store_item(Item::new("note about quokka"), &embedder)
            .unwrap()
            .id;
        let hits = db.search_items("quokka", 5, &embedder).unwrap();
        assert_eq!(hits[0].id, old);

        let new = db
            .store_item(Item::new("note about wombat"), &embedder)
            .unwrap()
            .id;
        db.delete_item(&old).unwrap();

        let quokka_hits = db.fts_rank_items("quokka", 5);
        assert!(quokka_hits.is_empty());
        let wombat_hits = db.fts_rank_items("wombat", 5);
        assert!(wombat_hits.contains_key(&new));
    }
}
