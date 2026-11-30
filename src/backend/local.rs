//! Synchronous local SQLite backend with optional background worker thread.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, mpsc};
use std::thread::JoinHandle;

use chrono::{TimeZone, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Backend, BackendError, Recalled, StoreRequest, Stored, failed};
use crate::consolidation::{ConsolidationQueue, run_consolidation_batch};
use crate::db::{DatabaseStats, is_valid_id, score_with_decay};
use crate::graph::{ExportEdge, GraphStore};
use crate::item::Item;
use crate::{Database, Embedder, ListScope, StoreScope};

/// Counts returned by `sand export`.
#[derive(Debug, Default, Clone, Serialize)]
pub struct ExportStats {
    pub items: usize,
    pub edges: usize,
    pub projects: usize,
}

/// Counts returned by `sand import`.
#[derive(Debug, Default, Clone, Serialize)]
pub struct ImportStats {
    pub items_imported: usize,
    pub items_skipped: usize,
    pub edges_imported: usize,
    pub projects_imported: usize,
}

/// One line in a `sand export` / `sand import` JSONL stream.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ExportRecord {
    Item {
        id: String,
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        project_id: Option<String>,
        created_at: i64,
    },
    Edge(ExportEdge),
    Project {
        path: String,
        project_id: String,
        created_at: i64,
    },
}

enum BgJob {
    Consolidate(Option<String>),
    CoAccess(Vec<String>),
    CleanupQueue,
}

/// Single background thread for MCP server maintenance (consolidation + co-access).
struct BackgroundWorker {
    tx: Mutex<Option<mpsc::Sender<BgJob>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
    recall_count: AtomicU64,
}

impl BackgroundWorker {
    fn spawn(db_path: PathBuf) -> Self {
        let (tx, rx) = mpsc::channel::<BgJob>();
        let handle = std::thread::Builder::new()
            .name("sand-bg".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        BgJob::Consolidate(project_id) => {
                            if let Err(e) = run_consolidation_batch(&db_path, project_id) {
                                tracing::warn!("background consolidation failed: {}", e);
                            }
                        }
                        BgJob::CoAccess(ids) => match GraphStore::open(&db_path) {
                            Ok(g) => {
                                if let Err(e) = g.record_co_access(&ids) {
                                    tracing::warn!("record_co_access failed: {}", e);
                                }
                            }
                            Err(e) => tracing::warn!("co_access open graph failed: {}", e),
                        },
                        BgJob::CleanupQueue => match ConsolidationQueue::open(&db_path) {
                            Ok(q) => {
                                if let Err(e) = q.cleanup_processed() {
                                    tracing::warn!("consolidation queue cleanup failed: {}", e);
                                }
                            }
                            Err(e) => tracing::warn!("cleanup open queue failed: {}", e),
                        },
                    }
                }
            })
            .expect("failed to spawn sand-bg worker thread");

        Self {
            tx: Mutex::new(Some(tx)),
            handle: Mutex::new(Some(handle)),
            recall_count: AtomicU64::new(0),
        }
    }

    fn send(&self, job: BgJob) {
        if let Ok(guard) = self.tx.lock()
            && let Some(tx) = guard.as_ref()
        {
            let _ = tx.send(job);
        }
    }

    fn shutdown(&self) {
        if let Ok(mut tx_guard) = self.tx.lock() {
            tx_guard.take();
        }
        if let Ok(mut handle_guard) = self.handle.lock()
            && let Some(handle) = handle_guard.take()
        {
            let _ = handle.join();
        }
    }
}

impl Drop for BackgroundWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Local backend operating on a single SQLite file (`sand.db`).
pub struct LocalBackend {
    db_path: PathBuf,
    project_id: RwLock<Option<String>>,
    /// Persistent DB handle (keeps the in-memory vector cache warm across MCP calls).
    db: Mutex<Option<Database>>,
    /// Loaded lazily on first `store`, `recall`, or `import` (auto-matching the DB's recorded
    /// `embedding_model` when `SAND_EMBEDDING_MODEL` is unset) so `stats`/`list`/`forget`/`export`
    /// never pay model load time.
    embedder: OnceLock<Arc<Embedder>>,
    background: Option<BackgroundWorker>,
}

impl LocalBackend {
    /// Open the store at `db_path`.
    pub fn new(db_path: PathBuf, project_id: Option<String>) -> Self {
        Self {
            db_path,
            project_id: RwLock::new(project_id),
            db: Mutex::new(None),
            embedder: OnceLock::new(),
            background: None,
        }
    }

    /// Pre-supply `embedder` and start the background maintenance worker thread (MCP server mode).
    pub fn with_background_work(self, embedder: Arc<Embedder>) -> Self {
        let resolved_db_path = self.resolved_db_file();
        let worker = BackgroundWorker::spawn(resolved_db_path);
        Self {
            embedder: OnceLock::from(embedder),
            background: Some(worker),
            ..self
        }
    }

    fn resolved_db_file(&self) -> PathBuf {
        if self.db_path.is_dir() && !self.db_path.join("items.lance").exists() {
            self.db_path.join("sand.db")
        } else {
            self.db_path.clone()
        }
    }

    fn current_project_id(&self) -> Option<String> {
        self.project_id
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Load the embedder, automatically matching the model recorded in an existing `sand.db`
    /// when `SAND_EMBEDDING_MODEL` is unset.
    fn embedder(&self) -> Result<Arc<Embedder>, BackendError> {
        if let Some(embedder) = self.embedder.get() {
            return Ok(embedder.clone());
        }
        let recorded_model = if self.resolved_db_file().exists() {
            self.with_db(|db| {
                db.recorded_model()
                    .map_err(failed("Failed to read database model metadata"))
            })?
        } else {
            None
        };
        let embedder = Arc::new(
            Embedder::for_database(recorded_model.as_deref())
                .map_err(failed("Failed to load embedder"))?,
        );
        Ok(self.embedder.get_or_init(|| embedder).clone())
    }

    fn with_db<T>(
        &self,
        f: impl FnOnce(&mut Database) -> Result<T, BackendError>,
    ) -> Result<T, BackendError> {
        let current_pid = self.current_project_id();
        let mut guard = self.db.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let db = Database::open(&self.db_path, current_pid)
                .map_err(failed("Failed to open database"))?;
            *guard = Some(db);
        } else if let Some(db) = guard.as_mut()
            && db.project_id() != current_pid.as_deref()
        {
            db.set_project_id(current_pid);
        }
        f(guard.as_mut().unwrap())
    }

    fn open_graph(&self, db_file: &Path) -> Result<GraphStore, BackendError> {
        GraphStore::open(db_file).map_err(failed("Failed to open graph store"))
    }
}

impl Backend for LocalBackend {
    fn project_id(&self) -> Option<String> {
        self.current_project_id()
    }

    fn set_workspace_root(&self, root_dir: Option<&Path>) {
        let Some(dir) = root_dir else {
            *self.project_id.write().unwrap_or_else(|e| e.into_inner()) = None;
            if let Ok(mut guard) = self.db.lock()
                && let Some(db) = guard.as_mut()
            {
                db.set_project_id(None);
            }
            tracing::info!("Workspace root cleared (global context)");
            return;
        };

        let db_file = self.resolved_db_file();
        let project = match crate::resolve_project(dir, &db_file) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("Failed to resolve workspace root {:?}: {}", dir, e);
                return;
            }
        };

        if let Some(ref old_id) = project.migrate_from
            && db_file.exists()
        {
            tracing::info!("Migrating project ID: {} -> {}", old_id, project.id);
            match self.migrate_project(old_id, &project.id) {
                Ok(()) => {
                    if let Err(e) = crate::finish_project_migration(&db_file, old_id, &project.id) {
                        tracing::warn!("Failed to clear migration marker: {}", e);
                    }
                }
                Err(e) => tracing::warn!("Project migration deferred due to error: {}", e),
            }
        }

        let new_pid = project.id.clone();
        *self.project_id.write().unwrap_or_else(|e| e.into_inner()) = Some(new_pid.clone());
        if let Ok(mut guard) = self.db.lock()
            && let Some(db) = guard.as_mut()
        {
            db.set_project_id(Some(new_pid));
        }
        tracing::info!(
            "Workspace root updated: {:?} (project {})",
            project.root,
            project.id
        );
    }

    fn store(&self, request: StoreRequest) -> Result<Stored, BackendError> {
        let embedder = self.embedder()?;
        let current_pid = self.current_project_id();

        let (stored, had_conflicts, db_file) = self.with_db(|db| {
            let db_file = db.path().to_path_buf();
            let graph = self.open_graph(&db_file)?;

            let valid_replace_target = if let Some(ref old_id) = request.replace_id {
                if !is_valid_id(old_id) {
                    tracing::warn!("replace_id is not a valid ID: {}", old_id);
                    None
                } else {
                    match db
                        .get_item(old_id)
                        .map_err(failed("Failed to look up item"))?
                    {
                        Some(existing) => {
                            if let Some(ref current_pid) = current_pid
                                && let Some(ref item_pid) = existing.project_id
                                && item_pid != current_pid
                            {
                                return Err(BackendError::OtherProject(old_id.clone()));
                            }
                            Some(old_id.clone())
                        }
                        None => {
                            tracing::warn!("replace: old item not found: {}", old_id);
                            None
                        }
                    }
                }
            } else {
                None
            };

            let mut item = Item::new(&request.content);

            #[cfg(feature = "bench")]
            if let Some(ts) = request.created_at
                && let Some(dt) = chrono::DateTime::from_timestamp(ts, 0)
            {
                item = item.with_created_at(dt);
            }

            if request.scope == StoreScope::Project
                && let Some(ref project_id) = current_pid
            {
                item = item.with_project_id(project_id);
            }
            let item_project_id = item.project_id.clone();

            let store_result = db
                .store_item(item, &embedder)
                .map_err(failed("Failed to store item"))?;
            let new_id = store_result.id.clone();

            let now = chrono::Utc::now().timestamp();
            if let Err(e) = graph.add_node(&new_id, item_project_id.as_deref(), now) {
                tracing::warn!("graph add_node failed: {}", e);
            }

            let had_conflicts = !store_result.potential_conflicts.is_empty();
            if had_conflicts && let Ok(queue) = ConsolidationQueue::open(&db_file) {
                for conflict in &store_result.potential_conflicts {
                    if let Err(e) = queue.enqueue(&new_id, &conflict.id, conflict.similarity as f64)
                    {
                        tracing::warn!("enqueue consolidation failed: {}", e);
                    }
                }
            }

            let mut replaced_id = None;
            if let Some(old_id) = valid_replace_target {
                if let Err(e) = graph.add_supersedes_edge(&new_id, &old_id) {
                    tracing::warn!("replace: add_supersedes_edge failed: {}", e);
                }
                if let Err(e) = graph.transfer_edges(&old_id, &new_id) {
                    tracing::warn!("replace: transfer_edges failed: {}", e);
                }
                match db.delete_item(&old_id) {
                    Ok(true) => replaced_id = Some(old_id.clone()),
                    Ok(false) => {}
                    Err(e) => tracing::warn!("replace: delete_item failed: {}", e),
                }
                if let Err(e) = graph.remove_node(&old_id) {
                    tracing::warn!("replace: remove_node failed: {}", e);
                }
            }

            Ok((
                Stored {
                    id: new_id,
                    potential_conflicts: store_result.potential_conflicts,
                    replaced_id,
                },
                had_conflicts,
                db_file,
            ))
        })?;

        match &self.background {
            Some(worker) if had_conflicts => {
                worker.send(BgJob::Consolidate(current_pid));
            }
            None if had_conflicts => {
                if let Err(e) = run_consolidation_batch(&db_file, current_pid) {
                    tracing::warn!("consolidation after store failed: {}", e);
                }
            }
            _ => {}
        }

        Ok(stored)
    }

    fn recall(&self, query: &str, limit: usize) -> Result<Recalled, BackendError> {
        let embedder = self.embedder()?;
        let current_pid = self.current_project_id();

        let (result, related_ids) = self.with_db(|db| {
            let graph = self.open_graph(db.path())?;
            let config = RecallConfig::default();
            let result = recall_pipeline(db, &graph, &embedder, query, limit, &config)
                .map_err(failed("Search failed"))?;

            if result.results.is_empty() {
                return Ok((result, HashMap::new()));
            }

            let result_ids: Vec<&str> = result.results.iter().map(|r| r.id.as_str()).collect();
            let related_ids = graph
                .get_neighbors_mapped(&result_ids, 0.5)
                .unwrap_or_default();

            Ok((result, related_ids))
        })?;

        if !result.results.is_empty()
            && let Some(worker) = &self.background
        {
            worker.send(BgJob::Consolidate(current_pid));
            let ids = result.results.iter().map(|r| r.id.clone()).collect();
            worker.send(BgJob::CoAccess(ids));

            let count = worker.recall_count.fetch_add(1, Ordering::Relaxed);
            if count % 10 == 9 {
                worker.send(BgJob::CleanupQueue);
            }
        }

        Ok(Recalled {
            result,
            related_ids,
        })
    }

    fn list(&self, limit: usize, scope: ListScope) -> Result<Vec<Item>, BackendError> {
        self.with_db(|db| {
            db.list_items(Some(limit), scope)
                .map_err(failed("Failed to list items"))
        })
    }

    fn forget(&self, id: &str) -> Result<(), BackendError> {
        let current_pid = self.current_project_id();
        self.with_db(|db| {
            let graph = self.open_graph(db.path())?;

            if let Some(ref current_pid) = current_pid {
                match db.get_item(id).map_err(failed("Failed to look up item"))? {
                    Some(item) => {
                        if let Some(ref item_pid) = item.project_id
                            && item_pid != current_pid
                        {
                            return Err(BackendError::OtherProject(id.to_string()));
                        }
                    }
                    None => return Err(BackendError::NotFound(id.to_string())),
                }
            }

            match db
                .delete_item(id)
                .map_err(failed("Failed to delete item"))?
            {
                true => {
                    if let Err(e) = graph.remove_node(id) {
                        tracing::warn!("remove_node failed: {}", e);
                    }
                    Ok(())
                }
                false => Err(BackendError::NotFound(id.to_string())),
            }
        })
    }

    fn stats(&self) -> Result<DatabaseStats, BackendError> {
        self.with_db(|db| db.stats().map_err(failed("Failed to read statistics")))
    }

    fn export(&self, out: &mut dyn Write) -> Result<ExportStats, BackendError> {
        self.with_db(|db| {
            let db_file = db.path().to_path_buf();
            let graph = self.open_graph(&db_file)?;

            let mut items = db
                .list_items(None, ListScope::All)
                .map_err(failed("Failed to read items for export"))?;
            items.reverse();

            let edges = graph
                .export_edges()
                .map_err(failed("Failed to read graph edges for export"))?;
            let projects = crate::export_projects(&db_file)
                .map_err(failed("Failed to read projects for export"))?;

            for item in &items {
                let rec = ExportRecord::Item {
                    id: item.id.clone(),
                    content: item.content.clone(),
                    project_id: item.project_id.clone(),
                    created_at: item.created_at.timestamp(),
                };
                serde_json::to_writer(&mut *out, &rec)
                    .map_err(failed("Failed to serialize export record"))?;
                writeln!(out).map_err(failed("Failed to write export output"))?;
            }

            for edge in &edges {
                let rec = ExportRecord::Edge(edge.clone());
                serde_json::to_writer(&mut *out, &rec)
                    .map_err(failed("Failed to serialize export record"))?;
                writeln!(out).map_err(failed("Failed to write export output"))?;
            }

            for (path, project_id, created_at) in &projects {
                let rec = ExportRecord::Project {
                    path: path.clone(),
                    project_id: project_id.clone(),
                    created_at: *created_at,
                };
                serde_json::to_writer(&mut *out, &rec)
                    .map_err(failed("Failed to serialize export record"))?;
                writeln!(out).map_err(failed("Failed to write export output"))?;
            }

            Ok(ExportStats {
                items: items.len(),
                edges: edges.len(),
                projects: projects.len(),
            })
        })
    }

    fn import(&self, input: &mut dyn BufRead) -> Result<ImportStats, BackendError> {
        let embedder = self.embedder()?;
        let mut stats = ImportStats::default();

        self.with_db(|db| {
            let db_file = db.path().to_path_buf();
            let graph = self.open_graph(&db_file)?;

            let mut line = String::new();
            let mut line_no = 0usize;
            loop {
                line.clear();
                let n = input
                    .read_line(&mut line)
                    .map_err(failed("Failed to read import input"))?;
                if n == 0 {
                    break;
                }
                line_no += 1;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }

                let rec: ExportRecord =
                    serde_json::from_str(trimmed).map_err(|e| BackendError::Failed {
                        context: "Invalid JSONL record in import",
                        error: format!("line {line_no}: {e}"),
                    })?;

                match rec {
                    ExportRecord::Item {
                        id,
                        content,
                        project_id,
                        created_at,
                    } => {
                        if !is_valid_id(&id) {
                            return Err(BackendError::Failed {
                                context: "Invalid item ID in import",
                                error: format!("line {line_no}: {id}"),
                            });
                        }
                        if db
                            .get_item(&id)
                            .map_err(failed("Failed to check existing item"))?
                            .is_some()
                        {
                            stats.items_skipped += 1;
                            continue;
                        }
                        let dt = Utc
                            .timestamp_opt(created_at, 0)
                            .single()
                            .unwrap_or_else(Utc::now);
                        let item = Item {
                            id: id.clone(),
                            content,
                            embedding: Vec::new(),
                            project_id: project_id.clone(),
                            is_chunked: false,
                            created_at: dt,
                        };
                        db.store_item(item, &embedder)
                            .map_err(failed("Failed to store imported item"))?;
                        let _ = graph.add_node(&id, project_id.as_deref(), created_at);
                        stats.items_imported += 1;
                    }
                    ExportRecord::Edge(edge) => {
                        graph
                            .import_edge(&edge)
                            .map_err(failed("Failed to import graph edge"))?;
                        stats.edges_imported += 1;
                    }
                    ExportRecord::Project {
                        path,
                        project_id,
                        created_at,
                    } => {
                        crate::import_project(&db_file, &path, &project_id, created_at)
                            .map_err(failed("Failed to import project mapping"))?;
                        stats.projects_imported += 1;
                    }
                }
            }

            Ok(stats)
        })
    }

    fn migrate_project(&self, old_id: &str, new_id: &str) -> Result<(), BackendError> {
        self.with_db(|db| {
            db.migrate_project_id(old_id, new_id)
                .map_err(failed("Failed to migrate items"))?;
            let graph = self.open_graph(db.path())?;
            graph
                .migrate_project_id(old_id, new_id)
                .map_err(failed("Failed to migrate graph nodes"))?;
            Ok(())
        })
    }

    fn finish(&self) {
        if let Some(worker) = &self.background {
            worker.shutdown();
        }
    }
}

// ========== Recall Configuration & Pipeline ==========

/// Controls which graph and scoring features are enabled during recall.
/// Used by benchmarks to measure the impact of individual features.
pub struct RecallConfig {
    pub enable_graph_backfill: bool,
    pub enable_graph_expansion: bool,
    pub enable_co_access: bool,
    pub enable_decay_scoring: bool,
}

impl Default for RecallConfig {
    fn default() -> Self {
        Self {
            enable_graph_backfill: true,
            enable_graph_expansion: true,
            enable_co_access: true,
            enable_decay_scoring: true,
        }
    }
}

/// Result of a recall pipeline execution.
pub struct RecallResult {
    pub results: Vec<crate::item::SearchResult>,
    pub graph_expanded: Vec<Value>,
    pub suggested: Vec<Value>,
    /// Raw (pre-decay) similarity scores, keyed by item ID
    pub raw_similarities: HashMap<String, f32>,
}

/// Core recall pipeline: hybrid search, decay scoring, lazy graph backfill,
/// 1-hop graph expansion, and co-access suggestions.
pub fn recall_pipeline(
    db: &mut Database,
    graph: &GraphStore,
    embedder: &Embedder,
    query: &str,
    limit: usize,
    config: &RecallConfig,
) -> crate::Result<RecallResult> {
    let mut results = db.search_items(query, limit, embedder)?;

    if results.is_empty() {
        return Ok(RecallResult {
            results: Vec::new(),
            graph_expanded: Vec::new(),
            suggested: Vec::new(),
            raw_similarities: HashMap::new(),
        });
    }

    if config.enable_graph_backfill {
        for result in &results {
            if let Err(e) = graph.add_node(
                &result.id,
                result.project_id.as_deref(),
                result.created_at.timestamp(),
            ) {
                tracing::warn!("graph backfill failed: {}", e);
            }
        }
    }

    let mut raw_similarities: HashMap<String, f32> = HashMap::new();
    if config.enable_decay_scoring {
        let now = chrono::Utc::now().timestamp();
        for result in &mut results {
            raw_similarities.insert(result.id.clone(), result.similarity);
            let created_at = result.created_at.timestamp();
            result.similarity = score_with_decay(result.similarity, now, created_at).min(1.0);
        }
        results.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
    }

    let existing_ids: HashSet<String> = results.iter().map(|r| r.id.clone()).collect();

    let mut graph_expanded = Vec::new();
    if config.enable_graph_expansion {
        let top_ids: Vec<&str> = results.iter().take(5).map(|r| r.id.as_str()).collect();
        if let Ok(neighbors) = graph.get_neighbors(&top_ids, 0.5) {
            let neighbor_info: Vec<(String, String)> = neighbors
                .into_iter()
                .filter(|(id, _, _)| !existing_ids.contains(id))
                .map(|(id, rel_type, _)| (id, rel_type))
                .collect();

            let neighbor_ids: Vec<&str> = neighbor_info.iter().map(|(id, _)| id.as_str()).collect();
            if let Ok(items) = db.get_items_batch(&neighbor_ids) {
                let item_map: HashMap<&str, &Item> =
                    items.iter().map(|item| (item.id.as_str(), item)).collect();

                for (neighbor_id, rel_type) in &neighbor_info {
                    if let Some(item) = item_map.get(neighbor_id.as_str()) {
                        let sr = crate::item::SearchResult::from_item(item, 0.05);
                        let mut entry = json!({
                            "id": sr.id,
                            "similarity": "graph",
                            "created": sr.created_at.to_rfc3339(),
                            "graph_expanded": true,
                            "rel_type": rel_type,
                        });
                        let same_project = match (db.project_id(), item.project_id.as_deref()) {
                            (Some(current), Some(item_pid)) => current == item_pid,
                            (_, None) => true,
                            _ => false,
                        };
                        if same_project {
                            entry["content"] = json!(sr.content);
                        } else {
                            entry["cross_project"] = json!(true);
                        }
                        graph_expanded.push(entry);
                    }
                }
            }
        }
    }

    let mut suggested = Vec::new();
    if config.enable_co_access {
        let top3_ids: Vec<&str> = results.iter().take(3).map(|r| r.id.as_str()).collect();
        if let Ok(co_accessed) = graph.get_co_accessed(&top3_ids, 3) {
            let co_info: Vec<(String, i64)> = co_accessed
                .into_iter()
                .filter(|(id, _)| !existing_ids.contains(id))
                .collect();

            let co_ids: Vec<&str> = co_info.iter().map(|(id, _)| id.as_str()).collect();
            if let Ok(items) = db.get_items_batch(&co_ids) {
                let item_map: HashMap<&str, &Item> =
                    items.iter().map(|item| (item.id.as_str(), item)).collect();

                for (co_id, co_count) in &co_info {
                    if let Some(item) = item_map.get(co_id.as_str()) {
                        let same_project = match (db.project_id(), item.project_id.as_deref()) {
                            (Some(current), Some(item_pid)) => current == item_pid,
                            (_, None) => true,
                            _ => false,
                        };
                        let mut entry = json!({
                            "id": item.id,
                            "reason": format!("frequently recalled with result (co-accessed {} times)", co_count),
                        });
                        if same_project {
                            entry["content"] = json!(truncate(&item.content, 100));
                        } else {
                            entry["cross_project"] = json!(true);
                        }
                        suggested.push(entry);
                    }
                }
            }
        }
    }

    Ok(RecallResult {
        results,
        graph_expanded,
        suggested,
        raw_similarities,
    })
}

pub(crate) fn truncate(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else if max_len <= 3 {
        s.chars().take(max_len).collect()
    } else {
        let cut = s
            .char_indices()
            .nth(max_len - 3)
            .map(|(i, _)| i)
            .unwrap_or(s.len());
        format!("{}...", &s[..cut])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::EmbeddingModel;

    #[test]
    fn test_truncate_small_max_len_and_unicode() {
        assert_eq!(truncate("hello", 0), "");
        assert_eq!(truncate("hello", 1), "h");
        assert_eq!(truncate("hello", 2), "he");
        assert_eq!(truncate("hello", 3), "hel");
        assert_eq!(truncate("hi", 3), "hi");
        assert_eq!(truncate("hello", 5), "hello");
        assert_eq!(truncate("hello!", 5), "he...");
        assert_eq!(truncate("héllo wörld", 5), "hé...");
        assert_eq!(truncate("日本語テスト", 4), "日...");
    }

    #[test]
    fn test_stats_list_forget_and_export_do_not_load_embedder() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("sand.db");

        {
            let mut db = Database::open(&db_path, Some("proj-a".into())).unwrap();
            let mut item = Item::new("project a secret").with_project_id("proj-a");
            item.embedding = vec![1.0, 0.0, 0.0, 0.0];
            db.insert_item_and_chunks(&item, &[]).unwrap();

            let graph = GraphStore::open(&db_path).unwrap();
            graph
                .add_node(&item.id, Some("proj-a"), 1700000000)
                .unwrap();
        }

        let backend_b = LocalBackend::new(db_path.clone(), Some("proj-b".into()));
        assert_eq!(backend_b.stats().unwrap().item_count, 1);
        let all = backend_b.list(10, ListScope::All).unwrap();
        assert_eq!(all.len(), 1);

        let err = backend_b.forget(&all[0].id).unwrap_err();
        assert!(matches!(err, BackendError::OtherProject(_)));

        let mut buf = Vec::new();
        let exp = backend_b.export(&mut buf).unwrap();
        assert_eq!(exp.items, 1);

        let backend_a = LocalBackend::new(db_path, Some("proj-a".into()));
        backend_a.forget(&all[0].id).unwrap();
        assert_eq!(backend_a.stats().unwrap().item_count, 0);
    }

    #[test]
    fn test_set_workspace_root_switches_project_dynamically() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("sand.db");
        let dir_a = tmp.path().join("ws_a");
        let dir_b = tmp.path().join("ws_b");
        std::fs::create_dir(&dir_a).unwrap();
        std::fs::create_dir(&dir_b).unwrap();

        let backend = LocalBackend::new(db_path, None);
        assert!(backend.project_id().is_none());

        backend.set_workspace_root(Some(&dir_a));
        let pid_a = backend.project_id().unwrap();

        backend.set_workspace_root(Some(&dir_b));
        let pid_b = backend.project_id().unwrap();
        assert_ne!(pid_a, pid_b);

        backend.set_workspace_root(None);
        assert!(backend.project_id().is_none());
    }

    #[test]
    #[ignore] // requires model download
    fn test_existing_minilm_db_keeps_using_minilm_when_default_is_mdbr() {
        let tmp = tempfile::TempDir::new().unwrap();
        let minilm_path = tmp.path().join("legacy_1_0.db");
        let fresh_path = tmp.path().join("fresh_1_1.db");

        // Simulate a sand 1.0.0 database created with all-MiniLM-L6-v2
        {
            let minilm = Embedder::with_embedding_model(EmbeddingModel::AllMiniLmL6V2).unwrap();
            let mut db = Database::open(&minilm_path, None).unwrap();
            db.store_item(Item::new("PostgreSQL runs on port 5432"), &minilm)
                .unwrap();
        }

        // Opening with LocalBackend (no SAND_EMBEDDING_MODEL set) must auto-select all-MiniLM-L6-v2!
        let legacy_backend = LocalBackend::new(minilm_path.clone(), None);
        let recalled = legacy_backend
            .recall("which port is Postgres on", 5)
            .unwrap();
        assert_eq!(recalled.result.results.len(), 1);
        legacy_backend
            .store(StoreRequest {
                content: "Redis runs on port 6379".into(),
                scope: StoreScope::Global,
                replace_id: None,
                created_at: None,
            })
            .unwrap();
        assert_eq!(
            Database::open(&minilm_path, None)
                .unwrap()
                .recorded_model()
                .unwrap()
                .as_deref(),
            Some("all-MiniLM-L6-v2")
        );

        // Meanwhile a brand-new database automatically uses the new default (mdbr-leaf-ir)!
        let fresh_backend = LocalBackend::new(fresh_path.clone(), None);
        fresh_backend
            .store(StoreRequest {
                content: "New database defaults to mdbr-leaf-ir".into(),
                scope: StoreScope::Global,
                replace_id: None,
                created_at: None,
            })
            .unwrap();
        assert_eq!(
            Database::open(&fresh_path, None)
                .unwrap()
                .recorded_model()
                .unwrap()
                .as_deref(),
            Some("mdbr-leaf-ir")
        );
    }

    #[test]
    #[ignore] // requires model download
    fn test_recall_keeps_the_newer_version_first_when_asked_again() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("sand.db");
        let embedder = Embedder::new().unwrap();
        let mut db = Database::open(&db_path, None).unwrap();

        let mut old = Item::new("Project uses React 16.8.0");
        old.created_at = chrono::Utc::now() - chrono::Duration::days(60);
        db.store_item(old, &embedder).unwrap();

        let new_id = db
            .store_item(Item::new("React upgraded to 18.2.0"), &embedder)
            .unwrap()
            .id;
        drop(db);

        let backend = LocalBackend::new(db_path, None);
        for attempt in 1..=2 {
            let recalled = backend
                .recall("what version of React does the project use", 2)
                .unwrap();
            assert_eq!(recalled.result.results[0].id, new_id, "recall {attempt}");
        }
    }

    #[test]
    #[ignore] // requires model download
    fn test_export_and_import_roundtrip() {
        let tmp = tempfile::TempDir::new().unwrap();
        let src_path = tmp.path().join("src.db");
        let dst_path = tmp.path().join("dst.db");

        let src = LocalBackend::new(src_path, Some("proj-1".into()));
        let s1 = src
            .store(StoreRequest {
                content: "Always run nix flake check before pushing".into(),
                scope: StoreScope::Project,
                replace_id: None,
                created_at: None,
            })
            .unwrap();
        let s2 = src
            .store(StoreRequest {
                content: "User prefers concise markdown replies".into(),
                scope: StoreScope::Global,
                replace_id: None,
                created_at: None,
            })
            .unwrap();

        let mut exported = Vec::new();
        let exp_stats = src.export(&mut exported).unwrap();
        assert_eq!(exp_stats.items, 2);

        let dst = LocalBackend::new(dst_path, Some("proj-1".into()));
        let imp_stats = dst.import(&mut std::io::Cursor::new(&exported)).unwrap();
        assert_eq!(imp_stats.items_imported, 2);
        assert_eq!(imp_stats.items_skipped, 0);

        let imp_again = dst.import(&mut std::io::Cursor::new(&exported)).unwrap();
        assert_eq!(imp_again.items_imported, 0);
        assert_eq!(imp_again.items_skipped, 2);

        assert_eq!(dst.list(10, ListScope::Project).unwrap()[0].id, s1.id);
        assert_eq!(dst.list(10, ListScope::Global).unwrap()[0].id, s2.id);
    }
}
