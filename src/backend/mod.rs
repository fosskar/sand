//! The operations the CLI and the MCP server run against a memory store.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use crate::db::DatabaseStats;
use crate::item::{ConflictInfo, Item};
use crate::{ListScope, StoreScope};

mod local;

pub(crate) use local::truncate;
pub use local::{
    ExportStats, ImportStats, LocalBackend, RecallConfig, RecallResult, recall_pipeline,
};

/// A memory store as seen from one project, or from no project (global context).
pub trait Backend {
    /// Project the operations currently act for; `None` is the global context.
    fn project_id(&self) -> Option<String>;

    /// Dynamically switch the active workspace root directory (used by MCP `roots`).
    fn set_workspace_root(&self, root_dir: Option<&Path>);

    /// Store content, then merge or link near-duplicates queued for consolidation.
    fn store(&self, request: StoreRequest) -> Result<Stored, BackendError>;

    /// Search by semantic similarity + FTS5 BM25, with decay scoring and graph expansion.
    fn recall(&self, query: &str, limit: usize) -> Result<Recalled, BackendError>;

    fn list(&self, limit: usize, scope: ListScope) -> Result<Vec<Item>, BackendError>;

    /// Delete an item of this project or a global item.
    fn forget(&self, id: &str) -> Result<(), BackendError>;

    fn stats(&self) -> Result<DatabaseStats, BackendError>;

    /// Export all items, graph edges, and project mappings as JSONL.
    fn export(&self, out: &mut dyn Write) -> Result<ExportStats, BackendError>;

    /// Import items (re-embedding with the active model), graph edges, and project mappings from JSONL.
    fn import(&self, input: &mut dyn BufRead) -> Result<ImportStats, BackendError>;

    /// Move the items and graph nodes of project `old_id` to `new_id`.
    fn migrate_project(&self, old_id: &str, new_id: &str) -> Result<(), BackendError>;

    /// Wait for running background work before the process exits.
    fn finish(&self);
}

/// Content to store.
#[derive(Debug)]
pub struct StoreRequest {
    pub content: String,
    pub scope: StoreScope,
    /// Item the new one replaces: its graph edges move to the new item, then it is deleted.
    pub replace_id: Option<String>,
    /// Creation time in Unix seconds; honoured only in builds with the `bench` feature.
    pub created_at: Option<i64>,
}

#[derive(Debug)]
pub struct Stored {
    pub id: String,
    pub potential_conflicts: Vec<ConflictInfo>,
    /// Set when `replace_id` named an item that was deleted.
    pub replaced_id: Option<String>,
}

pub struct Recalled {
    pub result: RecallResult,
    /// Live graph neighbours of each result, keyed by result ID.
    pub related_ids: HashMap<String, Vec<String>>,
}

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    /// `context` names the failed step without internals; `error` has the details.
    #[error("{context}: {error}")]
    Failed {
        context: &'static str,
        error: String,
    },
    #[error("Item not found: {0}")]
    NotFound(String),
    #[error("Cannot modify item {0} from a different project")]
    OtherProject(String),
}

/// Map an error to `BackendError::Failed` with `context`.
fn failed<E: std::fmt::Display>(context: &'static str) -> impl FnOnce(E) -> BackendError {
    move |error| BackendError::Failed {
        context,
        error: error.to_string(),
    }
}
