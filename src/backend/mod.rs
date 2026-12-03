//! The operations the CLI and the MCP server run against a memory store.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

use crate::db::DatabaseStats;
use crate::item::{ConflictInfo, Item};
use crate::{ListScope, StoreScope};

mod local;
mod remote;
pub(crate) mod wire;

pub(crate) use local::truncate;
pub use local::{
    ExportStats, ImportStats, LocalBackend, RecallConfig, RecallResult, recall_pipeline,
};
pub use remote::{RemoteBackend, resolve_client_token};

/// A memory store as seen from one project, or from no project (global context).
pub trait Backend {
    /// Human-readable store location (database file path or server URL).
    fn target_description(&self) -> String;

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

    /// Export all items and graph edges as JSONL.
    fn export(&self, out: &mut dyn Write) -> Result<ExportStats, BackendError>;

    /// Import items (re-embedding with the active model) and graph edges from JSONL.
    fn import(&self, input: &mut dyn BufRead) -> Result<ImportStats, BackendError>;

    /// Wait for running background work before the process exits.
    fn finish(&self);
}

/// Runtime dispatch between [`LocalBackend`] and [`RemoteBackend`].
pub enum AnyBackend {
    Local(Box<LocalBackend>),
    Remote(RemoteBackend),
}

impl AnyBackend {
    pub fn is_remote(&self) -> bool {
        matches!(self, Self::Remote(_))
    }
}

impl Backend for AnyBackend {
    fn target_description(&self) -> String {
        match self {
            Self::Local(b) => b.target_description(),
            Self::Remote(b) => b.target_description(),
        }
    }

    fn project_id(&self) -> Option<String> {
        match self {
            Self::Local(b) => b.project_id(),
            Self::Remote(b) => b.project_id(),
        }
    }

    fn set_workspace_root(&self, root_dir: Option<&Path>) {
        match self {
            Self::Local(b) => b.set_workspace_root(root_dir),
            Self::Remote(b) => b.set_workspace_root(root_dir),
        }
    }

    fn store(&self, request: StoreRequest) -> Result<Stored, BackendError> {
        match self {
            Self::Local(b) => b.store(request),
            Self::Remote(b) => b.store(request),
        }
    }

    fn recall(&self, query: &str, limit: usize) -> Result<Recalled, BackendError> {
        match self {
            Self::Local(b) => b.recall(query, limit),
            Self::Remote(b) => b.recall(query, limit),
        }
    }

    fn list(&self, limit: usize, scope: ListScope) -> Result<Vec<Item>, BackendError> {
        match self {
            Self::Local(b) => b.list(limit, scope),
            Self::Remote(b) => b.list(limit, scope),
        }
    }

    fn forget(&self, id: &str) -> Result<(), BackendError> {
        match self {
            Self::Local(b) => b.forget(id),
            Self::Remote(b) => b.forget(id),
        }
    }

    fn stats(&self) -> Result<DatabaseStats, BackendError> {
        match self {
            Self::Local(b) => b.stats(),
            Self::Remote(b) => b.stats(),
        }
    }

    fn export(&self, out: &mut dyn Write) -> Result<ExportStats, BackendError> {
        match self {
            Self::Local(b) => b.export(out),
            Self::Remote(b) => b.export(out),
        }
    }

    fn import(&self, input: &mut dyn BufRead) -> Result<ImportStats, BackendError> {
        match self {
            Self::Local(b) => b.import(input),
            Self::Remote(b) => b.import(input),
        }
    }

    fn finish(&self) {
        match self {
            Self::Local(b) => b.finish(),
            Self::Remote(b) => b.finish(),
        }
    }
}

/// Per-request view over [`LocalBackend`] with an immutable `project_id` (used by `POST /mcp`).
pub struct ScopedBackend<'a> {
    backend: &'a LocalBackend,
    project_id: Option<String>,
}

impl<'a> ScopedBackend<'a> {
    pub fn new(backend: &'a LocalBackend, project_id: Option<String>) -> Self {
        Self {
            backend,
            project_id,
        }
    }
}

impl Backend for ScopedBackend<'_> {
    fn target_description(&self) -> String {
        self.backend.target_description()
    }

    fn project_id(&self) -> Option<String> {
        self.project_id.clone()
    }

    fn set_workspace_root(&self, _root_dir: Option<&Path>) {}

    fn store(&self, request: StoreRequest) -> Result<Stored, BackendError> {
        self.backend.store_for(self.project_id.as_deref(), request)
    }

    fn recall(&self, query: &str, limit: usize) -> Result<Recalled, BackendError> {
        self.backend
            .recall_for(self.project_id.as_deref(), query, limit)
    }

    fn list(&self, limit: usize, scope: ListScope) -> Result<Vec<Item>, BackendError> {
        self.backend
            .list_for(self.project_id.as_deref(), limit, scope)
    }

    fn forget(&self, id: &str) -> Result<(), BackendError> {
        self.backend.forget_for(self.project_id.as_deref(), id)
    }

    fn stats(&self) -> Result<DatabaseStats, BackendError> {
        self.backend.stats()
    }

    fn export(&self, out: &mut dyn Write) -> Result<ExportStats, BackendError> {
        self.backend.export(out)
    }

    fn import(&self, input: &mut dyn BufRead) -> Result<ImportStats, BackendError> {
        self.backend.import(input)
    }

    fn finish(&self) {}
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
    pub scope: StoreScope,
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
