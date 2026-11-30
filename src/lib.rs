//! sand: Semantic memory for AI agents
//!
//! A local-first, MCP-native memory engine backed by a single SQLite database.
//!
//! ## Features
//!
//! - **Single-file SQLite storage** - Vectors, FTS5 BM25, graph, and project IDs in one ACID file
//! - **Local embeddings** - Runs locally via Candle, no API keys required
//! - **MCP-native** - 4 tools (`store`, `recall`, `list`, `forget`)
//! - **Project-aware** - Scoped memories with automatic project detection
//! - **Auto-chunking** - Long content is automatically chunked with contextual embeddings

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use uuid::Uuid;

pub mod backend;
pub mod chunker;
pub mod cli;
pub mod consolidation;
pub mod db;
pub mod embedder;
pub mod error;
pub mod graph;
pub mod item;
pub mod mcp;

pub use db::Database;
pub use embedder::Embedder;
pub use error::{Result, SandError};

/// Scope for storing items.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StoreScope {
    /// Store in project-local scope (with project_id)
    #[default]
    Project,
    /// Store in global scope (no project_id)
    Global,
}

impl std::str::FromStr for StoreScope {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "project" => Ok(StoreScope::Project),
            "global" => Ok(StoreScope::Global),
            _ => Err(format!(
                "Invalid store scope: {}. Use 'project' or 'global'",
                s
            )),
        }
    }
}

impl std::fmt::Display for StoreScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreScope::Project => write!(f, "project"),
            StoreScope::Global => write!(f, "global"),
        }
    }
}

/// Scope for listing items (recall always searches all with project scoping).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ListScope {
    /// List only project-local items
    #[default]
    Project,
    /// List only global items
    Global,
    /// List all items
    All,
}

impl std::str::FromStr for ListScope {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "project" => Ok(ListScope::Project),
            "global" => Ok(ListScope::Global),
            "all" => Ok(ListScope::All),
            _ => Err(format!(
                "Invalid list scope: {}. Use 'project', 'global', or 'all'",
                s
            )),
        }
    }
}

impl std::fmt::Display for ListScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ListScope::Project => write!(f, "project"),
            ListScope::Global => write!(f, "global"),
            ListScope::All => write!(f, "all"),
        }
    }
}

/// Get the central SQLite database path.
///
/// Returns `SAND_DB` if set and non-empty, else `~/.sand/sand.db`.
pub fn central_db_path() -> PathBuf {
    if let Ok(path) = std::env::var("SAND_DB")
        && !path.trim().is_empty()
    {
        return PathBuf::from(path);
    }

    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let db_path = home.join(".sand").join("sand.db");
    warn_if_legacy_store(&home, &db_path);
    db_path
}

/// Warn once on stderr if `sand.db` does not exist yet while a legacy LanceDB store does.
fn warn_if_legacy_store(home: &Path, db_path: &Path) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static WARNED: AtomicBool = AtomicBool::new(false);

    if db_path.exists() || WARNED.load(Ordering::Relaxed) {
        return;
    }

    for legacy in [
        home.join(".sand").join("data").join("items.lance"),
        home.join(".sediment").join("data").join("items.lance"),
    ] {
        if legacy.exists() && !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "sand: found legacy LanceDB store at {}, which is not read by SQLite-only sand. \
                 Export memories to JSONL with an older release and load them with `sand import`.",
                legacy.parent().unwrap_or(&legacy).display()
            );
            break;
        }
    }
}

/// Derive a stable project ID from the git repository's initial (root) commit hash.
///
/// Returns `Ok(Some(hash))` if `project_root` is inside a non-shallow git repo with >= 1 commit.
/// Returns `Ok(None)` if git is missing, the directory is not a git repo, shallow, or empty.
pub fn derive_git_root_commit(project_root: &Path) -> std::io::Result<Option<String>> {
    let shallow_check = match Command::new("git")
        .args(["rev-parse", "--is-shallow-repository"])
        .current_dir(project_root)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .output()
    {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };

    if shallow_check.status.success() {
        let stdout = String::from_utf8_lossy(&shallow_check.stdout);
        if stdout.trim() == "true" {
            return Ok(None);
        }
    }

    let output = match Command::new("git")
        .args(["rev-list", "--max-parents=0", "HEAD"])
        .current_dir(project_root)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .output()
    {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };

    if !output.status.success() {
        return Ok(None);
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let hash = stdout.lines().next().unwrap_or("").trim();

    if !hash.is_empty() && hash.len() <= 64 && hash.chars().all(|c| c.is_ascii_hexdigit()) {
        Ok(Some(hash.to_string()))
    } else {
        Ok(None)
    }
}

/// The project a working directory belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Project {
    /// Directory the ID belongs to
    pub root: PathBuf,
    pub id: String,
    /// UUID of a directory that became a git repository; its items still have to move to `id`
    pub migrate_from: Option<String>,
}

/// Find the project of `dir`.
///
/// In a git repository the ID is the root commit and nothing is stored. Elsewhere it is a UUID
/// in the `projects` table of `db_path`, owned by the nearest ancestor that has one.
pub fn resolve_project(dir: &Path, db_path: &Path) -> Result<Project> {
    let dir = std::fs::canonicalize(dir)?;
    let table = ProjectTable::open(db_path)?;

    if let Some(id) = derive_git_root_commit(&dir)? {
        let Some(git_root) = dir.ancestors().find(|d| d.join(".git").exists()) else {
            return Ok(Project {
                root: dir,
                id,
                migrate_from: None,
            });
        };
        let mut migrate_from = None;
        for level in dir.ancestors() {
            if let Some(stored) = table.get(level)? {
                if stored != id {
                    migrate_from = Some(stored);
                }
                break;
            }
            if level == git_root {
                break;
            }
        }
        return Ok(Project {
            root: git_root.to_path_buf(),
            id,
            migrate_from,
        });
    }

    let mut root = dir.as_path();
    for level in dir.ancestors() {
        if let Some(id) = table.get(level)? {
            return Ok(Project {
                root: level.to_path_buf(),
                id,
                migrate_from: None,
            });
        }
        if level.join(".git").exists() {
            root = level;
            break;
        }
    }
    Ok(Project {
        root: root.to_path_buf(),
        id: table.insert(root, &Uuid::new_v4().to_string())?,
        migrate_from: None,
    })
}

/// Record that the items of `old_id` were moved to `new_id`.
pub fn finish_project_migration(db_path: &Path, old_id: &str, new_id: &str) -> Result<()> {
    ProjectTable::open(db_path)?
        .conn
        .execute(
            "UPDATE projects SET project_id = ?1 WHERE project_id = ?2",
            rusqlite::params![new_id, old_id],
        )
        .map_err(|e| SandError::Database(format!("Failed to update project ids: {}", e)))?;
    Ok(())
}

/// Export all rows from the `projects` table as `(path, project_id, created_at)`.
pub fn export_projects(db_path: &Path) -> Result<Vec<(String, String, i64)>> {
    let table = ProjectTable::open(db_path)?;
    let mut stmt = table
        .conn
        .prepare("SELECT path, project_id, created_at FROM projects ORDER BY path ASC")
        .map_err(|e| SandError::Database(format!("Failed to export projects: {}", e)))?;
    let rows = stmt
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .map_err(|e| SandError::Database(format!("Failed to export projects: {}", e)))?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row.map_err(|e| SandError::Database(format!("Failed to read project: {}", e)))?);
    }
    Ok(out)
}

/// Import a single project mapping (idempotent via `INSERT OR IGNORE`).
pub fn import_project(db_path: &Path, path: &str, project_id: &str, created_at: i64) -> Result<()> {
    ProjectTable::open(db_path)?
        .conn
        .execute(
            "INSERT OR IGNORE INTO projects (path, project_id, created_at) VALUES (?1, ?2, ?3)",
            rusqlite::params![path, project_id, created_at],
        )
        .map_err(|e| SandError::Database(format!("Failed to import project: {}", e)))?;
    Ok(())
}

/// Lowercase hex SHA-256 of `bytes`.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Project IDs of directories outside git, stored in `sand.db`.
struct ProjectTable {
    conn: rusqlite::Connection,
}

impl ProjectTable {
    fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = rusqlite::Connection::open(db_path)
            .map_err(|e| SandError::Database(format!("Failed to open project table: {}", e)))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS projects (
                 path TEXT PRIMARY KEY,
                 project_id TEXT NOT NULL,
                 created_at INTEGER NOT NULL
             );",
        )
        .map_err(|e| SandError::Database(format!("Failed to create projects table: {}", e)))?;
        Ok(Self { conn })
    }

    fn get(&self, path: &Path) -> Result<Option<String>> {
        use rusqlite::OptionalExtension;
        self.conn
            .query_row(
                "SELECT project_id FROM projects WHERE path = ?1",
                [path.to_string_lossy()],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| SandError::Database(format!("Failed to read project id: {}", e)))
    }

    /// Store `id` for `path` unless a concurrent process stored one first; return the stored id.
    fn insert(&self, path: &Path, id: &str) -> Result<String> {
        self.conn
            .execute(
                "INSERT OR IGNORE INTO projects (path, project_id, created_at) VALUES (?1, ?2, ?3)",
                rusqlite::params![path.to_string_lossy(), id, chrono::Utc::now().timestamp()],
            )
            .map_err(|e| SandError::Database(format!("Failed to store project id: {}", e)))?;
        Ok(self.get(path)?.unwrap_or_else(|| id.to_string()))
    }
}

/// Apply similarity boosting based on project context.
///
/// - Same project: no change (identity)
/// - Different project: 0.875x penalty (12.5% spread)
/// - Global or no context: no change
pub fn boost_similarity(
    base: f32,
    mem_project: Option<&str>,
    current_project: Option<&str>,
) -> f32 {
    match (mem_project, current_project) {
        (Some(m), Some(c)) if m == c => base,
        (Some(_), Some(_)) => base * 0.875,
        _ => base,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_hex() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_project_id_outside_git_is_stable_without_marker() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db = tmp.path().join("sand.db");
        let dir = tmp.path().join("p");
        std::fs::create_dir(&dir).unwrap();
        let first = resolve_project(&dir, &db).unwrap();
        assert_eq!(resolve_project(&dir, &db).unwrap(), first);
        assert!(!dir.join(".sand").exists());
    }

    #[test]
    fn test_subdirectory_resolves_to_parent_project() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db = tmp.path().join("sand.db");
        let dir = tmp.path().join("p");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let parent = resolve_project(&dir, &db).unwrap();
        assert_eq!(resolve_project(&dir.join("sub"), &db).unwrap(), parent);
    }

    #[test]
    fn test_boost_similarity() {
        assert!((boost_similarity(0.5, Some("p1"), Some("p1")) - 0.5).abs() < 0.001);
        assert!((boost_similarity(0.5, Some("p1"), Some("p2")) - 0.4375).abs() < 0.001);
        assert!((boost_similarity(0.5, None, Some("p1")) - 0.5).abs() < 0.001);
    }

    fn git(dir: &Path, args: &[&str]) {
        let status = Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@test.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@test.com")
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed");
    }

    fn git_repo(dir: &Path) {
        git(dir, &["init", "--quiet"]);
        git(dir, &["commit", "--quiet", "--allow-empty", "-m", "init"]);
    }

    #[test]
    #[ignore] // requires git
    fn test_derive_git_root_commit_no_commits() {
        let tmp = tempfile::TempDir::new().unwrap();
        git(tmp.path(), &["init", "--quiet"]);
        assert!(derive_git_root_commit(tmp.path()).unwrap().is_none());
    }

    #[test]
    fn test_derive_git_root_commit_no_git() {
        let tmp = tempfile::TempDir::new().unwrap();
        assert!(derive_git_root_commit(tmp.path()).unwrap().is_none());
    }

    #[test]
    #[ignore] // requires git
    fn test_project_id_from_git_root_commit_stores_nothing() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db = tmp.path().join("sand.db");
        let dir = tmp.path().join("repo");
        std::fs::create_dir(&dir).unwrap();
        git_repo(&dir);
        let project = resolve_project(&dir, &db).unwrap();
        let id = derive_git_root_commit(&dir).unwrap().unwrap();
        assert_eq!(id.len(), 40);
        assert_eq!(project.id, id);
        let rows: i64 = ProjectTable::open(&db)
            .unwrap()
            .conn
            .query_row("SELECT count(*) FROM projects", [], |row| row.get(0))
            .unwrap();
        assert_eq!(rows, 0);
    }

    #[test]
    #[ignore] // requires git
    fn test_project_id_migration_uuid_to_git() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db = tmp.path().join("sand.db");
        let dir = tmp.path().join("repo");
        std::fs::create_dir(&dir).unwrap();
        let old = resolve_project(&dir, &db).unwrap().id;
        git_repo(&dir);

        let project = resolve_project(&dir, &db).unwrap();
        assert_eq!(project.migrate_from.as_deref(), Some(old.as_str()));
        finish_project_migration(&db, &old, &project.id).unwrap();
        assert_eq!(resolve_project(&dir, &db).unwrap().migrate_from, None);
    }

    #[test]
    #[ignore] // requires git
    fn test_shallow_clone_falls_back_to_uuid() {
        let tmp = tempfile::TempDir::new().unwrap();
        let origin_dir = tmp.path().join("origin");
        std::fs::create_dir(&origin_dir).unwrap();
        git_repo(&origin_dir);
        git(
            &origin_dir,
            &["commit", "--quiet", "--allow-empty", "-m", "second"],
        );

        let origin_url = format!("file://{}", origin_dir.display());
        git(
            tmp.path(),
            &["clone", "--quiet", "--depth=1", &origin_url, "shallow"],
        );

        assert!(
            derive_git_root_commit(&tmp.path().join("shallow"))
                .unwrap()
                .is_none()
        );
    }
}
