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

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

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
pub mod server;

pub use db::Database;
pub use embedder::Embedder;
pub use error::{Result, SandError};

/// Scope for storing items.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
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

/// The git repository a working directory belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Project {
    /// Root directory of the repository
    pub root: PathBuf,
    /// Initial (root) commit hash of the repository
    pub id: String,
}

/// Find the git project of `dir`.
///
/// Inside a non-shallow git repository with at least one commit, returns its root directory and
/// initial commit hash (with nothing written to disk). Outside git, returns `Ok(None)` so
/// operations act in global scope.
pub fn resolve_project(dir: &Path) -> std::io::Result<Option<Project>> {
    let dir = std::fs::canonicalize(dir)?;
    let Some(id) = derive_git_root_commit(&dir)? else {
        return Ok(None);
    };
    let root = dir
        .ancestors()
        .find(|d| d.join(".git").exists())
        .map_or_else(|| dir.clone(), Path::to_path_buf);
    Ok(Some(Project { root, id }))
}

/// Lowercase hex SHA-256 of `bytes`.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Constant-time equality comparison via fixed-size SHA-256 digests (avoids timing & length leaks).
pub(crate) fn sha256_ct_eq(a: &[u8], b: &[u8]) -> bool {
    let da = Sha256::digest(a);
    let db = Sha256::digest(b);
    let mut diff = 0u8;
    for (&x, &y) in da.iter().zip(db.iter()) {
        diff |= x ^ y;
    }
    diff == 0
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
    fn test_sha256_ct_eq() {
        assert!(sha256_ct_eq(b"secret-token", b"secret-token"));
        assert!(!sha256_ct_eq(b"secret-token", b"secret-tokeN"));
        assert!(!sha256_ct_eq(b"secret-token", b"short"));
    }

    #[test]
    fn test_non_git_directory_resolves_to_global() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("p");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        assert_eq!(resolve_project(&dir).unwrap(), None);
        assert_eq!(resolve_project(&dir.join("sub")).unwrap(), None);
        assert!(!dir.join(".sand").exists());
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
    fn test_project_id_from_git_root_commit_and_subdir() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("repo");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        git_repo(&dir);
        let project = resolve_project(&dir).unwrap().unwrap();
        let id = derive_git_root_commit(&dir).unwrap().unwrap();
        assert_eq!(id.len(), 40);
        assert_eq!(project.id, id);
        assert_eq!(
            resolve_project(&dir.join("sub")).unwrap().as_ref(),
            Some(&project)
        );
    }

    #[test]
    #[ignore] // requires git
    fn test_shallow_clone_falls_back_to_global() {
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
            resolve_project(&tmp.path().join("shallow"))
                .unwrap()
                .is_none()
        );
    }
}
