//! Memory consolidation: auto-merging exact duplicates and linking related items.
//!
//! The MCP server runs consolidation on a background worker thread after store and
//! recall; the CLI runs one batch synchronously after a store that queued candidates.

use std::path::Path;

use rusqlite::{Connection, params};
use tracing::{debug, info, warn};

use crate::db::dot_product;
use crate::error::{Result, SandError};
use crate::graph::GraphStore;

/// A pending consolidation candidate.
#[derive(Debug, Clone)]
pub struct ConsolidationCandidate {
    pub item_id_a: String,
    pub item_id_b: String,
    pub similarity: f64,
}

/// Manages the consolidation queue in SQLite (`sand.db`).
pub struct ConsolidationQueue {
    conn: Connection,
}

impl ConsolidationQueue {
    /// Open or create the `consolidation_queue` table in the SQLite database at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path).map_err(|e| {
            SandError::Database(format!("Failed to open consolidation database: {}", e))
        })?;

        if let Err(e) = conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;") {
            tracing::warn!("Failed to set SQLite PRAGMAs (consolidation): {}", e);
        }

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS consolidation_queue (
                item_id_a TEXT NOT NULL,
                item_id_b TEXT NOT NULL,
                similarity REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at INTEGER NOT NULL,
                UNIQUE(item_id_a, item_id_b)
            );",
        )
        .map_err(|e| {
            SandError::Database(format!("Failed to create consolidation_queue table: {}", e))
        })?;

        Ok(Self { conn })
    }

    /// Enqueue a consolidation candidate (ignores duplicates).
    pub fn enqueue(&self, item_id_a: &str, item_id_b: &str, similarity: f64) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        let (a, b) = if item_id_a < item_id_b {
            (item_id_a, item_id_b)
        } else {
            (item_id_b, item_id_a)
        };

        self.conn
            .execute(
                "INSERT OR IGNORE INTO consolidation_queue (item_id_a, item_id_b, similarity, status, created_at)
                 VALUES (?1, ?2, ?3, 'pending', ?4)",
                params![a, b, similarity, now],
            )
            .map_err(|e| SandError::Database(format!("Failed to enqueue consolidation: {}", e)))?;

        debug!(
            "Enqueued consolidation: {} <-> {} (similarity: {:.2})",
            a, b, similarity
        );
        Ok(())
    }

    /// Fetch up to `limit` pending candidates, highest similarity first.
    pub fn fetch_pending(&self, limit: usize) -> Result<Vec<ConsolidationCandidate>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT item_id_a, item_id_b, similarity FROM consolidation_queue
                 WHERE status = 'pending'
                 ORDER BY similarity DESC
                 LIMIT ?1",
            )
            .map_err(|e| SandError::Database(format!("Failed to prepare fetch: {}", e)))?;

        let rows = stmt
            .query_map(params![limit as i64], |row| {
                Ok(ConsolidationCandidate {
                    item_id_a: row.get(0)?,
                    item_id_b: row.get(1)?,
                    similarity: row.get(2)?,
                })
            })
            .map_err(|e| SandError::Database(format!("Failed to fetch pending: {}", e)))?;

        let mut candidates = Vec::new();
        for row in rows {
            candidates.push(
                row.map_err(|e| SandError::Database(format!("Failed to read candidate: {}", e)))?,
            );
        }

        Ok(candidates)
    }

    /// Delete old entries to prevent unbounded queue growth:
    /// - Processed entries older than 7 days
    /// - Pending entries older than 30 days
    pub fn cleanup_processed(&self) -> Result<()> {
        let now = chrono::Utc::now().timestamp();
        let processed_cutoff = now - 7 * 86400;
        let pending_cutoff = now - 30 * 86400;
        self.conn
            .execute(
                "DELETE FROM consolidation_queue WHERE
                    (status != 'pending' AND created_at < ?1) OR
                    (status = 'pending' AND created_at < ?2)",
                params![processed_cutoff, pending_cutoff],
            )
            .map_err(|e| {
                SandError::Database(format!("Failed to cleanup consolidation queue: {}", e))
            })?;
        Ok(())
    }

    /// Mark a candidate as processed (`"merged"`, `"linked"`, or `"skipped"`).
    pub fn mark_processed(&self, item_id_a: &str, item_id_b: &str, status: &str) -> Result<()> {
        let (a, b) = if item_id_a < item_id_b {
            (item_id_a, item_id_b)
        } else {
            (item_id_b, item_id_a)
        };

        self.conn
            .execute(
                "UPDATE consolidation_queue SET status = ?1 WHERE item_id_a = ?2 AND item_id_b = ?3",
                params![status, a, b],
            )
            .map_err(|e| SandError::Database(format!("Failed to mark processed: {}", e)))?;

        Ok(())
    }
}

/// Process up to 5 pending consolidation candidates synchronously.
pub fn run_consolidation_batch(db_path: &Path, project_id: Option<String>) -> Result<()> {
    let queue = ConsolidationQueue::open(db_path)?;
    let candidates = queue.fetch_pending(5)?;
    if candidates.is_empty() {
        return Ok(());
    }

    info!("Processing {} consolidation candidates", candidates.len());
    let mut db = crate::Database::open(db_path, project_id)?;
    let graph = GraphStore::open(db_path)?;

    for candidate in &candidates {
        match process_candidate(&mut db, &graph, candidate) {
            Ok(status) => {
                if let Err(e) =
                    queue.mark_processed(&candidate.item_id_a, &candidate.item_id_b, status)
                {
                    warn!("mark_processed failed: {}", e);
                }
                info!(
                    "Consolidated {} <-> {}: {} (similarity: {:.2})",
                    candidate.item_id_a, candidate.item_id_b, status, candidate.similarity
                );
            }
            Err(e) => {
                warn!(
                    "Failed to consolidate {} <-> {}: {}",
                    candidate.item_id_a, candidate.item_id_b, e
                );
            }
        }
    }

    Ok(())
}

fn normalize_text(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Process a single consolidation candidate.
/// Returns `"merged"`, `"linked"`, or `"skipped"`.
fn process_candidate(
    db: &mut crate::Database,
    graph: &GraphStore,
    candidate: &ConsolidationCandidate,
) -> Result<&'static str> {
    let item_a = db.get_item(&candidate.item_id_a)?;
    let item_b = db.get_item(&candidate.item_id_b)?;

    let (Some(a), Some(b)) = (item_a, item_b) else {
        return Ok("skipped");
    };

    let fresh_similarity = if !a.embedding.is_empty() && !b.embedding.is_empty() {
        dot_product(&a.embedding, &b.embedding) as f64
    } else {
        candidate.similarity
    };

    // Only exact normalized-text duplicates in the same project are merged;
    // similar notes with different text stay and get linked.
    if normalize_text(&a.content) == normalize_text(&b.content) {
        if a.project_id != b.project_id {
            if let Err(e) =
                graph.add_related_edge(&a.id, &b.id, fresh_similarity, "cross_project_similar")
            {
                warn!("add_related_edge failed: {}", e);
            }
            return Ok("linked");
        }

        let (keep, remove) = if a.created_at >= b.created_at {
            (a, b)
        } else {
            (b, a)
        };

        if let Err(e) = graph.transfer_edges(&remove.id, &keep.id) {
            warn!("transfer_edges failed: {}", e);
        }

        if let Err(e) = graph.add_supersedes_edge(&keep.id, &remove.id) {
            warn!(
                "add_supersedes_edge failed, aborting merge to preserve lineage: {}",
                e
            );
            return Ok("linked");
        }

        if let Err(e) = db.delete_item(&remove.id) {
            warn!("delete_item failed: {}", e);
        }
        if let Err(e) = graph.remove_node(&remove.id) {
            warn!("remove_node failed: {}", e);
        }

        Ok("merged")
    } else {
        if let Err(e) = graph.add_related_edge(&a.id, &b.id, fresh_similarity, "similar") {
            warn!("add_related_edge failed: {}", e);
        }
        Ok("linked")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn test_cleanup_removes_old_pending_entries() {
        let tmp = NamedTempFile::new().unwrap();
        let queue = ConsolidationQueue::open(tmp.path()).unwrap();

        let old_ts = chrono::Utc::now().timestamp() - 31 * 86400;
        queue
            .conn
            .execute(
                "INSERT INTO consolidation_queue (item_id_a, item_id_b, similarity, status, created_at)
                 VALUES ('a', 'b', 0.9, 'pending', ?1)",
                params![old_ts],
            )
            .unwrap();

        queue.enqueue("c", "d", 0.9).unwrap();
        queue.cleanup_processed().unwrap();

        let remaining = queue.fetch_pending(10).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].item_id_a, "c");
    }

    #[test]
    fn test_enqueue_normalizes_order() {
        let tmp = NamedTempFile::new().unwrap();
        let queue = ConsolidationQueue::open(tmp.path()).unwrap();

        queue.enqueue("z", "a", 0.9).unwrap();
        let pending = queue.fetch_pending(10).unwrap();
        assert_eq!(pending[0].item_id_a, "a");
        assert_eq!(pending[0].item_id_b, "z");
    }
}
