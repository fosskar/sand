//! Graph store using SQLite for relationship tracking between memories.
//!
//! Lives in the same `sand.db` file as items and chunks, tracking `RELATED`,
//! `SUPERSEDES`, and `CO_ACCESSED` edges between memories.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::error::{Result, SandError};

/// Serializable graph edge for `sand export` / `sand import`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportEdge {
    pub from_id: String,
    pub to_id: String,
    pub edge_type: String,
    pub strength: f64,
    pub rel_type: String,
    pub count: i64,
    pub last_at: i64,
    pub created_at: i64,
}

/// SQLite-backed graph store for memory relationships.
pub struct GraphStore {
    conn: Connection,
}

impl GraphStore {
    /// Open or create the graph tables in the SQLite database at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let conn = Connection::open(path)
            .map_err(|e| SandError::Database(format!("Failed to open graph database: {}", e)))?;

        if let Err(e) = conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;") {
            tracing::warn!("Failed to set SQLite PRAGMAs (graph): {}", e);
        }

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS graph_nodes (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS graph_edges (
                from_id TEXT NOT NULL,
                to_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                strength REAL NOT NULL DEFAULT 0.0,
                rel_type TEXT NOT NULL DEFAULT '',
                count INTEGER NOT NULL DEFAULT 0,
                last_at INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                UNIQUE(from_id, to_id, edge_type)
            );

            CREATE INDEX IF NOT EXISTS idx_edges_from ON graph_edges(from_id, edge_type);
            CREATE INDEX IF NOT EXISTS idx_edges_to ON graph_edges(to_id, edge_type);",
        )
        .map_err(|e| SandError::Database(format!("Failed to create graph tables: {}", e)))?;

        Ok(Self { conn })
    }

    /// Add a Memory node to the graph.
    pub fn add_node(&self, id: &str, project_id: Option<&str>, created_at: i64) -> Result<()> {
        let pid = project_id.unwrap_or("");

        self.conn
            .execute(
                "INSERT OR IGNORE INTO graph_nodes (id, project_id, created_at) VALUES (?1, ?2, ?3)",
                params![id, pid, created_at],
            )
            .map_err(|e| SandError::Database(format!("Failed to add node: {}", e)))?;

        debug!("Added graph node: {}", id);
        Ok(())
    }

    /// Remove a Memory node and its edges from the graph.
    ///
    /// Preserves incoming `SUPERSEDES` edges (`to_id = id`) so provenance chains stay intact.
    pub fn remove_node(&self, id: &str) -> Result<()> {
        self.conn
            .execute(
                "DELETE FROM graph_edges WHERE from_id = ?1 OR (to_id = ?1 AND edge_type != 'supersedes')",
                params![id],
            )
            .map_err(|e| SandError::Database(format!("Failed to remove edges: {}", e)))?;

        self.conn
            .execute("DELETE FROM graph_nodes WHERE id = ?1", params![id])
            .map_err(|e| SandError::Database(format!("Failed to remove node: {}", e)))?;

        debug!("Removed graph node: {}", id);
        Ok(())
    }

    /// Add an undirected `RELATED` edge between two Memory nodes.
    ///
    /// Endpoint order is normalized (`a <= b`) so `(A, B)` and `(B, A)` do not duplicate.
    pub fn add_related_edge(
        &self,
        from_id: &str,
        to_id: &str,
        strength: f64,
        rel_type: &str,
    ) -> Result<()> {
        if from_id == to_id {
            return Ok(());
        }
        let (a, b) = if from_id <= to_id {
            (from_id, to_id)
        } else {
            (to_id, from_id)
        };
        let now = chrono::Utc::now().timestamp();

        self.conn
            .execute(
                "INSERT OR IGNORE INTO graph_edges (from_id, to_id, edge_type, strength, rel_type, created_at)
                 VALUES (?1, ?2, 'related', ?3, ?4, ?5)",
                params![a, b, strength, rel_type, now],
            )
            .map_err(|e| SandError::Database(format!("Failed to add related edge: {}", e)))?;

        debug!("Added RELATED edge: {} <-> {} ({})", a, b, rel_type);
        Ok(())
    }

    /// Add a directed `SUPERSEDES` edge from `new_id` to `old_id`.
    pub fn add_supersedes_edge(&self, new_id: &str, old_id: &str) -> Result<()> {
        let now = chrono::Utc::now().timestamp();

        self.conn
            .execute(
                "INSERT OR IGNORE INTO graph_edges (from_id, to_id, edge_type, strength, created_at)
                 VALUES (?1, ?2, 'supersedes', 1.0, ?3)",
                params![new_id, old_id, now],
            )
            .map_err(|e| SandError::Database(format!("Failed to add supersedes edge: {}", e)))?;

        debug!("Added SUPERSEDES edge: {} -> {}", new_id, old_id);
        Ok(())
    }

    /// Get deduplicated 1-hop live neighbors of `ids` via `RELATED` or `SUPERSEDES` edges.
    ///
    /// Excludes input IDs and dead/deleted nodes (e.g. targets of preserved `SUPERSEDES` edges).
    pub fn get_neighbors(
        &self,
        ids: &[&str],
        min_strength: f64,
    ) -> Result<Vec<(String, String, f64)>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let placeholders: Vec<String> = (1..=ids.len()).map(|i| format!("?{i}")).collect();
        let ph = placeholders.join(",");
        let strength_idx = ids.len() + 1;

        let sql = format!(
            "SELECT
                CASE WHEN e.from_id IN ({ph}) THEN e.to_id ELSE e.from_id END AS neighbor,
                CASE WHEN e.edge_type = 'related' THEN e.rel_type ELSE 'supersedes' END AS rtype,
                e.strength
             FROM graph_edges e
             WHERE (e.from_id IN ({ph}) OR e.to_id IN ({ph}))
               AND e.edge_type IN ('related', 'supersedes')
               AND e.strength >= ?{strength_idx}
               AND EXISTS (
                   SELECT 1 FROM graph_nodes gn
                   WHERE gn.id = CASE WHEN e.from_id IN ({ph}) THEN e.to_id ELSE e.from_id END
               )
             ORDER BY e.strength DESC
             LIMIT 100"
        );

        let mut stmt = self.conn.prepare(&sql).map_err(|e| {
            SandError::Database(format!("Failed to prepare neighbors query: {}", e))
        })?;

        let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        for id in ids {
            param_values.push(Box::new((*id).to_string()));
        }
        param_values.push(Box::new(min_strength));

        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            param_values.iter().map(|b| b.as_ref()).collect();

        let rows = stmt
            .query_map(params_ref.as_slice(), |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, f64>(2)?,
                ))
            })
            .map_err(|e| SandError::Database(format!("Failed to query neighbors: {}", e)))?;

        let input_set: HashSet<&str> = ids.iter().copied().collect();
        let mut seen: HashSet<String> = HashSet::new();
        let mut results = Vec::new();
        for row in rows {
            let r =
                row.map_err(|e| SandError::Database(format!("Failed to read neighbor: {}", e)))?;
            if !input_set.contains(r.0.as_str()) && seen.insert(r.0.clone()) {
                results.push(r);
            }
        }

        Ok(results)
    }

    /// Record co-access between pairs of top item IDs (at most top 3 to bound pair growth).
    pub fn record_co_access(&self, item_ids: &[String]) -> Result<()> {
        if item_ids.len() < 2 {
            return Ok(());
        }

        let item_ids = &item_ids[..item_ids.len().min(3)];
        let now = chrono::Utc::now().timestamp();

        for i in 0..item_ids.len() {
            for j in (i + 1)..item_ids.len() {
                if item_ids[i] == item_ids[j] {
                    continue;
                }
                let (a, b) = if item_ids[i] <= item_ids[j] {
                    (&item_ids[i], &item_ids[j])
                } else {
                    (&item_ids[j], &item_ids[i])
                };

                self.conn
                    .execute(
                        "INSERT INTO graph_edges (from_id, to_id, edge_type, count, last_at, created_at)
                         VALUES (?1, ?2, 'co_accessed', 1, ?3, ?3)
                         ON CONFLICT(from_id, to_id, edge_type)
                         DO UPDATE SET count = count + 1, last_at = ?3",
                        params![a, b, now],
                    )
                    .map_err(|e| {
                        SandError::Database(format!("Failed to record co-access: {}", e))
                    })?;
            }
        }

        Ok(())
    }

    /// Get live items frequently co-accessed with `ids`.
    pub fn get_co_accessed(&self, ids: &[&str], min_count: i64) -> Result<Vec<(String, i64)>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let placeholders: Vec<String> = (1..=ids.len()).map(|i| format!("?{i}")).collect();
        let ph = placeholders.join(",");
        let min_idx = ids.len() + 1;

        let sql = format!(
            "SELECT
                CASE WHEN e.from_id IN ({ph}) THEN e.to_id ELSE e.from_id END AS neighbor,
                e.count
             FROM graph_edges e
             WHERE (e.from_id IN ({ph}) OR e.to_id IN ({ph}))
               AND e.edge_type = 'co_accessed'
               AND e.count >= ?{min_idx}
               AND EXISTS (
                   SELECT 1 FROM graph_nodes gn
                   WHERE gn.id = CASE WHEN e.from_id IN ({ph}) THEN e.to_id ELSE e.from_id END
               )
             ORDER BY e.count DESC
             LIMIT 50"
        );

        let mut stmt = self.conn.prepare(&sql).map_err(|e| {
            SandError::Database(format!("Failed to prepare co-access query: {}", e))
        })?;

        let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        for id in ids {
            param_values.push(Box::new((*id).to_string()));
        }
        param_values.push(Box::new(min_count));

        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            param_values.iter().map(|b| b.as_ref()).collect();

        let rows = stmt
            .query_map(params_ref.as_slice(), |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })
            .map_err(|e| SandError::Database(format!("Failed to query co-access: {}", e)))?;

        let input_set: HashSet<&str> = ids.iter().copied().collect();
        let mut results = Vec::new();
        for row in rows {
            let r =
                row.map_err(|e| SandError::Database(format!("Failed to read co-access: {}", e)))?;
            if !input_set.contains(r.0.as_str()) {
                results.push(r);
            }
        }

        results.sort_by_key(|a| std::cmp::Reverse(a.1));
        let mut seen = HashSet::new();
        results.retain(|(id, _)| seen.insert(id.clone()));

        Ok(results)
    }

    /// Transfer `RELATED` edges from `from_id` to `to_id` (used during replace / merge).
    pub fn transfer_edges(&self, from_id: &str, to_id: &str) -> Result<()> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT from_id, to_id, strength, rel_type
                 FROM graph_edges
                 WHERE (from_id = ?1 OR to_id = ?1)
                   AND edge_type = 'related'
                   AND from_id != ?2 AND to_id != ?2",
            )
            .map_err(|e| SandError::Database(format!("Failed to prepare transfer query: {}", e)))?;

        let edges: Vec<(String, f64, String)> = stmt
            .query_map(params![from_id, to_id], |row| {
                let fid: String = row.get(0)?;
                let tid: String = row.get(1)?;
                let neighbor = if fid == from_id { tid } else { fid };
                Ok((neighbor, row.get(2)?, row.get(3)?))
            })
            .map_err(|e| SandError::Database(format!("Failed to query edges for transfer: {}", e)))?
            .filter_map(|r| match r {
                Ok(v) => Some(v),
                Err(e) => {
                    tracing::warn!("transfer_edges: failed to read row: {}", e);
                    None
                }
            })
            .collect();

        for (neighbor, strength, rel_type) in &edges {
            if let Err(e) = self.add_related_edge(to_id, neighbor, *strength, rel_type) {
                tracing::warn!("transfer edge to {} failed: {}", neighbor, e);
            }
        }

        Ok(())
    }

    /// Get deduplicated 1-hop live neighbors grouped by source ID.
    pub fn get_neighbors_mapped(
        &self,
        ids: &[&str],
        min_strength: f64,
    ) -> Result<HashMap<String, Vec<String>>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }

        let placeholders: Vec<String> = (1..=ids.len()).map(|i| format!("?{i}")).collect();
        let ph = placeholders.join(",");
        let strength_idx = ids.len() + 1;

        let sql = format!(
            "SELECT
                CASE WHEN e.from_id IN ({ph}) THEN e.from_id ELSE e.to_id END AS source,
                CASE WHEN e.from_id IN ({ph}) THEN e.to_id ELSE e.from_id END AS neighbor
             FROM graph_edges e
             WHERE (e.from_id IN ({ph}) OR e.to_id IN ({ph}))
               AND e.edge_type IN ('related', 'supersedes')
               AND e.strength >= ?{strength_idx}
               AND EXISTS (
                   SELECT 1 FROM graph_nodes gn
                   WHERE gn.id = CASE WHEN e.from_id IN ({ph}) THEN e.to_id ELSE e.from_id END
               )
             ORDER BY e.strength DESC
             LIMIT 500"
        );

        let mut stmt = self.conn.prepare(&sql).map_err(|e| {
            SandError::Database(format!("Failed to prepare neighbors_mapped query: {}", e))
        })?;

        let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        for id in ids {
            param_values.push(Box::new((*id).to_string()));
        }
        param_values.push(Box::new(min_strength));

        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            param_values.iter().map(|b| b.as_ref()).collect();

        let rows = stmt
            .query_map(params_ref.as_slice(), |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|e| SandError::Database(format!("Failed to query neighbors_mapped: {}", e)))?;

        let input_set: HashSet<&str> = ids.iter().copied().collect();
        let mut map: HashMap<String, Vec<String>> = HashMap::new();

        for row in rows {
            let (source, neighbor) = row.map_err(|e| {
                SandError::Database(format!("Failed to read neighbor_mapped: {}", e))
            })?;
            if !input_set.contains(neighbor.as_str()) {
                let entry = map.entry(source).or_default();
                if !entry.contains(&neighbor) {
                    entry.push(neighbor);
                }
            }
        }

        Ok(map)
    }

    /// Migrate all graph nodes from `old_id` to `new_id`.
    pub fn migrate_project_id(&self, old_id: &str, new_id: &str) -> Result<usize> {
        let updated = self
            .conn
            .execute(
                "UPDATE graph_nodes SET project_id = ?1 WHERE project_id = ?2",
                params![new_id, old_id],
            )
            .map_err(|e| SandError::Database(format!("Failed to migrate graph nodes: {}", e)))?;

        if updated > 0 {
            debug!(
                "Migrated {} graph nodes from project {} to {}",
                updated, old_id, new_id
            );
        }
        Ok(updated)
    }

    /// Export all graph edges for `sand export`.
    pub fn export_edges(&self) -> Result<Vec<ExportEdge>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT from_id, to_id, edge_type, strength, rel_type, count, last_at, created_at
                 FROM graph_edges
                 ORDER BY created_at ASC",
            )
            .map_err(|e| SandError::Database(format!("Failed to export edges: {}", e)))?;

        let rows = stmt
            .query_map([], |row| {
                Ok(ExportEdge {
                    from_id: row.get(0)?,
                    to_id: row.get(1)?,
                    edge_type: row.get(2)?,
                    strength: row.get(3)?,
                    rel_type: row.get(4)?,
                    count: row.get(5)?,
                    last_at: row.get(6)?,
                    created_at: row.get(7)?,
                })
            })
            .map_err(|e| SandError::Database(format!("Failed to export edges: {}", e)))?;

        let mut edges = Vec::new();
        for row in rows {
            edges
                .push(row.map_err(|e| SandError::Database(format!("Failed to read edge: {}", e)))?);
        }
        Ok(edges)
    }

    /// Import a single graph edge (idempotent via `INSERT OR IGNORE`).
    pub fn import_edge(&self, edge: &ExportEdge) -> Result<()> {
        self.conn
            .execute(
                "INSERT OR IGNORE INTO graph_edges
                 (from_id, to_id, edge_type, strength, rel_type, count, last_at, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    edge.from_id,
                    edge.to_id,
                    edge.edge_type,
                    edge.strength,
                    edge.rel_type,
                    edge.count,
                    edge.last_at,
                    edge.created_at,
                ],
            )
            .map_err(|e| SandError::Database(format!("Failed to import edge: {}", e)))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    fn open_test_graph() -> GraphStore {
        let tmp = NamedTempFile::new().unwrap();
        GraphStore::open(tmp.path()).unwrap()
    }

    #[test]
    fn test_get_neighbors_excludes_input_ids_and_deduplicates() {
        let graph = open_test_graph();
        let now = chrono::Utc::now().timestamp();
        for id in ["A", "B", "C"] {
            graph.add_node(id, Some("proj"), now).unwrap();
        }

        graph.add_related_edge("A", "B", 0.9, "test").unwrap();
        graph.add_related_edge("A", "C", 0.85, "test").unwrap();
        graph.add_related_edge("B", "C", 0.9, "test").unwrap();
        // Reversed direction must not create a duplicate edge
        graph.add_related_edge("C", "B", 0.9, "test").unwrap();

        let neighbors = graph.get_neighbors(&["A", "B"], 0.0).unwrap();
        let neighbor_ids: Vec<&str> = neighbors.iter().map(|(id, _, _)| id.as_str()).collect();
        assert_eq!(neighbor_ids, vec!["C"]);
    }

    #[test]
    fn test_co_access_normalized_direction() {
        let graph = open_test_graph();
        let now = chrono::Utc::now().timestamp();
        graph.add_node("Z", Some("proj"), now).unwrap();
        graph.add_node("A", Some("proj"), now).unwrap();

        graph
            .record_co_access(&["Z".to_string(), "A".to_string()])
            .unwrap();
        graph
            .record_co_access(&["A".to_string(), "Z".to_string()])
            .unwrap();

        let count: i64 = graph
            .conn
            .query_row(
                "SELECT COUNT(*) FROM graph_edges WHERE edge_type = 'co_accessed'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);

        let edge_count: i64 = graph
            .conn
            .query_row(
                "SELECT count FROM graph_edges WHERE edge_type = 'co_accessed'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(edge_count, 2);
    }

    #[test]
    fn test_transfer_edges_preserves_relationships() {
        let graph = open_test_graph();
        let now = chrono::Utc::now().timestamp();
        for id in ["old", "new", "friend"] {
            graph.add_node(id, Some("proj"), now).unwrap();
        }

        graph
            .add_related_edge("old", "friend", 0.9, "test")
            .unwrap();
        graph.transfer_edges("old", "new").unwrap();

        let neighbors = graph.get_neighbors(&["new"], 0.0).unwrap();
        let neighbor_ids: Vec<&str> = neighbors.iter().map(|(id, _, _)| id.as_str()).collect();
        assert_eq!(neighbor_ids, vec!["friend"]);
    }

    #[test]
    fn test_remove_node_preserves_supersedes_without_leaking_dead_neighbors() {
        let graph = open_test_graph();
        let now = chrono::Utc::now().timestamp();
        graph.add_node("new", Some("proj"), now).unwrap();
        graph.add_node("old", Some("proj"), now).unwrap();

        graph.add_supersedes_edge("new", "old").unwrap();
        graph.remove_node("old").unwrap();

        // SUPERSEDES edge stays for provenance
        let edges = graph.export_edges().unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].edge_type, "supersedes");

        // Dead node "old" must not appear in live neighbor queries
        assert!(graph.get_neighbors(&["new"], 0.0).unwrap().is_empty());
        assert!(
            graph
                .get_neighbors_mapped(&["new"], 0.0)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn test_get_neighbors_mapped() {
        let graph = open_test_graph();
        let now = chrono::Utc::now().timestamp();
        for id in ["A", "B", "C", "D"] {
            graph.add_node(id, Some("proj"), now).unwrap();
        }

        graph.add_related_edge("A", "C", 0.9, "test").unwrap();
        graph.add_related_edge("B", "D", 0.9, "test").unwrap();

        let map = graph.get_neighbors_mapped(&["A", "B"], 0.0).unwrap();
        assert_eq!(map.get("A").unwrap(), &vec!["C".to_string()]);
        assert_eq!(map.get("B").unwrap(), &vec!["D".to_string()]);
    }
}
