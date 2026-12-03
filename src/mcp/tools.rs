//! MCP Tool definitions for sand
//!
//! 4 tools: store, recall, list, forget

use serde::Deserialize;
use serde_json::{Value, json};

use crate::backend::{Backend, BackendError, StoreRequest, truncate};
use crate::{ListScope, StoreScope};

use super::protocol::{CallToolResult, Tool};
use super::server::ServerContext;

/// Get all available tools (4 total)
pub fn get_tools() -> Vec<Tool> {
    let store_schema = {
        #[allow(unused_mut)]
        let mut props = json!({
            "content": {
                "type": "string",
                "description": "The content to store"
            },
            "scope": {
                "type": "string",
                "enum": ["project", "global"],
                "default": "project",
                "description": "Where to store: 'project' (facts specific to the current repository) or 'global' (everything else: user preferences and general knowledge that applies across projects)"
            },
            "replace_id": {
                "type": "string",
                "description": "ID of an existing item to replace. Atomically stores new content and deletes the old item, preserving graph lineage."
            }
        });

        #[cfg(feature = "bench")]
        {
            props.as_object_mut().unwrap().insert(
                "created_at".to_string(),
                json!({
                    "type": "number",
                    "description": "Override creation timestamp (Unix seconds). Benchmark builds only."
                }),
            );
        }

        json!({
            "type": "object",
            "properties": props,
            "required": ["content"]
        })
    };

    vec![
        Tool {
            name: "store".to_string(),
            description: "Store content in the user's long-term memory, shared by all agents and sessions. Call this without being asked when the user states a preference or decision, says to remember something, or you learn a durable non-obvious fact. Use scope 'global' for anything not specific to the current repository: facts about the user, their preferences, and general knowledge such as how a tool or language behaves. Use the default 'project' scope for facts about the current repository. Long content is automatically chunked for better search. Use replace_id to atomically replace an existing item.".to_string(),
            input_schema: store_schema,
        },
        Tool {
            name: "recall".to_string(),
            description: "Search the user's long-term memory by semantic similarity and BM25 keywords, across project and global items. Call this at the start of a conversation and before work where earlier context could matter: user preferences, prior decisions, project conventions. Returns matching items with relevant excerpts for chunked content.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for (hybrid semantic + keyword search)"
                    },
                    "limit": {
                        "type": "number",
                        "default": 5,
                        "description": "Maximum number of results"
                    }
                },
                "required": ["query"]
            }),
        },
        Tool {
            name: "list".to_string(),
            description: "List stored items (newest first).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "number",
                        "default": 10,
                        "description": "Maximum number of results"
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["project", "global", "all"],
                        "default": "project",
                        "description": "Which items to list: 'project', 'global', or 'all'"
                    }
                }
            }),
        },
        Tool {
            name: "forget".to_string(),
            description: "Delete a stored item by its ID.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "The item ID to delete"
                    }
                },
                "required": ["id"]
            }),
        },
    ]
}

// ========== Parameter Structs ==========

#[derive(Debug, Deserialize)]
pub struct StoreParams {
    pub content: String,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub replace_id: Option<String>,
    #[cfg(feature = "bench")]
    #[serde(default)]
    pub created_at: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct RecallParams {
    pub query: String,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct ListParams {
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub scope: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ForgetParams {
    pub id: String,
}

// ========== Tool Execution ==========

pub fn execute_tool<B: Backend>(
    ctx: &ServerContext<B>,
    name: &str,
    args: Option<Value>,
) -> CallToolResult {
    execute_tool_on(&ctx.backend, name, args)
}

pub fn execute_tool_on(backend: &impl Backend, name: &str, args: Option<Value>) -> CallToolResult {
    // SQLite busy_timeout=5000 handles lock contention natively at the C level;
    // we do not wrap tool calls in application-level retries so `store` stays strictly once.
    match name {
        "store" => execute_store(backend, args),
        "recall" => execute_recall(backend, args),
        "list" => execute_list(backend, args),
        "forget" => execute_forget(backend, args),
        _ => CallToolResult::error(format!("Unknown tool: {}", name)),
    }
}

fn execute_store(backend: &impl Backend, args: Option<Value>) -> CallToolResult {
    let params: StoreParams = match args {
        Some(v) => match serde_json::from_value(v) {
            Ok(p) => p,
            Err(e) => {
                tracing::debug!("Parameter validation failed: {}", e);
                return CallToolResult::error("Invalid parameters");
            }
        },
        None => return CallToolResult::error("Missing parameters"),
    };

    if params.content.trim().is_empty() {
        return CallToolResult::error("Content must not be empty");
    }

    const MAX_CONTENT_BYTES: usize = 1_000_000;
    if params.content.len() > MAX_CONTENT_BYTES {
        return CallToolResult::error(format!(
            "Content too large: {} bytes (max {} bytes)",
            params.content.len(),
            MAX_CONTENT_BYTES
        ));
    }

    let scope = match params
        .scope
        .as_deref()
        .map(|s| s.parse::<StoreScope>())
        .transpose()
    {
        Ok(s) => s.unwrap_or(StoreScope::Project),
        Err(e) => return CallToolResult::error(e),
    };

    #[cfg(feature = "bench")]
    let created_at = params.created_at;
    #[cfg(not(feature = "bench"))]
    let created_at = None;

    let request = StoreRequest {
        content: params.content,
        scope,
        replace_id: params.replace_id,
        created_at,
    };

    match backend.store(request) {
        Ok(stored) => {
            let message = match stored.replaced_id {
                Some(ref old_id) => {
                    format!("Stored in {} scope (replaced {})", stored.scope, old_id)
                }
                None => format!("Stored in {} scope", stored.scope),
            };

            let mut result = json!({
                "success": true,
                "id": stored.id,
                "message": message
            });

            if stored.replaced_id.is_some() {
                result["replaced_id"] = json!(stored.replaced_id);
            }

            if !stored.potential_conflicts.is_empty() {
                let conflicts: Vec<Value> = stored
                    .potential_conflicts
                    .iter()
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "content": c.content,
                            "similarity": format!("{:.2}", c.similarity)
                        })
                    })
                    .collect();
                result["potential_conflicts"] = json!(conflicts);
            }

            CallToolResult::success(
                serde_json::to_string_pretty(&result)
                    .unwrap_or_else(|e| format!("{{\"error\": \"serialization failed: {}\"}}", e)),
            )
        }
        Err(e) => backend_error(e),
    }
}

fn execute_recall(backend: &impl Backend, args: Option<Value>) -> CallToolResult {
    let params: RecallParams = match args {
        Some(v) => match serde_json::from_value(v) {
            Ok(p) => p,
            Err(e) => {
                tracing::debug!("Parameter validation failed: {}", e);
                return CallToolResult::error("Invalid parameters");
            }
        },
        None => return CallToolResult::error("Missing parameters"),
    };

    if params.query.trim().is_empty() {
        return CallToolResult::error("Query must not be empty");
    }

    const MAX_QUERY_BYTES: usize = 10_000;
    if params.query.len() > MAX_QUERY_BYTES {
        return CallToolResult::error(format!(
            "Query too large: {} bytes (max {} bytes)",
            params.query.len(),
            MAX_QUERY_BYTES
        ));
    }

    let limit = params.limit.unwrap_or(5).min(100);

    let recalled = match backend.recall(&params.query, limit) {
        Ok(r) => r,
        Err(e) => return backend_error(e),
    };
    let recall_result = &recalled.result;
    let neighbors_map = &recalled.related_ids;

    if recall_result.results.is_empty() {
        return CallToolResult::success("No items found matching your query.");
    }

    let current_pid = backend.project_id();
    let formatted: Vec<Value> = recall_result
        .results
        .iter()
        .map(|r| {
            let mut obj = json!({
                "id": r.id,
                "content": r.content,
                "similarity": format!("{:.2}", r.similarity),
                "created": r.created_at.to_rfc3339(),
            });

            if let Some(&raw_sim) = recall_result.raw_similarities.get(&r.id)
                && (raw_sim - r.similarity).abs() > 0.001
            {
                obj["raw_similarity"] = json!(format!("{:.2}", raw_sim));
            }

            if let Some(ref excerpt) = r.relevant_excerpt {
                obj["relevant_excerpt"] = json!(excerpt);
            }

            if let Some(ref current_pid) = current_pid
                && let Some(ref item_pid) = r.project_id
                && item_pid != current_pid
            {
                obj["cross_project"] = json!(true);
            }

            if let Some(related) = neighbors_map.get(&r.id)
                && !related.is_empty()
            {
                obj["related_ids"] = json!(related);
            }

            obj
        })
        .collect();

    let mut result_json = json!({
        "count": recall_result.results.len(),
        "results": formatted
    });

    if !recall_result.graph_expanded.is_empty() {
        result_json["graph_expanded"] = json!(recall_result.graph_expanded);
    }

    if !recall_result.suggested.is_empty() {
        result_json["suggested"] = json!(recall_result.suggested);
    }

    CallToolResult::success(
        serde_json::to_string_pretty(&result_json)
            .unwrap_or_else(|e| format!("{{\"error\": \"serialization failed: {}\"}}", e)),
    )
}

fn execute_list(backend: &impl Backend, args: Option<Value>) -> CallToolResult {
    let params: ListParams =
        args.and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or(ListParams {
                limit: None,
                scope: None,
            });

    let limit = params.limit.unwrap_or(10).min(100);

    let default_scope = if backend.project_id().is_some() {
        ListScope::Project
    } else {
        ListScope::Global
    };

    let scope = match params
        .scope
        .as_deref()
        .map(|s| s.parse::<ListScope>())
        .transpose()
    {
        Ok(s) => s.unwrap_or(default_scope),
        Err(e) => return CallToolResult::error(e),
    };

    match backend.list(limit, scope) {
        Ok(items) => {
            if items.is_empty() {
                CallToolResult::success("No items stored yet.")
            } else {
                let formatted: Vec<Value> = items
                    .iter()
                    .map(|item| {
                        let content_preview = truncate(&item.content, 100);
                        let mut obj = json!({
                            "id": item.id,
                            "content": content_preview,
                            "created": item.created_at.to_rfc3339(),
                        });

                        if item.is_chunked {
                            obj["chunked"] = json!(true);
                        }

                        obj
                    })
                    .collect();

                let result = json!({
                    "count": items.len(),
                    "items": formatted
                });

                CallToolResult::success(
                    serde_json::to_string_pretty(&result).unwrap_or_else(|e| {
                        format!("{{\"error\": \"serialization failed: {}\"}}", e)
                    }),
                )
            }
        }
        Err(e) => backend_error(e),
    }
}

fn execute_forget(backend: &impl Backend, args: Option<Value>) -> CallToolResult {
    let params: ForgetParams = match args {
        Some(v) => match serde_json::from_value(v) {
            Ok(p) => p,
            Err(e) => {
                tracing::debug!("Parameter validation failed: {}", e);
                return CallToolResult::error("Invalid parameters");
            }
        },
        None => return CallToolResult::error("Missing parameters"),
    };

    match backend.forget(&params.id) {
        Ok(()) => {
            let result = json!({
                "success": true,
                "message": format!("Deleted item: {}", params.id)
            });
            CallToolResult::success(
                serde_json::to_string_pretty(&result)
                    .unwrap_or_else(|e| format!("{{\"error\": \"serialization failed: {}\"}}", e)),
            )
        }
        Err(e) => backend_error(e),
    }
}

/// Turn a backend error into a tool error. Internal details are logged to stderr
/// while only static context is returned to the MCP client.
fn backend_error(err: BackendError) -> CallToolResult {
    match err {
        BackendError::Failed { context, error } => {
            tracing::error!("{}: {}", context, error);
            CallToolResult::error(context)
        }
        err => CallToolResult::error(err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;
    use std::sync::Arc;

    use crate::backend::LocalBackend;

    const PROJECT_A: &str = "00000000000000000000000000000000000000aa";
    const PROJECT_B: &str = "00000000000000000000000000000000000000bb";

    fn setup_test_context() -> (ServerContext<LocalBackend>, tempfile::TempDir) {
        let tmp = tempfile::TempDir::new().unwrap();
        let ctx = test_context(tmp.path(), PROJECT_A);
        (ctx, tmp)
    }

    fn test_context(dir: &Path, project_id: &str) -> ServerContext<LocalBackend> {
        let embedder = Arc::new(crate::Embedder::new().unwrap());
        ServerContext::new(
            LocalBackend::new(dir.join("sand.db"), Some(project_id.to_string()))
                .with_background_work(embedder),
        )
    }

    fn store_id(result: &CallToolResult) -> String {
        assert!(
            result.is_error.is_none(),
            "store failed: {:?}",
            result.content
        );
        let parsed: Value = serde_json::from_str(&result.content[0].text).unwrap();
        parsed["id"].as_str().unwrap().to_string()
    }

    fn list_ids(ctx: &ServerContext<LocalBackend>, scope: &str) -> Vec<String> {
        let result = execute_tool(ctx, "list", Some(json!({ "scope": scope })));
        assert!(
            result.is_error.is_none(),
            "list failed: {:?}",
            result.content
        );
        let text = &result.content[0].text;
        if text == "No items stored yet." {
            return Vec::new();
        }
        let parsed: Value = serde_json::from_str(text).unwrap();
        parsed["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["id"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    #[ignore] // requires model download
    fn test_store_and_recall_roundtrip() {
        let (ctx, _tmp) = setup_test_context();

        let store_result = execute_tool(
            &ctx,
            "store",
            Some(json!({ "content": "Rust is a systems programming language" })),
        );
        assert!(store_result.is_error.is_none());

        let recall_result = execute_tool(
            &ctx,
            "recall",
            Some(json!({ "query": "systems programming language" })),
        );
        assert!(recall_result.is_error.is_none());
        assert!(
            recall_result.content[0]
                .text
                .contains("Rust is a systems programming language")
        );
    }

    #[test]
    #[ignore] // requires model download
    fn test_store_conflict_detection() {
        let (ctx, _tmp) = setup_test_context();

        execute_tool(
            &ctx,
            "store",
            Some(json!({ "content": "The quick brown fox jumps over the lazy dog" })),
        );

        let result = execute_tool(
            &ctx,
            "store",
            Some(json!({ "content": "The quick brown fox jumps over the lazy dog" })),
        );
        assert!(result.is_error.is_none());
        let parsed: Value = serde_json::from_str(&result.content[0].text).unwrap();
        assert!(parsed.get("potential_conflicts").is_some());
    }

    #[test]
    #[ignore] // requires model download
    fn test_forget_removes_item() {
        let (ctx, _tmp) = setup_test_context();

        let item_id = store_id(&execute_tool(
            &ctx,
            "store",
            Some(json!({ "content": "Item to be forgotten" })),
        ));

        let forget_result = execute_tool(&ctx, "forget", Some(json!({ "id": item_id })));
        assert!(forget_result.is_error.is_none());
        assert!(list_ids(&ctx, "project").is_empty());
    }

    #[test]
    #[ignore] // requires model download
    fn test_store_replace_id_and_cross_project_protection() {
        let tmp = tempfile::TempDir::new().unwrap();
        let ctx_a = test_context(tmp.path(), PROJECT_A);
        let ctx_b = test_context(tmp.path(), PROJECT_B);

        let old_id = store_id(&execute_tool(
            &ctx_a,
            "store",
            Some(json!({ "content": "Original content in project A" })),
        ));

        // Project B must NOT be able to replace Project A's item
        let cross_replace = execute_tool(
            &ctx_b,
            "store",
            Some(json!({
                "content": "Attempted cross-project overwrite",
                "replace_id": old_id
            })),
        );
        assert_eq!(cross_replace.is_error, Some(true));
        assert!(list_ids(&ctx_b, "project").is_empty());
        assert_eq!(list_ids(&ctx_a, "project"), vec![old_id.clone()]);

        // Same-project replace succeeds
        let replace_result = execute_tool(
            &ctx_a,
            "store",
            Some(json!({
                "content": "Updated replacement content",
                "replace_id": old_id
            })),
        );
        assert!(replace_result.is_error.is_none());
        let parsed: Value = serde_json::from_str(&replace_result.content[0].text).unwrap();
        assert_eq!(parsed["replaced_id"].as_str().unwrap(), old_id);
        assert_eq!(list_ids(&ctx_a, "project").len(), 1);
    }

    #[test]
    #[ignore] // requires model download
    fn test_store_global_scope_is_global() {
        let tmp = tempfile::TempDir::new().unwrap();
        let ctx = test_context(tmp.path(), PROJECT_A);

        let id = store_id(&execute_tool(
            &ctx,
            "store",
            Some(json!({ "content": "the user prefers tabs over spaces", "scope": "global" })),
        ));

        assert_eq!(list_ids(&ctx, "global"), vec![id.clone()]);
        assert!(list_ids(&ctx, "project").is_empty());
        assert_eq!(list_ids(&ctx, "all"), vec![id.clone()]);

        let ctx_b = test_context(tmp.path(), PROJECT_B);
        let recall = execute_tool(
            &ctx_b,
            "recall",
            Some(json!({ "query": "the user prefers tabs over spaces" })),
        );
        assert!(recall.is_error.is_none());
        let parsed: Value = serde_json::from_str(&recall.content[0].text).unwrap();
        let hit = parsed["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == id.as_str())
            .expect("recall should return the global item");
        assert!(hit.get("cross_project").is_none(), "got: {}", hit);

        let forget = execute_tool(&ctx_b, "forget", Some(json!({ "id": id })));
        assert!(forget.is_error.is_none());
        assert!(list_ids(&ctx_b, "all").is_empty());
    }

    #[test]
    #[ignore] // requires model download
    fn test_store_replace_id_invalid() {
        let (ctx, _tmp) = setup_test_context();

        let result = execute_tool(
            &ctx,
            "store",
            Some(json!({
                "content": "Content with bad replace_id",
                "replace_id": "not a valid id!@#$"
            })),
        );
        assert!(result.is_error.is_none());
        let parsed: Value = serde_json::from_str(&result.content[0].text).unwrap();
        assert!(parsed["success"].as_bool().unwrap());
        assert!(parsed.get("replaced_id").is_none());
    }
}
