//! Remote HTTP client backend (`RemoteBackend`) talking to `sand serve`.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::RwLock;
use std::time::Duration;

use anyhow::{Context, Result};
use ureq::{Agent, SendBody};

use super::local::{ExportRecord, ExportStats, ImportStats, RecallResult};
use super::wire::{
    ErrorResp, ForgetReq, ForgetResp, ListReq, ListResp, RecallReq, RecallResp, StoreReq, StoreResp,
};
use super::{Backend, BackendError, Recalled, StoreRequest, Stored, failed};
use crate::ListScope;
use crate::db::DatabaseStats;
use crate::item::Item;

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_GLOBAL_TIMEOUT: Duration = Duration::from_secs(30);
const BULK_GLOBAL_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_JSON_RESPONSE_BYTES: u64 = 32 * 1024 * 1024;

/// Resolve client bearer token from `SAND_TOKEN_FILE` or `SAND_TOKEN`.
pub fn resolve_client_token() -> Result<Option<String>> {
    if let Ok(path) = std::env::var("SAND_TOKEN_FILE")
        && !path.trim().is_empty()
    {
        let p = path.trim();
        let raw = std::fs::read_to_string(p)
            .with_context(|| format!("Failed to read SAND_TOKEN_FILE ({p})"))?;
        let token = raw.trim().to_string();
        anyhow::ensure!(!token.is_empty(), "SAND_TOKEN_FILE ({p}) is empty");
        return Ok(Some(token));
    }

    if let Ok(token) = std::env::var("SAND_TOKEN")
        && !token.trim().is_empty()
    {
        return Ok(Some(token.trim().to_string()));
    }

    Ok(None)
}

/// HTTP client implementation of [`Backend`] backed by a remote `sand serve` instance.
pub struct RemoteBackend {
    base_url: String,
    project_id: RwLock<Option<String>>,
    token: Option<String>,
    agent: Agent,
    bulk_agent: Agent,
}

impl RemoteBackend {
    /// Connect to `base_url` (e.g. `http://127.0.0.1:7263` or `https://sand.example.com`).
    pub fn new(
        base_url: impl Into<String>,
        project_id: Option<String>,
        token: Option<String>,
    ) -> Self {
        Self::with_timeouts(
            base_url,
            project_id,
            token,
            DEFAULT_CONNECT_TIMEOUT,
            DEFAULT_GLOBAL_TIMEOUT,
        )
    }

    /// Connect with custom connect and request timeouts (used by `sand hook recall`).
    pub fn with_timeouts(
        base_url: impl Into<String>,
        project_id: Option<String>,
        token: Option<String>,
        connect_timeout: Duration,
        global_timeout: Duration,
    ) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let agent = Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(connect_timeout))
            .timeout_global(Some(global_timeout))
            .build()
            .new_agent();
        let bulk_agent = Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(connect_timeout))
            .timeout_global(Some(BULK_GLOBAL_TIMEOUT))
            .build()
            .new_agent();

        Self {
            base_url,
            project_id: RwLock::new(project_id),
            token,
            agent,
            bulk_agent,
        }
    }

    fn current_project_id(&self) -> Option<String> {
        self.project_id
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    fn post_json<Req: serde::Serialize, Resp: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        body: &Req,
        context: &'static str,
    ) -> std::result::Result<Resp, BackendError> {
        let payload = serde_json::to_vec(body).map_err(failed(context))?;
        let mut req = self
            .agent
            .post(&self.url(path))
            .header("User-Agent", concat!("sand/", env!("CARGO_PKG_VERSION")))
            .header("Content-Type", "application/json");
        if let Some(ref token) = self.token {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }

        let resp = req.send(&payload[..]).map_err(failed(context))?;
        parse_response(resp, context)
    }

    fn get_json<Resp: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        context: &'static str,
    ) -> std::result::Result<Resp, BackendError> {
        let mut req = self
            .agent
            .get(&self.url(path))
            .header("User-Agent", concat!("sand/", env!("CARGO_PKG_VERSION")));
        if let Some(ref token) = self.token {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }

        let resp = req.call().map_err(failed(context))?;
        parse_response(resp, context)
    }
}

fn parse_response<Resp: serde::de::DeserializeOwned>(
    resp: ureq::http::Response<ureq::Body>,
    context: &'static str,
) -> std::result::Result<Resp, BackendError> {
    let status = resp.status().as_u16();
    let bytes = resp
        .into_body()
        .with_config()
        .limit(MAX_JSON_RESPONSE_BYTES)
        .read_to_vec()
        .map_err(failed(context))?;

    if (200..300).contains(&status) {
        return serde_json::from_slice(&bytes).map_err(failed(context));
    }

    Err(decode_http_error(status, &bytes, context))
}

fn decode_http_error(status: u16, bytes: &[u8], context: &'static str) -> BackendError {
    if let Ok(err) = serde_json::from_slice::<ErrorResp>(bytes) {
        match (status, err.code.as_str()) {
            (404, "not_found") => {
                if let Some(id) = err.id {
                    return BackendError::NotFound(id);
                }
            }
            (403, "other_project") => {
                if let Some(id) = err.id {
                    return BackendError::OtherProject(id);
                }
            }
            (401, _) => {
                return BackendError::Failed {
                    context: "Authentication failed",
                    error: err.message,
                };
            }
            _ => {}
        }
        return BackendError::Failed {
            context,
            error: format!("HTTP {status}: {}", err.message),
        };
    }

    let text = String::from_utf8_lossy(bytes);
    BackendError::Failed {
        context,
        error: format!("HTTP {status}: {}", text.trim()),
    }
}

impl Backend for RemoteBackend {
    fn target_description(&self) -> String {
        self.base_url.clone()
    }

    fn project_id(&self) -> Option<String> {
        self.current_project_id()
    }

    fn set_workspace_root(&self, root_dir: Option<&Path>) {
        let Some(dir) = root_dir else {
            *self.project_id.write().unwrap_or_else(|e| e.into_inner()) = None;
            tracing::info!("Workspace root cleared (global context)");
            return;
        };

        match crate::resolve_project(dir) {
            Ok(Some(project)) => {
                *self.project_id.write().unwrap_or_else(|e| e.into_inner()) =
                    Some(project.id.clone());
                tracing::info!(
                    "Workspace root updated: {:?} (project {})",
                    project.root,
                    project.id
                );
            }
            Ok(None) => {
                *self.project_id.write().unwrap_or_else(|e| e.into_inner()) = None;
                tracing::info!(
                    "Workspace root updated: {:?} (non-git directory, global context)",
                    dir
                );
            }
            Err(e) => {
                tracing::warn!("Failed to resolve workspace root {:?}: {}", dir, e);
            }
        }
    }

    fn store(&self, request: StoreRequest) -> std::result::Result<Stored, BackendError> {
        let req = StoreReq {
            project_id: self.current_project_id(),
            content: request.content,
            scope: request.scope,
            replace_id: request.replace_id,
            created_at: request.created_at,
        };
        let resp: StoreResp = self.post_json("/v1/store", &req, "Failed to store item")?;
        Ok(Stored {
            id: resp.id,
            scope: resp.scope,
            potential_conflicts: resp.potential_conflicts,
            replaced_id: resp.replaced_id,
        })
    }

    fn recall(&self, query: &str, limit: usize) -> std::result::Result<Recalled, BackendError> {
        let req = RecallReq {
            project_id: self.current_project_id(),
            query: query.to_string(),
            limit,
        };
        let resp: RecallResp = self.post_json("/v1/recall", &req, "Search failed")?;
        Ok(Recalled {
            result: RecallResult {
                results: resp
                    .results
                    .into_iter()
                    .map(|r| r.into_search_result())
                    .collect(),
                graph_expanded: resp.graph_expanded,
                suggested: resp.suggested,
                raw_similarities: resp.raw_similarities,
            },
            related_ids: resp.related_ids,
        })
    }

    fn list(&self, limit: usize, scope: ListScope) -> std::result::Result<Vec<Item>, BackendError> {
        let req = ListReq {
            project_id: self.current_project_id(),
            limit,
            scope,
        };
        let resp: ListResp = self.post_json("/v1/list", &req, "Failed to list items")?;
        Ok(resp.items.into_iter().map(|i| i.into_item()).collect())
    }

    fn forget(&self, id: &str) -> std::result::Result<(), BackendError> {
        let req = ForgetReq {
            project_id: self.current_project_id(),
            id: id.to_string(),
        };
        let _: ForgetResp = self.post_json("/v1/forget", &req, "Failed to delete item")?;
        Ok(())
    }

    fn stats(&self) -> std::result::Result<DatabaseStats, BackendError> {
        self.get_json("/v1/stats", "Failed to read statistics")
    }

    fn export(&self, out: &mut dyn Write) -> std::result::Result<ExportStats, BackendError> {
        let mut req = self
            .bulk_agent
            .get(&self.url("/v1/export"))
            .header("User-Agent", concat!("sand/", env!("CARGO_PKG_VERSION")));
        if let Some(ref token) = self.token {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }

        let resp = req.call().map_err(failed("Failed to export items"))?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            let bytes = resp
                .into_body()
                .with_config()
                .limit(MAX_JSON_RESPONSE_BYTES)
                .read_to_vec()
                .map_err(failed("Failed to read export error"))?;
            return Err(decode_http_error(status, &bytes, "Failed to export items"));
        }

        let mut reader = BufReader::new(resp.into_body().into_reader());
        let mut line = String::new();
        let mut stats = ExportStats::default();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(failed("Failed to read export stream"))?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if !trimmed.is_empty()
                && let Ok(rec) = serde_json::from_str::<ExportRecord>(trimmed)
            {
                match rec {
                    ExportRecord::Item { .. } => stats.items += 1,
                    ExportRecord::Edge(_) => stats.edges += 1,
                    ExportRecord::Project { .. } => {}
                }
            }
            out.write_all(line.as_bytes())
                .map_err(failed("Failed to write export output"))?;
        }
        Ok(stats)
    }

    fn import(&self, input: &mut dyn BufRead) -> std::result::Result<ImportStats, BackendError> {
        let mut req = self
            .bulk_agent
            .post(&self.url("/v1/import"))
            .header("User-Agent", concat!("sand/", env!("CARGO_PKG_VERSION")))
            .header("Content-Type", "application/x-ndjson");
        if let Some(ref token) = self.token {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }

        let resp = req
            .send(SendBody::from_reader(input))
            .map_err(failed("Failed to import items"))?;
        parse_response(resp, "Failed to import items")
    }

    fn finish(&self) {}
}
