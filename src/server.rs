//! Synchronous HTTP server (`sand serve`) exposing `/health`, `/v1/*` JSON/JSONL endpoints,
//! and stateless MCP Streamable HTTP (`POST /mcp`).

use std::io::{BufReader, Read};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::backend::wire::{
    ErrorResp, ForgetReq, ForgetResp, HealthResponse, ListReq, ListResp, RecallReq, RecallResp,
    StoreReq, StoreResp, WireItem, WireSearchResult,
};
use crate::backend::{Backend, BackendError, LocalBackend, ScopedBackend, StoreRequest};
use crate::db::is_valid_id;
use crate::mcp::{HttpMcpOutcome, RateLimitState, handle_http_mcp_body};

/// Default address `sand serve` listens on (`7263` spells `SAND`).
pub const DEFAULT_LISTEN: &str = "127.0.0.1:7263";

const WORKER_THREADS: usize = 4;
const MAX_SMALL_JSON_BYTES: usize = 64 * 1024;
const MAX_STORE_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_CONTENT_BYTES: usize = 1_000_000;
const MAX_QUERY_BYTES: usize = 10_000;
const MAX_MCP_BODY_BYTES: usize = 10 * 1024 * 1024;
const MAX_IMPORT_BYTES: u64 = 256 * 1024 * 1024;
const MAX_LIMIT: usize = 1_000;

/// Authentication settings for `sand serve`.
#[derive(Debug, Default, Clone)]
pub struct AuthConfig {
    /// Explicit token file (`--token-file` or `SAND_TOKEN_FILE`).
    pub token_file: Option<PathBuf>,
    /// Explicit token value (`SAND_TOKEN`).
    pub token: Option<String>,
    /// Explicitly disable authentication even on non-loopback addresses (`--no-auth`).
    pub no_auth: bool,
}

/// Resolve the active bearer token for `listen_addr`.
///
/// - `--no-auth`: disables auth.
/// - `--token-file` / `SAND_TOKEN_FILE` or `SAND_TOKEN`: enables auth (even on loopback).
/// - Loopback bind (`127.0.0.1` / `::1`) without token config: open by default.
/// - Non-loopback bind without token config: reuses or creates `<db_dir>/token` (`0600`).
pub fn resolve_server_token(
    listen_addr: SocketAddr,
    db_file: &Path,
    auth: &AuthConfig,
) -> Result<Option<String>> {
    if auth.no_auth {
        if !listen_addr.ip().is_loopback() {
            tracing::warn!(
                "Authentication disabled (--no-auth) on non-loopback address {}",
                listen_addr
            );
        }
        return Ok(None);
    }

    if let Some(ref path) = auth.token_file {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read token file {}", path.display()))?;
        let token = raw.trim().to_string();
        anyhow::ensure!(!token.is_empty(), "Token file {} is empty", path.display());
        return Ok(Some(token));
    }

    if let Some(ref raw) = auth.token
        && !raw.trim().is_empty()
    {
        return Ok(Some(raw.trim().to_string()));
    }

    if listen_addr.ip().is_loopback() {
        return Ok(None);
    }

    let token_dir = db_file
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let token_path = token_dir.join("token");

    if token_path.exists() {
        let raw = std::fs::read_to_string(&token_path)
            .with_context(|| format!("Failed to read {}", token_path.display()))?;
        let token = raw.trim().to_string();
        anyhow::ensure!(
            !token.is_empty(),
            "Token file {} is empty",
            token_path.display()
        );
        tracing::info!(
            "Authentication enabled (token from {})",
            token_path.display()
        );
        return Ok(Some(token));
    }

    std::fs::create_dir_all(token_dir)
        .with_context(|| format!("Failed to create {}", token_dir.display()))?;
    let token = format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    );
    write_secret_file(&token_path, &format!("{token}\n"))
        .with_context(|| format!("Failed to write {}", token_path.display()))?;

    let connect_host = if listen_addr.ip().is_unspecified() {
        "<server-host>".to_string()
    } else {
        listen_addr.ip().to_string()
    };
    eprintln!("Generated bearer token in {}", token_path.display());
    eprintln!("Connect clients with:");
    eprintln!(
        "  export SAND_URL=http://{}:{}",
        connect_host,
        listen_addr.port()
    );
    eprintln!("  export SAND_TOKEN={token}");

    Ok(Some(token))
}

fn write_secret_file(path: &Path, content: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(content.as_bytes())?;
    file.sync_all()
}

struct SharedState {
    backend: LocalBackend,
    token: Option<String>,
    mcp_rate_limit: Mutex<RateLimitState>,
}

/// Handle to a running `sand serve` instance (used both by CLI and integration tests).
pub struct ServerHandle {
    server: Arc<Server>,
    state: Arc<SharedState>,
    addr: SocketAddr,
    workers: Vec<JoinHandle<()>>,
}

impl ServerHandle {
    /// Start serving HTTP requests on `listen` (e.g. `"127.0.0.1:7263"` or `"127.0.0.1:0"`).
    pub fn start(listen: &str, backend: LocalBackend, auth: &AuthConfig) -> Result<Self> {
        let server = Server::http(listen)
            .map_err(|e| anyhow::anyhow!("Failed to bind HTTP server on {listen}: {e}"))?;
        let addr = server
            .server_addr()
            .to_ip()
            .ok_or_else(|| anyhow::anyhow!("Bound server has no IP socket address"))?;

        let db_file = PathBuf::from(backend.target_description());
        let token = resolve_server_token(addr, &db_file, auth)?;

        let server = Arc::new(server);
        let state = Arc::new(SharedState {
            backend,
            token,
            mcp_rate_limit: Mutex::new(RateLimitState::new()),
        });

        let mut workers = Vec::with_capacity(WORKER_THREADS);
        for idx in 0..WORKER_THREADS {
            let srv = server.clone();
            let st = state.clone();
            let handle = std::thread::Builder::new()
                .name(format!("sand-http-{idx}"))
                .spawn(move || {
                    for request in srv.incoming_requests() {
                        handle_request(&st, request);
                    }
                })
                .context("Failed to spawn HTTP worker thread")?;
            workers.push(handle);
        }

        Ok(Self {
            server,
            state,
            addr,
            workers,
        })
    }

    /// Bound socket address (useful when bound to port `0` in tests).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Whether bearer token authentication is active.
    pub fn has_auth(&self) -> bool {
        self.state.token.is_some()
    }

    /// Block until all worker threads exit.
    pub fn wait(mut self) {
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        self.state.backend.finish();
    }

    /// Stop accepting requests and wait for active workers and background jobs to finish.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        for _ in 0..self.workers.len() {
            self.server.unblock();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        self.state.backend.finish();
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        if !self.workers.is_empty() {
            self.stop_inner();
        }
    }
}

fn handle_request(state: &SharedState, request: Request) {
    let raw_url = request.url().to_string();
    let (path, query) = match raw_url.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw_url.as_str(), None),
    };
    let method = request.method().clone();

    // /health is always unauthenticated for monitoring probes
    if method == Method::Get && path == "/health" {
        let body = HealthResponse {
            status: "ok".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        };
        respond_json(request, 200, &body);
        return;
    }

    if let Some(ref expected) = state.token
        && !check_bearer_auth(&request, expected)
    {
        let err = ErrorResp {
            code: "unauthorized".to_string(),
            message: "Missing or invalid bearer token".to_string(),
            id: None,
        };
        let payload = serde_json::to_vec(&err).unwrap_or_default();
        let mut resp = Response::from_data(payload).with_status_code(StatusCode(401));
        if let Ok(h) = Header::from_bytes("Content-Type", "application/json") {
            resp.add_header(h);
        }
        if let Ok(h) = Header::from_bytes("WWW-Authenticate", "Bearer") {
            resp.add_header(h);
        }
        let _ = request.respond(resp);
        return;
    }

    match (&method, path) {
        (&Method::Post, "/v1/store") => handle_store(state, request),
        (&Method::Post, "/v1/recall") => handle_recall(state, request),
        (&Method::Post, "/v1/list") => handle_list(state, request),
        (&Method::Post, "/v1/forget") => handle_forget(state, request),
        (&Method::Get, "/v1/stats") => handle_stats(state, request),
        (&Method::Get, "/v1/export") => handle_export(state, request),
        (&Method::Post, "/v1/import") => handle_import(state, request),
        (&Method::Post, "/mcp") => handle_mcp_post(state, request, query),
        (&Method::Get, "/mcp") | (&Method::Delete, "/mcp") => {
            let mut resp = Response::empty(StatusCode(405));
            if let Ok(h) = Header::from_bytes("Allow", "POST") {
                resp.add_header(h);
            }
            let _ = request.respond(resp);
        }
        _ => respond_error(request, 404, "not_found", "Unknown endpoint", None),
    }
}

fn check_bearer_auth(request: &Request, expected: &str) -> bool {
    let Some(header) = request
        .headers()
        .iter()
        .find(|h| h.field.equiv("Authorization"))
    else {
        return false;
    };
    let val = header.value.as_str().trim();
    let provided = if val.len() > 7 && val[..7].eq_ignore_ascii_case("bearer ") {
        val[7..].trim()
    } else {
        return false;
    };
    crate::sha256_ct_eq(provided.as_bytes(), expected.as_bytes())
}

enum BodyReadError {
    TooLarge,
    Io(std::io::Error),
}

fn read_bounded_body(
    request: &mut Request,
    max_bytes: usize,
) -> std::result::Result<Vec<u8>, BodyReadError> {
    let mut buf = Vec::new();
    request
        .as_reader()
        .take((max_bytes + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(BodyReadError::Io)?;
    if buf.len() > max_bytes {
        return Err(BodyReadError::TooLarge);
    }
    Ok(buf)
}

fn parse_json_body<T: serde::de::DeserializeOwned>(
    request: &mut Request,
    max_bytes: usize,
) -> std::result::Result<T, (u16, &'static str, String)> {
    let bytes = match read_bounded_body(request, max_bytes) {
        Ok(b) => b,
        Err(BodyReadError::TooLarge) => {
            return Err((
                413,
                "payload_too_large",
                format!("Request exceeds {max_bytes} bytes"),
            ));
        }
        Err(BodyReadError::Io(e)) => {
            return Err((400, "bad_request", format!("Failed to read body: {e}")));
        }
    };
    serde_json::from_slice(&bytes).map_err(|e| (400, "bad_request", format!("Invalid JSON: {e}")))
}

fn validate_project_id(pid: Option<&str>) -> std::result::Result<(), (u16, &'static str, String)> {
    if let Some(id) = pid
        && !is_valid_id(id)
    {
        return Err((400, "bad_request", "Invalid project_id".to_string()));
    }
    Ok(())
}

fn handle_store(state: &SharedState, mut request: Request) {
    let req: StoreReq = match parse_json_body(&mut request, MAX_STORE_BODY_BYTES) {
        Ok(r) => r,
        Err((status, code, msg)) => return respond_error(request, status, code, &msg, None),
    };
    if let Err((status, code, msg)) = validate_project_id(req.project_id.as_deref()) {
        return respond_error(request, status, code, &msg, None);
    }
    if req.content.trim().is_empty() {
        return respond_error(
            request,
            400,
            "bad_request",
            "Content must not be empty",
            None,
        );
    }
    if req.content.len() > MAX_CONTENT_BYTES {
        return respond_error(
            request,
            413,
            "payload_too_large",
            &format!("Content exceeds {MAX_CONTENT_BYTES} bytes"),
            None,
        );
    }

    let store_req = StoreRequest {
        content: req.content,
        scope: req.scope,
        replace_id: req.replace_id,
        created_at: req.created_at,
    };

    match state
        .backend
        .store_for(req.project_id.as_deref(), store_req)
    {
        Ok(stored) => {
            let resp = StoreResp {
                id: stored.id,
                scope: stored.scope,
                potential_conflicts: stored.potential_conflicts,
                replaced_id: stored.replaced_id,
            };
            respond_json(request, 200, &resp);
        }
        Err(err) => respond_backend_error(request, err),
    }
}

fn handle_recall(state: &SharedState, mut request: Request) {
    let req: RecallReq = match parse_json_body(&mut request, MAX_SMALL_JSON_BYTES) {
        Ok(r) => r,
        Err((status, code, msg)) => return respond_error(request, status, code, &msg, None),
    };
    if let Err((status, code, msg)) = validate_project_id(req.project_id.as_deref()) {
        return respond_error(request, status, code, &msg, None);
    }
    if req.query.trim().is_empty() {
        return respond_error(request, 400, "bad_request", "Query must not be empty", None);
    }
    if req.query.len() > MAX_QUERY_BYTES {
        return respond_error(
            request,
            413,
            "payload_too_large",
            &format!("Query exceeds {MAX_QUERY_BYTES} bytes"),
            None,
        );
    }

    let limit = req.limit.clamp(1, MAX_LIMIT);
    match state
        .backend
        .recall_for(req.project_id.as_deref(), &req.query, limit)
    {
        Ok(recalled) => {
            let resp = RecallResp {
                results: recalled
                    .result
                    .results
                    .iter()
                    .map(WireSearchResult::from)
                    .collect(),
                graph_expanded: recalled.result.graph_expanded,
                suggested: recalled.result.suggested,
                raw_similarities: recalled.result.raw_similarities,
                related_ids: recalled.related_ids,
            };
            respond_json(request, 200, &resp);
        }
        Err(err) => respond_backend_error(request, err),
    }
}

fn handle_list(state: &SharedState, mut request: Request) {
    let req: ListReq = match parse_json_body(&mut request, MAX_SMALL_JSON_BYTES) {
        Ok(r) => r,
        Err((status, code, msg)) => return respond_error(request, status, code, &msg, None),
    };
    if let Err((status, code, msg)) = validate_project_id(req.project_id.as_deref()) {
        return respond_error(request, status, code, &msg, None);
    }

    let limit = req.limit.min(MAX_LIMIT);
    match state
        .backend
        .list_for(req.project_id.as_deref(), limit, req.scope)
    {
        Ok(items) => {
            let resp = ListResp {
                items: items.iter().map(WireItem::from).collect(),
            };
            respond_json(request, 200, &resp);
        }
        Err(err) => respond_backend_error(request, err),
    }
}

fn handle_forget(state: &SharedState, mut request: Request) {
    let req: ForgetReq = match parse_json_body(&mut request, MAX_SMALL_JSON_BYTES) {
        Ok(r) => r,
        Err((status, code, msg)) => return respond_error(request, status, code, &msg, None),
    };
    if let Err((status, code, msg)) = validate_project_id(req.project_id.as_deref()) {
        return respond_error(request, status, code, &msg, None);
    }
    if !is_valid_id(&req.id) {
        return respond_error(request, 404, "not_found", "Item not found", Some(req.id));
    }

    match state.backend.forget_for(req.project_id.as_deref(), &req.id) {
        Ok(()) => respond_json(request, 200, &ForgetResp { deleted: true }),
        Err(err) => respond_backend_error(request, err),
    }
}

fn handle_stats(state: &SharedState, request: Request) {
    match state.backend.stats() {
        Ok(stats) => respond_json(request, 200, &stats),
        Err(err) => respond_backend_error(request, err),
    }
}

fn handle_export(state: &SharedState, request: Request) {
    let mut buf = Vec::new();
    match state.backend.export(&mut buf) {
        Ok(_) => {
            let mut resp = Response::from_data(buf).with_status_code(StatusCode(200));
            if let Ok(h) = Header::from_bytes("Content-Type", "application/x-ndjson") {
                resp.add_header(h);
            }
            let _ = request.respond(resp);
        }
        Err(err) => respond_backend_error(request, err),
    }
}

fn handle_import(state: &SharedState, mut request: Request) {
    let mut reader = BufReader::new(request.as_reader().take(MAX_IMPORT_BYTES));
    match state.backend.import(&mut reader) {
        Ok(stats) => respond_json(request, 200, &stats),
        Err(BackendError::Failed { context, error }) if context.contains("Invalid") => {
            respond_error(
                request,
                400,
                "bad_request",
                &format!("{context}: {error}"),
                None,
            );
        }
        Err(err) => respond_backend_error(request, err),
    }
}

fn handle_mcp_post(state: &SharedState, mut request: Request, query: Option<&str>) {
    let project_id = match parse_query_project(query) {
        Ok(pid) => pid,
        Err((status, code, msg)) => return respond_error(request, status, code, &msg, None),
    };

    let bytes = match read_bounded_body(&mut request, MAX_MCP_BODY_BYTES) {
        Ok(b) => b,
        Err(BodyReadError::TooLarge) => {
            return respond_error(
                request,
                413,
                "payload_too_large",
                "MCP request too large",
                None,
            );
        }
        Err(BodyReadError::Io(e)) => {
            return respond_error(
                request,
                400,
                "bad_request",
                &format!("Failed to read body: {e}"),
                None,
            );
        }
    };

    let body_str = match std::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(_) => return respond_error(request, 400, "bad_request", "Body must be UTF-8", None),
    };

    let scoped = ScopedBackend::new(&state.backend, project_id);
    match handle_http_mcp_body(&scoped, &state.mcp_rate_limit, body_str) {
        HttpMcpOutcome::Json(json_str) => {
            let mut resp =
                Response::from_data(json_str.into_bytes()).with_status_code(StatusCode(200));
            if let Ok(h) = Header::from_bytes("Content-Type", "application/json") {
                resp.add_header(h);
            }
            let _ = request.respond(resp);
        }
        HttpMcpOutcome::Accepted => {
            let _ = request.respond(Response::empty(StatusCode(202)));
        }
    }
}

fn parse_query_project(
    query: Option<&str>,
) -> std::result::Result<Option<String>, (u16, &'static str, String)> {
    let Some(q) = query else {
        return Ok(None);
    };
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "project"
            && !v.is_empty()
        {
            if !is_valid_id(v) {
                return Err((
                    400,
                    "bad_request",
                    "Invalid project query parameter".to_string(),
                ));
            }
            return Ok(Some(v.to_string()));
        }
    }
    Ok(None)
}

fn respond_json<T: serde::Serialize>(request: Request, status: u16, body: &T) {
    let payload = serde_json::to_vec(body).unwrap_or_default();
    let mut resp = Response::from_data(payload).with_status_code(StatusCode(status));
    if let Ok(h) = Header::from_bytes("Content-Type", "application/json") {
        resp.add_header(h);
    }
    let _ = request.respond(resp);
}

fn respond_error(request: Request, status: u16, code: &str, message: &str, id: Option<String>) {
    let err = ErrorResp {
        code: code.to_string(),
        message: message.to_string(),
        id,
    };
    respond_json(request, status, &err);
}

fn respond_backend_error(request: Request, err: BackendError) {
    match err {
        BackendError::NotFound(id) => {
            respond_error(request, 404, "not_found", "Item not found", Some(id));
        }
        BackendError::OtherProject(id) => {
            respond_error(
                request,
                403,
                "other_project",
                "Cannot modify item from a different project",
                Some(id),
            );
        }
        BackendError::Failed { context, error } => {
            tracing::error!("{}: {}", context, error);
            respond_error(request, 500, "internal_error", context, None);
        }
    }
}
