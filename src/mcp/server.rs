//! MCP Server implementation (synchronous JSON-RPC 2.0 over stdio, with dynamic `roots`).

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::backend::Backend;
use crate::embedder::EmbeddingModel;

use super::protocol::{
    CallToolParams, INVALID_PARAMS, INVALID_REQUEST, IncomingMessage, InitializeResult,
    ListRootsResult, ListToolsResult, MCP_VERSION, METHOD_NOT_FOUND, OutboundRequest, PARSE_ERROR,
    Response, ServerCapabilities, ServerInfo, ToolsCapability,
};
use super::tools::{execute_tool, execute_tool_on, get_tools};

const ROOTS_REQ_PREFIX: &str = "sand-roots-";

/// Rate limiter state, protected by a mutex to avoid race conditions
/// between window reset and count increment.
pub struct RateLimitState {
    pub window_start_ms: u64,
    pub count: u64,
}

impl RateLimitState {
    pub fn new() -> Self {
        Self {
            window_start_ms: 0,
            count: 0,
        }
    }
}

impl Default for RateLimitState {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome of handling a stateless MCP Streamable HTTP `POST /mcp` request body.
pub enum HttpMcpOutcome {
    /// Return `200 OK` with `application/json` body.
    Json(String),
    /// Notification or client response accepted with no reply body (`202 Accepted`).
    Accepted,
}

/// Handle a JSON-RPC 2.0 body (single message or batch) for stateless HTTP `POST /mcp`.
pub fn handle_http_mcp_body(
    backend: &impl Backend,
    rate_limit: &Mutex<RateLimitState>,
    body: &str,
) -> HttpMcpOutcome {
    let trimmed = body.trim();
    if trimmed.starts_with('[') {
        let batch = match serde_json::from_str::<Vec<Value>>(trimmed) {
            Ok(b) if !b.is_empty() => b,
            Ok(_) => {
                let resp = Response::error(None, INVALID_REQUEST, "Empty JSON-RPC batch");
                return HttpMcpOutcome::Json(
                    serde_json::to_string(&resp).expect("Response serialization"),
                );
            }
            Err(e) => {
                tracing::error!("Parse error in batch: {}", e);
                let resp =
                    Response::error(None, PARSE_ERROR, "Parse error: invalid JSON-RPC request");
                return HttpMcpOutcome::Json(
                    serde_json::to_string(&resp).expect("Response serialization"),
                );
            }
        };
        let mut responses = Vec::new();
        for item in batch {
            if let Some(resp) = process_http_value(backend, rate_limit, item) {
                responses.push(resp);
            }
        }
        if responses.is_empty() {
            HttpMcpOutcome::Accepted
        } else {
            HttpMcpOutcome::Json(
                serde_json::to_string(&responses).expect("Batch response serialization"),
            )
        }
    } else {
        let val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                tracing::error!("Parse error: {}", e);
                let resp =
                    Response::error(None, PARSE_ERROR, "Parse error: invalid JSON-RPC request");
                return HttpMcpOutcome::Json(
                    serde_json::to_string(&resp).expect("Response serialization"),
                );
            }
        };
        match process_http_value(backend, rate_limit, val) {
            Some(resp) => {
                HttpMcpOutcome::Json(serde_json::to_string(&resp).expect("Response serialization"))
            }
            None => HttpMcpOutcome::Accepted,
        }
    }
}

fn process_http_value(
    backend: &impl Backend,
    rate_limit: &Mutex<RateLimitState>,
    val: Value,
) -> Option<Response> {
    let msg: IncomingMessage = match serde_json::from_value(val) {
        Ok(m) => m,
        Err(_) => {
            return Some(Response::error(
                None,
                INVALID_REQUEST,
                "Invalid JSON-RPC message",
            ));
        }
    };

    if msg.jsonrpc != "2.0" {
        return Some(Response::error(
            msg.id,
            INVALID_REQUEST,
            "Invalid JSON-RPC version, expected 2.0",
        ));
    }

    let method = msg.method?;
    let is_notification = msg.id.is_none();

    match method.as_str() {
        "initialize" => Some(handle_initialize(msg.id)),
        "notifications/initialized" | "initialized" | "notifications/roots/list_changed" => None,
        "tools/list" => Some(handle_list_tools(msg.id)),
        "tools/call" => Some(handle_call_tool_on(backend, rate_limit, msg.id, msg.params)),
        "ping" => Some(handle_ping(msg.id)),
        _ if is_notification => None,
        _ => Some(Response::error(
            msg.id,
            METHOD_NOT_FOUND,
            &format!("Unknown method: {}", method),
        )),
    }
}

/// Server context holding shared resources.
pub struct ServerContext<B> {
    /// Store the tools act on
    pub backend: B,
    /// Rate limiter state
    pub rate_limit: Mutex<RateLimitState>,
    /// Whether the connected MCP client advertised the `roots` capability during `initialize`
    pub client_supports_roots: AtomicBool,
    /// Monotonic counter for outbound `roots/list` JSON-RPC request IDs
    pub next_roots_req_id: AtomicU64,
}

impl<B> ServerContext<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            rate_limit: Mutex::new(RateLimitState {
                window_start_ms: 0,
                count: 0,
            }),
            client_supports_roots: AtomicBool::new(false),
            next_roots_req_id: AtomicU64::new(1),
        }
    }

    fn build_roots_list_request(&self) -> String {
        let seq = self.next_roots_req_id.fetch_add(1, Ordering::Relaxed);
        let req = OutboundRequest::new(format!("{ROOTS_REQ_PREFIX}{seq}"), "roots/list");
        serde_json::to_string(&req).expect("OutboundRequest serialization")
    }
}

/// Run the MCP server on stdio.
pub fn run<B: Backend>(backend: B) -> Result<()> {
    let ctx = ServerContext::new(backend);

    {
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        let mut reader = stdin.lock();

        const MAX_LINE_BYTES: usize = 10 * 1024 * 1024; // 10 MB

        tracing::info!("MCP server ready, waiting for requests...");

        let mut line = String::new();
        loop {
            line.clear();
            let bytes_read = (&mut reader)
                .take((MAX_LINE_BYTES + 1) as u64)
                .read_line(&mut line)
                .context("Failed to read line")?;
            if bytes_read == 0 {
                break; // EOF
            }

            if line.len() > MAX_LINE_BYTES
                || (line.len() >= MAX_LINE_BYTES && !line.ends_with('\n'))
            {
                tracing::error!(
                    "Rejecting oversized request: {} bytes (max {})",
                    line.len(),
                    MAX_LINE_BYTES
                );
                if !line.ends_with('\n') {
                    let mut drain_buf = [0u8; 8192];
                    let mut drained = 0usize;
                    const MAX_DRAIN_BYTES: usize = 100 * 1024 * 1024;
                    loop {
                        match reader.read(&mut drain_buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                drained += n;
                                if drain_buf[..n].contains(&b'\n') || drained >= MAX_DRAIN_BYTES {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
                let response = Response::error(None, INVALID_REQUEST, "Request too large");
                let response_json = serde_json::to_string(&response)?;
                writeln!(stdout, "{}", response_json)?;
                stdout.flush()?;
                continue;
            }

            if line.trim().is_empty() {
                continue;
            }

            tracing::debug!(
                "Received: ({} bytes) {}",
                line.len(),
                &line[..line.floor_char_boundary(line.len().min(200))]
            );

            for outbound_json in process_message(&ctx, &line) {
                tracing::debug!("Sending: {}", outbound_json);
                writeln!(stdout, "{}", outbound_json)?;
                stdout.flush()?;
            }
        }
    }

    tracing::info!("Client disconnected, shutting down...");
    ctx.backend.finish();

    Ok(())
}

/// Process one incoming JSON-RPC line and return any outbound JSON-RPC lines to write to stdout.
fn process_message<B: Backend>(ctx: &ServerContext<B>, line: &str) -> Vec<String> {
    let msg: IncomingMessage = match serde_json::from_str(line) {
        Ok(m) => m,
        Err(e) => {
            tracing::error!("Parse error: {}", e);
            let resp = Response::error(None, PARSE_ERROR, "Parse error: invalid JSON-RPC request");
            return vec![serde_json::to_string(&resp).expect("Response serialization")];
        }
    };

    if msg.jsonrpc != "2.0" {
        let resp = Response::error(
            msg.id,
            INVALID_REQUEST,
            "Invalid JSON-RPC version, expected 2.0",
        );
        return vec![serde_json::to_string(&resp).expect("Response serialization")];
    }

    // If `method` is absent, this is a client response to a server-initiated request (`roots/list`).
    let Some(method) = msg.method else {
        handle_client_response(ctx, msg.id, msg.result, msg.error);
        return Vec::new();
    };

    let is_notification = msg.id.is_none();

    match method.as_str() {
        "initialize" => {
            let supports_roots = msg
                .params
                .as_ref()
                .and_then(|p| p.get("capabilities"))
                .and_then(|c| c.get("roots"))
                .is_some_and(|r| !r.is_null());
            ctx.client_supports_roots
                .store(supports_roots, Ordering::Relaxed);
            let resp = handle_initialize(msg.id);
            vec![serde_json::to_string(&resp).expect("Response serialization")]
        }
        "notifications/initialized" | "initialized" => {
            tracing::info!("Client initialized");
            if ctx.client_supports_roots.load(Ordering::Relaxed) {
                vec![ctx.build_roots_list_request()]
            } else {
                Vec::new()
            }
        }
        "notifications/roots/list_changed" => {
            tracing::info!("Client roots changed, requesting updated roots/list");
            vec![ctx.build_roots_list_request()]
        }
        "tools/list" => {
            let resp = handle_list_tools(msg.id);
            vec![serde_json::to_string(&resp).expect("Response serialization")]
        }
        "tools/call" => {
            let resp = handle_call_tool(ctx, msg.id, msg.params);
            vec![serde_json::to_string(&resp).expect("Response serialization")]
        }
        "ping" => {
            let resp = handle_ping(msg.id);
            vec![serde_json::to_string(&resp).expect("Response serialization")]
        }
        _ => {
            if is_notification {
                tracing::debug!("Ignoring unknown notification: {}", method);
                Vec::new()
            } else {
                tracing::warn!("Unknown method: {}", method);
                let resp = Response::error(
                    msg.id,
                    METHOD_NOT_FOUND,
                    &format!("Unknown method: {}", method),
                );
                vec![serde_json::to_string(&resp).expect("Response serialization")]
            }
        }
    }
}

/// Handle a client's response to our `roots/list` request and update the active workspace root.
fn handle_client_response<B: Backend>(
    ctx: &ServerContext<B>,
    id: Option<Value>,
    result: Option<Value>,
    error: Option<Value>,
) {
    let is_roots_reply = id
        .as_ref()
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.starts_with(ROOTS_REQ_PREFIX));
    if !is_roots_reply {
        return;
    }

    if let Some(err) = error {
        tracing::debug!(
            "roots/list returned error, keeping current project: {}",
            err
        );
        return;
    }

    let Some(result_val) = result else {
        return;
    };
    let parsed: ListRootsResult = match serde_json::from_value(result_val) {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("Failed to parse roots/list result: {}", e);
            return;
        }
    };

    let first_local_root = parsed.roots.iter().find_map(|r| file_uri_to_path(&r.uri));

    match first_local_root {
        Some(path) => ctx.backend.set_workspace_root(Some(&path)),
        None if parsed.roots.is_empty() => ctx.backend.set_workspace_root(None),
        None => tracing::debug!("roots/list contained no file:// URIs, keeping current project"),
    }
}

/// Convert a `file://` URI (e.g. `file:///home/user/my%20repo`) into a local `PathBuf`.
fn file_uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let path_part = if let Some(stripped) = rest.strip_prefix("localhost/") {
        format!("/{stripped}")
    } else if rest.starts_with('/') {
        rest.to_string()
    } else {
        return None;
    };
    let decoded = percent_decode(&path_part)?;
    Some(PathBuf::from(decoded))
}

fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn handle_initialize(id: Option<Value>) -> Response {
    let instructions = format!(
        "sand is the user's long-term memory, shared by all agents and sessions: recall before work where earlier context could matter, and store preferences, decisions and durable facts (scope global unless specific to the current repository). All data stays on disk in a single SQLite file — no API keys required.\n\n\
         Environment variables (set before starting the server or CLI):\n\
         - SAND_DB: Override SQLite database path (default: ~/.sand/sand.db). \
         Useful for ephemeral or isolated storage, e.g. SAND_DB=/tmp/task-xyz.db sand store \"...\".\n\
         - SAND_EMBEDDING_MODEL: Override embedding model (default: mdbr-leaf-ir; changing models automatically re-embeds existing notes in place). \
         Options: {}.\n\n\
         sand is also available as a CLI: sand store, sand recall, sand list, sand forget, sand stats, sand export, sand import. \
         Run `sand --help` for details.",
        EmbeddingModel::ALL_NAMES
    );

    let result = InitializeResult {
        protocol_version: MCP_VERSION.to_string(),
        capabilities: ServerCapabilities {
            tools: ToolsCapability {
                list_changed: false,
            },
        },
        server_info: ServerInfo {
            name: "sand".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        },
        instructions: Some(instructions),
    };

    Response::success(
        id,
        serde_json::to_value(result).expect("InitializeResult serialization"),
    )
}

fn handle_list_tools(id: Option<Value>) -> Response {
    let result = ListToolsResult { tools: get_tools() };
    Response::success(
        id,
        serde_json::to_value(result).expect("ListToolsResult serialization"),
    )
}

fn handle_call_tool<B: Backend>(
    ctx: &ServerContext<B>,
    id: Option<Value>,
    params: Option<Value>,
) -> Response {
    let params: CallToolParams = match parse_call_tool_params(id.clone(), params) {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    tracing::info!("Calling tool: {}", params.name);

    if let Some(resp) = check_rate_limit(&ctx.rate_limit, id.clone()) {
        return resp;
    }

    let result = execute_tool(ctx, &params.name, params.arguments);

    Response::success(
        id,
        serde_json::to_value(result).expect("CallToolResult serialization"),
    )
}

fn handle_call_tool_on(
    backend: &impl Backend,
    rate_limit: &Mutex<RateLimitState>,
    id: Option<Value>,
    params: Option<Value>,
) -> Response {
    let params: CallToolParams = match parse_call_tool_params(id.clone(), params) {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    tracing::info!("Calling tool (HTTP MCP): {}", params.name);

    if let Some(resp) = check_rate_limit(rate_limit, id.clone()) {
        return resp;
    }

    let result = execute_tool_on(backend, &params.name, params.arguments);

    Response::success(
        id,
        serde_json::to_value(result).expect("CallToolResult serialization"),
    )
}

fn parse_call_tool_params(
    id: Option<Value>,
    params: Option<Value>,
) -> std::result::Result<CallToolParams, Response> {
    match params {
        Some(p) => serde_json::from_value(p).map_err(|e| {
            tracing::debug!("Invalid tool call params: {}", e);
            Response::error(id, INVALID_PARAMS, "Invalid params")
        }),
        None => Err(Response::error(id, INVALID_PARAMS, "Missing params")),
    }
}

fn check_rate_limit(rate_limit: &Mutex<RateLimitState>, id: Option<Value>) -> Option<Response> {
    const MAX_CALLS_PER_MINUTE: u64 = 600;
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;

    let mut state = rate_limit.lock().unwrap_or_else(|e| {
        tracing::warn!("Rate limiter mutex was poisoned, recovering with reset");
        let mut guard = e.into_inner();
        guard.window_start_ms = 0;
        guard.count = 0;
        guard
    });
    if now_ms.saturating_sub(state.window_start_ms) > 60_000 {
        state.window_start_ms = now_ms;
        state.count = 0;
    }
    state.count += 1;
    if state.count > MAX_CALLS_PER_MINUTE {
        let result = super::protocol::CallToolResult::error("Rate limit exceeded, try again later");
        return Some(Response::success(
            id,
            serde_json::to_value(result).expect("CallToolResult serialization"),
        ));
    }
    None
}

fn handle_ping(id: Option<Value>) -> Response {
    Response::success(id, json!({}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::LocalBackend;

    #[test]
    fn test_utf8_debug_slice_never_panics() {
        let line = format!("{}{}", "a".repeat(199), "日本語");
        let sliced = &line[..line.floor_char_boundary(line.len().min(200))];
        assert_eq!(sliced.len(), 199);
    }

    #[test]
    fn test_file_uri_to_path_decodes_percent_encoding() {
        assert_eq!(
            file_uri_to_path("file:///home/simon/my%20project/sub"),
            Some(PathBuf::from("/home/simon/my project/sub"))
        );
        assert_eq!(
            file_uri_to_path("file://localhost/tmp/repo"),
            Some(PathBuf::from("/tmp/repo"))
        );
        assert_eq!(file_uri_to_path("https://example.com/foo"), None);
    }

    #[test]
    fn test_http_mcp_stateless_requests_and_notifications() {
        let tmp = tempfile::TempDir::new().unwrap();
        let backend = LocalBackend::new(tmp.path().join("sand.db"), None);
        let rate_limit = Mutex::new(RateLimitState::new());

        // initialize -> Json
        let HttpMcpOutcome::Json(init_json) = handle_http_mcp_body(
            &backend,
            &rate_limit,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": { "roots": { "listChanged": true } },
                    "clientInfo": { "name": "http-client", "version": "1.0" }
                }
            })
            .to_string(),
        ) else {
            panic!("expected Json response for initialize");
        };
        let init_val: Value = serde_json::from_str(&init_json).unwrap();
        assert_eq!(init_val["result"]["serverInfo"]["name"], "sand");

        // notifications/initialized -> Accepted (202, no roots/list request on stateless HTTP)
        assert!(matches!(
            handle_http_mcp_body(
                &backend,
                &rate_limit,
                &json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized"
                })
                .to_string(),
            ),
            HttpMcpOutcome::Accepted
        ));

        // tools/list -> 4 tools
        let HttpMcpOutcome::Json(tools_json) = handle_http_mcp_body(
            &backend,
            &rate_limit,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list"
            })
            .to_string(),
        ) else {
            panic!("expected Json response for tools/list");
        };
        let tools_val: Value = serde_json::from_str(&tools_json).unwrap();
        assert_eq!(tools_val["result"]["tools"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn test_mcp_roots_handshake_and_dynamic_workspace_switching() {
        struct RecordingBackend {
            root: Mutex<Option<PathBuf>>,
        }
        impl Backend for RecordingBackend {
            fn target_description(&self) -> String {
                "mock".into()
            }
            fn project_id(&self) -> Option<String> {
                self.root
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|p| p.display().to_string())
            }
            fn set_workspace_root(&self, root_dir: Option<&std::path::Path>) {
                *self.root.lock().unwrap() = root_dir.map(PathBuf::from);
            }
            fn store(
                &self,
                _: crate::backend::StoreRequest,
            ) -> std::result::Result<crate::backend::Stored, crate::backend::BackendError>
            {
                unimplemented!()
            }
            fn recall(
                &self,
                _: &str,
                _: usize,
            ) -> std::result::Result<crate::backend::Recalled, crate::backend::BackendError>
            {
                unimplemented!()
            }
            fn list(
                &self,
                _: usize,
                _: crate::ListScope,
            ) -> std::result::Result<Vec<crate::item::Item>, crate::backend::BackendError>
            {
                unimplemented!()
            }
            fn forget(&self, _: &str) -> std::result::Result<(), crate::backend::BackendError> {
                unimplemented!()
            }
            fn stats(
                &self,
            ) -> std::result::Result<crate::db::DatabaseStats, crate::backend::BackendError>
            {
                unimplemented!()
            }
            fn export(
                &self,
                _: &mut dyn Write,
            ) -> std::result::Result<crate::backend::ExportStats, crate::backend::BackendError>
            {
                unimplemented!()
            }
            fn import(
                &self,
                _: &mut dyn BufRead,
            ) -> std::result::Result<crate::backend::ImportStats, crate::backend::BackendError>
            {
                unimplemented!()
            }
            fn finish(&self) {}
        }

        let tmp = tempfile::TempDir::new().unwrap();
        let ws_a = tmp.path().join("project alpha");
        let ws_b = tmp.path().join("project_beta");
        std::fs::create_dir(&ws_a).unwrap();
        std::fs::create_dir(&ws_b).unwrap();

        let backend = RecordingBackend {
            root: Mutex::new(None),
        };
        let ctx = ServerContext::new(backend);

        // 1. Client initializes WITH roots capability
        let init_out = process_message(
            &ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": { "roots": { "listChanged": true } },
                    "clientInfo": { "name": "test", "version": "1.0" }
                }
            })
            .to_string(),
        );
        assert_eq!(init_out.len(), 1);
        assert!(ctx.client_supports_roots.load(Ordering::Relaxed));

        // 2. Client sends notifications/initialized -> server requests roots/list
        let initialized_out = process_message(
            &ctx,
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            })
            .to_string(),
        );
        assert_eq!(initialized_out.len(), 1);
        let req_1: Value = serde_json::from_str(&initialized_out[0]).unwrap();
        assert_eq!(req_1["method"], "roots/list");
        assert_eq!(req_1["id"], "sand-roots-1");

        // 3. Client replies with percent-encoded file:// URI for ws_a
        let uri_a = format!("file://{}", ws_a.to_str().unwrap().replace(' ', "%20"));
        let reply_out = process_message(
            &ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": "sand-roots-1",
                "result": {
                    "roots": [{ "uri": uri_a, "name": "alpha" }]
                }
            })
            .to_string(),
        );
        assert!(reply_out.is_empty());
        assert_eq!(
            ctx.backend.project_id().as_deref(),
            Some(ws_a.to_str().unwrap())
        );

        // 4. Client notifies roots/list_changed -> server requests roots/list again
        let changed_out = process_message(
            &ctx,
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/roots/list_changed"
            })
            .to_string(),
        );
        assert_eq!(changed_out.len(), 1);
        let req_2: Value = serde_json::from_str(&changed_out[0]).unwrap();
        assert_eq!(req_2["id"], "sand-roots-2");

        // 5. Client replies with ws_b -> active workspace switches live!
        let uri_b = format!("file://{}", ws_b.to_str().unwrap());
        process_message(
            &ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": "sand-roots-2",
                "result": {
                    "roots": [{ "uri": uri_b, "name": "beta" }]
                }
            })
            .to_string(),
        );
        assert_eq!(
            ctx.backend.project_id().as_deref(),
            Some(ws_b.to_str().unwrap())
        );

        // 6. Empty roots clears active workspace
        process_message(
            &ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": "sand-roots-3",
                "result": { "roots": [] }
            })
            .to_string(),
        );
        assert!(ctx.backend.project_id().is_none());
    }
}
